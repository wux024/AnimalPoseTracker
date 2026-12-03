"""Render a triangulated sequence: back onto the cameras, or as a 3D turntable.

The 3D stage writes numbers; these two renderers turn them into something you can watch.
``render_overlay`` projects every 3D keypoint through the calibration onto the camera that
recorded it, so a correct rig makes the skeleton sit exactly on the animal -- a wrong rig
shows it sliding off, which no report column makes as obvious. ``render_space`` draws the
skeletons in world space and revolves around them, for figures and talks.

Both take the ``poses3d.json`` payload and write one video per call; nothing here reads or
writes the project's configuration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .calibration import CameraRig

#: Colours handed out per instance, in BGR (OpenCV writes them straight into the frame).
INSTANCE_COLORS = (
    (80, 220, 80), (80, 140, 255), (255, 160, 60), (200, 80, 220),
    (60, 220, 220), (220, 220, 80), (160, 120, 255), (255, 80, 120),
)

#: The 3D view sits on a near-black slate rather than matplotlib's white so the coloured
#: bones carry the contrast instead of fighting the frame around them.
SPACE_BACKGROUND = "#0b0e14"
JOINT_FACE = "#f4f7ff"
JOINT_EDGE = "#0b0e14"
SPACE_ELEVATION = 16.0
SPACE_AZIMUTH = -30.0


def load_skeleton(project_dir: Path | str) -> List[Tuple[int, int]]:
    """Keypoint connections declared in ``configs/dataset.yaml`` (empty when absent)."""
    path = Path(project_dir).expanduser() / "configs" / "dataset.yaml"
    if not path.is_file():
        return []
    import yaml

    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return []
    skeleton = payload.get("skeleton") if isinstance(payload, Mapping) else None
    if not isinstance(skeleton, (list, tuple)):
        return []
    edges: List[Tuple[int, int]] = []
    for edge in skeleton:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            continue
        try:
            edges.append((int(edge[0]), int(edge[1])))
        except (TypeError, ValueError):
            continue
    return edges


def _instance_points(instance: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    points = np.asarray(instance.get("keypoints_3d") or [], dtype=np.float64).reshape(-1, 3)
    valid = np.asarray(instance.get("valid") or [], dtype=bool).reshape(-1)
    if valid.size != len(points):
        valid = np.isfinite(points).all(axis=1)
    return points, valid


def _draw_skeleton(
    image: np.ndarray,
    pixels: np.ndarray,
    visible: np.ndarray,
    edges: Sequence[Tuple[int, int]],
    color: Tuple[int, int, int],
) -> None:
    """Draw the edges first, then the joints, so the joints stay readable."""
    import cv2

    height, width = image.shape[:2]

    def inside(point) -> bool:
        return 0 <= point[0] < width and 0 <= point[1] < height

    if edges:
        for first, second in edges:
            if not (visible[first] and visible[second]):
                continue
            a = tuple(np.round(pixels[first]).astype(int))
            b = tuple(np.round(pixels[second]).astype(int))
            if inside(a) and inside(b):
                cv2.line(image, a, b, color, 2, cv2.LINE_AA)
    for index in range(len(pixels)):
        if not visible[index]:
            continue
        centre = tuple(np.round(pixels[index]).astype(int))
        if inside(centre):
            cv2.circle(image, centre, 3, color, -1, cv2.LINE_AA)


def render_2d(table_path: Path, output_dir: Path, skeleton: Sequence[Tuple[int, int]] = (),
              max_width: int = 0) -> Path:
    """Draw the 2D keypoints back onto the video they were measured from.

    This is the view of what the model found, not of what triangulation produced: read a
    pose2d table, replay its source video, draw. Anipose's label_2d does the same.
    """
    import cv2

    from animalposetracker.rendering import PREDICTION_STYLE, draw_instance, pixel_box

    from .reconstruct import _prediction_records_csv

    table = Path(table_path)
    records = _prediction_records_csv(table)
    if not records:
        raise ValueError(f"{table} holds no prediction rows")
    source_value = records[0].get("source")
    if not source_value:
        raise ValueError(f"{table} carries no source video")
    source = Path(str(source_value))
    if not source.is_file():
        raise FileNotFoundError(f"source video for {table} is missing: {source}")

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {source}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    if max_width and width > max_width:
        height = max(1, round(height * max_width / width))
        width = max_width

    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{table.stem}-2d.mp4"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if (width, height) != (frame.shape[1], frame.shape[0]):
            frame = cv2.resize(frame, (width, height))
        record = records[frame_index] if frame_index < len(records) else None
        if record is not None:
            for prediction in record.get("predictions") or []:
                keypoints = prediction.get("keypoints") or []
                if not keypoints:
                    continue
                box = prediction.get("bbox_xyxy")
                box_pixels = (
                    pixel_box([int(round(float(value))) for value in box])
                    if box else pixel_box([0, 0, width - 1, height - 1])
                )
                points = []
                for point in keypoints:
                    x, y = float(point[0]), float(point[1])
                    # A rejected keypoint has no pixel; park it off-canvas so the skeleton
                    # keeps its indices and the edge is simply drawn out of frame.
                    if np.isfinite(x) and np.isfinite(y):
                        points.append((int(round(x)), int(round(y))))
                    else:
                        points.append((-1, -1))
                draw_instance(
                    frame,
                    box_pixels,
                    None,
                    points,
                    skeleton,
                    style=PREDICTION_STYLE,
                    show_box=bool(box),
                    show_label=False,
                )
        writer.write(frame)
        frame_index += 1
    capture.release()
    writer.release()
    return target


def _tile(frames: Sequence[np.ndarray], max_width: int, layout: str) -> np.ndarray:
    """Scale every view to the same width and stack them side by side (or one above another)."""
    import cv2

    scaled = []
    for frame in frames:
        height, width = frame.shape[:2]
        if width > max_width:
            ratio = max_width / float(width)
            frame = cv2.resize(frame, (max_width, int(round(height * ratio))),
                               interpolation=cv2.INTER_AREA)
        scaled.append(frame)
    if not scaled:
        raise ValueError("No frames to tile")
    if layout == "vertical":
        width = max(frame.shape[1] for frame in scaled)
        padded = []
        for frame in scaled:
            if frame.shape[1] != width:
                canvas = np.zeros((frame.shape[0], width, 3), dtype=np.uint8)
                canvas[:, :frame.shape[1]] = frame
                frame = canvas
            padded.append(frame)
        return np.vstack(padded)
    height = max(frame.shape[0] for frame in scaled)
    padded = []
    for frame in scaled:
        if frame.shape[0] != height:
            canvas = np.zeros((height, frame.shape[1], 3), dtype=np.uint8)
            canvas[:frame.shape[0], :] = frame
            frame = canvas
        padded.append(frame)
    return np.hstack(padded)


class _SequentialReader:
    """Read one video forward, grabbing past frames until the requested index is reached."""

    def __init__(self, path: Path):
        import cv2

        self.path = Path(path)
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            raise ValueError(f"Cannot open video: {self.path}")
        self.position = 0    # index of the next frame `read` will return

    def frame(self, index: int) -> Optional[np.ndarray]:
        if index < 0:
            return None
        while self.position < index:
            if not self.capture.grab():
                return None
            self.position += 1
        ok, frame = self.capture.read()
        if not ok:
            return None
        self.position += 1
        return frame

    def release(self) -> None:
        self.capture.release()


def _open_writer(path: Path, fps: float, size: Tuple[int, int]):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), size)
    if not writer.isOpened():
        raise ValueError(f"Cannot write video: {path}")
    return writer


def _write_still(directory: Optional[Path], index: int, frame: np.ndarray) -> None:
    """Keep a JPEG next to the video when asked, numbered like the frame it came from."""
    import cv2

    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(directory / f"frame_{index:05d}.jpg"), frame)


def render_overlay(
    payload: Mapping[str, Any],
    rig: CameraRig,
    sources: Mapping[str, Path],
    output: Path | str,
    *,
    skeleton: Sequence[Tuple[int, int]] = (),
    fps: float = 30.0,
    stride: int = 1,
    layout: str = "horizontal",
    max_width: int = 640,
    images_dir: Optional[Path] = None,
) -> int:
    """Project the 3D keypoints back onto each camera's video and tile them into one file.

    ``sources`` maps a camera to the video the 2D stage read. The camera's declared frame
    offset is applied the same way the triangulation applied it, so frame *i* of the output
    is frame *i + offset* of that camera. ``images_dir`` additionally keeps one JPEG per
    written frame. Returns the number of frames written.
    """
    if int(stride) < 1:
        raise ValueError("stride must be at least 1")
    cameras = [camera for camera in rig.cameras if camera in sources]
    if not cameras:
        raise ValueError("render_overlay needs at least one camera with a source video")

    frames = list(payload.get("frames") or [])
    if not frames:
        raise ValueError("poses3d payload holds no frames")

    readers = {camera: _SequentialReader(Path(sources[camera])) for camera in cameras}
    writer = None
    written = 0
    try:
        for step, frame_record in enumerate(frames):
            if step % int(stride):
                continue
            index = int(frame_record.get("frame", step))
            tiles = []
            for camera in cameras:
                offset = int(rig.frame_offsets.get(camera, 0))
                image = readers[camera].frame(index + offset)
                if image is None:
                    break
                image = image.copy()
                for position, instance in enumerate(frame_record.get("instances") or []):
                    if camera not in (instance.get("views") or []):
                        continue
                    points, valid = _instance_points(instance)
                    if not len(points):
                        continue
                    pixels = rig.cameras[camera].project_points(points)
                    visible = valid & np.isfinite(pixels).all(axis=1)
                    _draw_skeleton(image, pixels, visible, skeleton,
                                   INSTANCE_COLORS[position % len(INSTANCE_COLORS)])
                tiles.append(image)
            if len(tiles) != len(cameras):
                break
            canvas = _tile(tiles, int(max_width), layout)
            if writer is None:
                writer = _open_writer(Path(output), fps, (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)
            _write_still(images_dir, written, canvas)
            written += 1
    finally:
        for reader in readers.values():
            reader.release()
        if writer is not None:
            writer.release()
    if writer is None:
        raise ValueError("No frames were written; check the source videos and frame offsets")
    return written


def _place_camera(plotter, center, radius: float, view: Optional[Mapping[str, Any]] = None,
                  zoom: float = 0.85) -> None:
    """Aim the 3D camera.

    ``view`` holds ``azimuth`` / ``elevation`` in degrees; the caller derives the baseline
    from a calibrated camera, so the default view is the angle the footage was shot from and
    the 3D skeleton lines up with the 2D overlay.
    """
    distance = max(radius, 1e-6) * 2.6
    azimuth = float((view or {}).get("azimuth", SPACE_AZIMUTH))
    elevation = float((view or {}).get("elevation", SPACE_ELEVATION))
    elevation_rad = np.radians(elevation)
    azimuth_rad = np.radians(azimuth)
    direction = np.array([
        np.cos(elevation_rad) * np.cos(azimuth_rad),
        np.cos(elevation_rad) * np.sin(azimuth_rad),
        np.sin(elevation_rad),
    ])
    plotter.camera.position = np.asarray(center, dtype=np.float64) + direction * distance
    plotter.camera.focal_point = center
    plotter.camera.up = (0.0, 0.0, 1.0)
    plotter.camera.parallel_projection = True
    plotter.camera.parallel_scale = max(radius, 1e-6) * float(zoom)


def render_space(
    payload: Mapping[str, Any],
    output: Path | str,
    *,
    skeleton: Sequence[Tuple[int, int]] = (),
    fps: float = 30.0,
    stride: int = 1,
    width: int = 960,
    height: int = 720,
    revolve: bool = False,
    degrees_per_frame: float = 1.5,
    images_dir: Optional[Path] = None,
    view: Optional[Mapping[str, Any]] = None,
    zoom: float = 0.85,
) -> int:
    """Draw shaded skeletons with VTK, the same renderer Anipose reaches through mayavi.

    Bones become tubes and joints become spheres, so a light source gives them volume; a
    matplotlib polyline cannot. The camera stays put unless ``revolve`` is set, which keeps
    the world axes stable and lets the animal's own motion read.
    """
    import pyvista as pv

    if int(stride) < 1:
        raise ValueError("stride must be at least 1")

    pv.OFF_SCREEN = True

    frames = list(payload.get("frames") or [])
    if not frames:
        raise ValueError("poses3d payload holds no frames")

    collected = []
    for frame_record in frames:
        instances = []
        for instance in frame_record.get("instances") or []:
            points, valid = _instance_points(instance)
            if len(points) and valid.any():
                instances.append((points, valid))
        collected.append(instances)

    stacked = [points[valid] for frame in collected for points, valid in frame]
    if not stacked:
        raise ValueError("poses3d payload holds no valid 3D points")
    everything = np.vstack(stacked)
    low, high = everything.min(axis=0), everything.max(axis=0)
    center = (low + high) * 0.5
    span = float(np.max(high - low))
    # Frame on the actual cloud radius, not the span: a big subject in a small motion
    # envelope (a fish) would otherwise overflow, and a small subject in a wide envelope
    # (a hand) would shrink to a speck.
    radius = float(np.max(np.linalg.norm(everything - center, axis=1)))
    tube_radius = max(span * 0.0075, 1e-6)
    joint_radius = tube_radius * 1.8
    # Principal plane of the whole sequence: the smallest-variance direction is the sheet
    # normal, and facing it keeps every limb of a flat subject from overlapping.

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    palette = [matplotlib.colors.to_hex(plt.cm.turbo(x))
               for x in np.linspace(0.05, 0.95, max(len(skeleton), 1))]

    plotter = pv.Plotter(off_screen=True, window_size=(width, height))
    plotter.set_background(SPACE_BACKGROUND)
    # Super-sampled anti-aliasing, the VTK counterpart of Anipose's
    # ``anti_aliasing_frames = 2``: tube edges stay clean instead of stair-stepping.
    plotter.enable_anti_aliasing("ssaa")
    writer = None
    written = 0
    try:
        for step, instances in enumerate(collected):
            if step % int(stride):
                continue
            plotter.clear()
            # A corner tripod: Anipose draws one too, and without panes or ticks it is
            # the only cue for which way is up once the view stops revolving.
            plotter.add_axes(color="#8b98ad", line_width=3)
            for points, valid in instances:
                for index, (first, second) in enumerate(skeleton):
                    if valid[first] and valid[second]:
                        tube = pv.Line(points[first], points[second]).tube(
                            radius=tube_radius, n_sides=14)
                        plotter.add_mesh(tube, color=palette[index % len(palette)],
                                         smooth_shading=True, specular=0.4)
                visible = points[valid]
                if len(visible):
                    cloud = pv.PolyData(visible)
                    spheres = cloud.glyph(
                        geom=pv.Sphere(radius=joint_radius, theta_resolution=14,
                                       phi_resolution=14),
                        scale=False,
                    )
                    plotter.add_mesh(spheres, color=JOINT_FACE, smooth_shading=True,
                                     specular=0.6)
            frame_view = view
            if view is not None and revolve:
                base = float(view.get("azimuth", SPACE_AZIMUTH))
                frame_view = dict(view)
                frame_view["azimuth"] = (base + step * float(degrees_per_frame)) % 360.0
            _place_camera(plotter, center, radius, view=frame_view, zoom=zoom)
            frame = np.asarray(plotter.screenshot(return_img=True))[:, :, :3][:, :, ::-1]
            if writer is None:
                writer = _open_writer(Path(output), fps, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
            _write_still(images_dir, written, frame)
            written += 1
    finally:
        plotter.close()
        if writer is not None:
            writer.release()
    if writer is None:
        raise ValueError("No frames were written; the sequence is empty after striding")
    return written


def source_videos(
    predictions_by_camera: Mapping[str, Mapping[str, Any]]
) -> Dict[str, Path]:
    """The video each camera's prediction records came from.

    ``predictions.json`` stores one summary record per video (``source`` plus ``output``);
    per-frame records carry ``source`` and ``frame``. Either shape names the video.
    """
    sources: Dict[str, Path] = {}
    for camera, records in predictions_by_camera.items():
        for record in records:
            source = record.get("source")
            if source and str(source).lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".m4v")):
                sources[camera] = Path(source)
                break
    return sources


__all__ = [
    "INSTANCE_COLORS",
    "load_skeleton",
    "render_overlay",
    "render_space",
    "source_videos",
]
