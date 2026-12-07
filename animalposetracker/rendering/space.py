"""Draw a 3D pose table into a 3D view.

``render_space`` takes a pose3d table and draws the skeletons in world space, for figures and
talks. The 2D view -- replaying a pose2d table over its source video -- lives in
``animalposetracker.rendering.video2d``, so the video pipeline does not depend on this package.

Nothing here reads or writes the project's configuration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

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


def _instance_points(instance: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    points = np.asarray(instance.get("keypoints_3d") or [], dtype=np.float64).reshape(-1, 3)
    valid = np.asarray(instance.get("valid") or [], dtype=bool).reshape(-1)
    if valid.size != len(points):
        valid = np.isfinite(points).all(axis=1)
    return points, valid


def _open_writer(path: Path, fps: float, size: Tuple[int, int]):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), size)
    if not writer.isOpened():
        raise ValueError(f"Cannot write video: {path}")
    return writer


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
        for step, instances in enumerate(tqdm(
                collected, desc="render-3d", unit="frame", dynamic_ncols=True)):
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
            written += 1
    finally:
        plotter.close()
        if writer is not None:
            writer.release()
    if writer is None:
        raise ValueError("No frames were written; the sequence is empty after striding")
    return written


__all__ = [
    "INSTANCE_COLORS",
    "render_space",
]
