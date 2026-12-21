"""Draw 2D keypoints back onto the video they were measured from.

This is the 2D view of what the model found -- not what triangulation made of it -- so it
depends on nothing in ``pose3d``: a table, the skeleton, and OpenCV. ``render-2d`` and the
``pose2d --render-2d`` switch both come through here.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Mapping, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from animalposetracker.postprocessing.prediction_table import read_prediction_table
from animalposetracker.rendering import PREDICTION_STYLE, draw_instance, pixel_box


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


def render_2d(table_path: Path, output_dir: Path, skeleton: Sequence[Tuple[int, int]] = (),
              max_width: int = 0, *,
              show_boxes: bool = True, show_labels: bool = False,
              show_confidence: bool = False, show_keypoints: bool = True,
              show_skeletons: bool = True, line_width: int = 2,
              point_radius: int = 4, keypoint_confidence: float = 0.0) -> Path:
    """Draw the 2D keypoints back onto the video they were measured from.

    Read a pose2d table, replay its source video, draw. Anipose's ``label_2d`` does the same.

    The keyword options are the same switches the live inferencer draws with
    (``show_boxes`` / ``show_labels`` / ``show_confidence`` / ``show_keypoints`` /
    ``show_skeletons`` / ``line_width`` / ``point_radius``); a keypoint below
    ``keypoint_confidence`` is left undrawn like a rejected one.
    """
    import cv2

    table = Path(table_path)
    records = read_prediction_table(table)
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
    source_width, source_height = max(1, width), max(1, height)
    if max_width and width > max_width:
        height = max(1, round(height * max_width / width))
        width = max_width
    # The table stores pixels of the source video; the frame is resized to max_width, so
    # every coordinate has to shrink by the same factor before it is drawn.
    scale_x = width / source_width
    scale_y = height / source_height

    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{table.stem}.mp4"
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    # A camera video is hundreds of frames with nothing to print between them, so the bar
    # is the only sign the render is alive.
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    bar = tqdm(total=total_frames or None, desc=f"render-2d {table.stem}",
               unit="frame", dynamic_ncols=True)
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        bar.update(1)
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
                    pixel_box([
                        int(round(float(box[0]) * scale_x)),
                        int(round(float(box[1]) * scale_y)),
                        int(round(float(box[2]) * scale_x)),
                        int(round(float(box[3]) * scale_y)),
                    ])
                    if box else pixel_box([0, 0, width - 1, height - 1])
                )
                points = []
                for point in keypoints:
                    x, y = float(point[0]) * scale_x, float(point[1]) * scale_y
                    confidence = float(point[2]) if len(point) > 2 else 1.0
                    # A rejected keypoint has no pixel; park it off-canvas so the skeleton
                    # keeps its indices and the edge is simply drawn out of frame.
                    if (
                        np.isfinite(x) and np.isfinite(y)
                        and not (keypoint_confidence and confidence < keypoint_confidence)
                    ):
                        points.append((int(round(x)), int(round(y))))
                    else:
                        points.append((-1, -1))
                label = None
                if show_confidence:
                    score = prediction.get("score")
                    if score is not None:
                        label = f"{float(score):.2f}"
                elif show_labels:
                    label = prediction.get("class_name")
                draw_instance(
                    frame,
                    box_pixels,
                    label,
                    points,
                    skeleton,
                    style=PREDICTION_STYLE,
                    show_box=bool(box) and bool(show_boxes),
                    show_label=bool(label),
                    show_keypoints=bool(show_keypoints),
                    show_skeleton=bool(show_skeletons),
                    line_width=int(line_width),
                    point_radius=int(point_radius),
                )
        writer.write(frame)
        frame_index += 1
    bar.close()
    capture.release()
    writer.release()
    return target


__all__ = ["load_skeleton", "render_2d"]
