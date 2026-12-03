"""Dataset-oriented prediction worker for AnimalRTPose and AnimalViTPose."""

import argparse
import glob
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from animalposetracker.config import persist_overrides, resolve_scopes
from animalposetracker.config.resolver import project_dir_from
from animalposetracker.project.model_context import (
    configure_project_model_spec,
    load_project_runtime_context,
    load_project_runtime_model,
    read_yaml_mapping,
)
from animalposetracker.artifacts import detect_artifact_format, read_artifact_metadata
from animalposetracker.preprocessing.letterbox import letterbox_image
from animalposetracker.postprocessing.simcc_decode import simcc_argmax
from animalposetracker.postprocessing.nms_params import (
    PREDICT_NMS_AGNOSTIC,
    PREDICT_NMS_CONF,
    PREDICT_NMS_IOU,
    PREDICT_NMS_MAX_DET,
)
from animalposetracker.pose2d.backends import (
    ModelArtifactBackend,
)
from animalposetracker.rendering import PREDICTION_STYLE, draw_instance, pixel_box


VIDEO_SUFFIXES = {
    ".asf", ".avi", ".gif", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg",
    ".mpg", ".ts", ".wmv", ".webm",
}


def _output_stem(path: Path, peers: List[Path]) -> str:
    """Keep familiar output names while disambiguating equal stems from different folders."""
    path = Path(path).resolve()
    collisions = sum(Path(peer).stem.casefold() == path.stem.casefold() for peer in peers)
    if collisions <= 1:
        return path.stem
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    return f"{path.stem}_{digest}"


def _letterbox(image: np.ndarray, size: int):
    canvas, scale, left, top = letterbox_image(image, size, size)
    return canvas, scale, float(left), float(top)


def _as_numpy(value):
    detach = getattr(value, "detach", None)
    return detach().cpu().numpy() if callable(detach) else np.asarray(value)


def _resolve_input_path(value: str, project_dir: Path, dataset: Dict[str, Any]) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path.resolve()
    if path.exists():
        return path.resolve()
    data_root = Path(str(dataset.get("path") or "")).expanduser()
    if not data_root.is_absolute():
        data_root = project_dir / data_root
    candidate = data_root / path
    if candidate.exists():
        return candidate.resolve()
    return (project_dir / path).resolve()


def _video_paths(source: Any, project_dir: Path, dataset: Dict[str, Any]) -> List[Path]:
    """Every video the source names. Images belong to `predict`, not to this command."""
    values = source if isinstance(source, (list, tuple)) else [source]
    videos: List[Path] = []
    for value in values:
        raw = str(value).strip()
        path = _resolve_input_path(raw, project_dir, dataset)
        candidates = []
        if any(token in raw for token in ("*", "?", "[")):
            pattern = raw if Path(raw).is_absolute() else str(project_dir / raw)
            candidates = [Path(item).resolve() for item in sorted(glob.glob(pattern, recursive=True))]
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                item = line.strip()
                if item and not item.startswith("#"):
                    candidates.append(_resolve_input_path(item, path.parent, dataset))
        elif path.exists():
            candidates = [path]
        if not candidates:
            raise FileNotFoundError(f"Prediction source does not exist or is unsupported: {raw}")
        for item in candidates:
            children = sorted(item.rglob("*")) if item.is_dir() else [item]
            for child in children:
                if child.is_file() and child.suffix.lower() in VIDEO_SUFFIXES:
                    videos.append(child.resolve())
    return videos


def _pixel_points(points_value, visible) -> List[Optional[Tuple[int, int]]]:
    """Integer pixel coordinate per keypoint, ``None`` where not visible."""
    rounded = np.rint(points_value[:, :2]).astype(int)
    return [
        tuple(int(value) for value in rounded[index]) if visible[index] else None
        for index in range(points_value.shape[0])
    ]


def _render_pose(
    image: np.ndarray,
    detections,
    class_names: List[str],
    skeleton: List[List[int]],
    show_boxes: bool,
    show_labels: bool,
    show_confidence: bool,
    show_keypoints: bool,
    show_skeletons: bool,
    confidence_threshold: float,
    point_radius: int,
    line_width: int,
):
    rendered = image.copy()
    records = []
    boxes, scores, classes, keypoints = detections
    for box, score, class_id, points in zip(boxes, scores, classes, keypoints):
        box_value = _as_numpy(box).reshape(-1)
        score_value = float(_as_numpy(score).item())
        class_value = int(class_id)
        points_value = _as_numpy(points).astype(np.float32, copy=False)
        class_name = class_names[class_value] if class_value < len(class_names) else str(class_value)
        point_visible = (
            points_value[:, 2] >= confidence_threshold
            if points_value.shape[1] > 2
            else np.ones((points_value.shape[0],), dtype=bool)
        )
        draw_instance(
            rendered,
            pixel_box(box_value.tolist()),
            f"{class_name} {score_value:.2f}" if show_confidence else class_name,
            _pixel_points(points_value, point_visible),
            skeleton,
            style=PREDICTION_STYLE,
            show_box=show_boxes,
            show_label=show_labels,
            show_keypoints=show_keypoints,
            show_skeleton=show_skeletons,
            line_width=line_width,
            point_radius=point_radius,
        )

        records.append({
            "bbox_xyxy": [float(v) for v in box_value.tolist()],
            "score": score_value,
            "class_id": class_value,
            "class_name": class_names[class_value] if class_value < len(class_names) else str(class_value),
            "keypoints": points_value.tolist(),
        })
    return rendered, records


def _predict_frame(image, model, config, context, settings, external_backend=False):
    import torch

    from animalposetracker.postprocessing.nms import pose_non_max_suppression

    canvas, scale, pad_x, pad_y = _letterbox(image, config.image_size)
    tensor = torch.from_numpy(
        np.ascontiguousarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
    ).to(device=context["device"], dtype=torch.float32).div_(255.0).unsqueeze(0)
    if external_backend:
        raw_outputs = model(tensor.detach().cpu().numpy())
        if not raw_outputs:
            raise RuntimeError("The exported pose model returned no output tensors")
        prediction = torch.as_tensor(raw_outputs[0], device=context["device"])
    else:
        with torch.inference_mode():
            output = model(tensor)
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            raise TypeError("AnimalRTPose inference expects (decoded predictions, raw predictions)")
        prediction = output[0]
    detections = pose_non_max_suppression(
        prediction.float(),
        num_classes=int(context["model_nc"]),
        num_keypoints=int(context["kpt_shape"][0]),
        keypoint_dimensions=int(context["kpt_shape"][1]),
        confidence_threshold=settings["confidence"],
        iou_threshold=settings["iou"],
        max_detections=settings["max_detections"],
        agnostic=settings["agnostic_nms"],
        multi_label=False,  # prediction keeps only the best class, like Ultralytics predict
    )[0]

    boxes, scores, classes, keypoints = detections
    original_height, original_width = image.shape[:2]
    if boxes.numel():
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / scale).clamp(0, original_width)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / scale).clamp(0, original_height)
        keypoints[..., 0] = ((keypoints[..., 0] - pad_x) / scale).clamp(0, original_width)
        keypoints[..., 1] = ((keypoints[..., 1] - pad_y) / scale).clamp(0, original_height)
    detections = (boxes, scores, classes, keypoints)
    rendered, records = _render_pose(
        image,
        detections,
        context["class_names"],
        context["skeleton"],
        show_boxes=settings["show_boxes"],
        show_labels=settings["show_labels"],
        show_confidence=settings.get("show_confidence", True),
        show_keypoints=settings["show_keypoints"],
        show_skeletons=settings["show_skeletons"],
        confidence_threshold=settings["keypoint_confidence"],
        point_radius=settings["point_radius"],
        line_width=settings["line_width"],
    )
    return rendered, records




class InstanceBoxProvider:
    """Interface for supplying animal instance boxes to the top-down pose model."""

    def boxes_for_image(self, image: np.ndarray, image_path: Path) -> List[Dict[str, Any]]:
        raise NotImplementedError


class DetectorBoxProvider(InstanceBoxProvider):
    """Adapter seam for a future detector that returns source-image xyxy boxes."""

    def __init__(self, detector) -> None:
        self.detector = detector

    def boxes_for_image(self, image: np.ndarray, image_path: Path) -> List[Dict[str, Any]]:
        del image_path
        if hasattr(self.detector, "predict_boxes"):
            return list(self.detector.predict_boxes(image))
        if callable(self.detector):
            return list(self.detector(image))
        raise TypeError("A detector provider must be callable or implement predict_boxes(image)")


class YoloBoxDetector:
    """Ultralytics YOLO wrapped as the box provider top-down pose models need.

    Training a ViTPose project uses annotated boxes to crop; at prediction time there are
    none, so the crop has to come from a detector. The weights may be a ``.pt`` checkpoint
    or an Ultralytics export, since the family handles both.
    """

    def __init__(self, weights: str, confidence: float = 0.25, device: Any = None) -> None:
        self.weights = str(weights)
        self.confidence = float(confidence)
        self.device = device
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self.weights)
        return self._model

    def predict_boxes(self, image: np.ndarray) -> List[Dict[str, Any]]:
        kwargs: Dict[str, Any] = {"conf": self.confidence, "verbose": False}
        if self.device is not None:
            kwargs["device"] = self.device
        result = self._ensure_model().predict(image, **kwargs)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        scores = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy() if boxes.cls is not None else np.zeros(len(scores))
        return [
            {
                "bbox_xyxy": xyxy[index].tolist(),
                "score": float(scores[index]),
                "class_id": int(classes[index]),
            }
            for index in range(len(scores))
        ]


def _predict_topdown_image(image, image_path, boxes, model, context, settings, external_backend=False):
    """Predict all supplied instance boxes using AnimalViTPose's evaluation geometry."""
    import torch

    from animalposetracker.preprocessing.topdown import _fix_aspect_ratio, _topdown_warp_matrix

    original = image
    rendered = image.copy()
    records = []
    width, height = context["topdown_input_size"]
    padding = float(context["preprocessing"].get("bbox_padding", 1.25))
    from animalposetracker.data.topdown_defaults import ANIMALVITPOSE_PREPROCESSING

    mean = np.asarray(
        context["preprocessing"].get(
            "pixel_mean", ANIMALVITPOSE_PREPROCESSING["pixel_mean"]
        ),
        dtype=np.float32,
    ).reshape(1, 1, 3)
    std = np.asarray(
        context["preprocessing"].get(
            "pixel_std", ANIMALVITPOSE_PREPROCESSING["pixel_std"]
        ),
        dtype=np.float32,
    ).reshape(1, 1, 3)
    ratio = float(context["simcc_split_ratio"])

    for box_record in boxes:
        box = np.asarray(box_record["bbox_xyxy"], dtype=np.float32).reshape(4)
        center = (box[:2] + box[2:]) * 0.5
        scale = (box[2:] - box[:2]) * padding
        scale = _fix_aspect_ratio(scale, (width, height))
        warp = _topdown_warp_matrix(center, scale, 0.0, (width, height))
        inverse = cv2.invertAffineTransform(warp).astype(np.float32)
        crop = cv2.warpAffine(original, warp, (width, height), flags=cv2.INTER_LINEAR)
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
        crop = (crop - mean) / std
        batch = np.ascontiguousarray(crop.transpose(2, 0, 1)[None], dtype=np.float32)
        if external_backend:
            raw_outputs = model(batch)
            if len(raw_outputs) < 2:
                raise RuntimeError("AnimalViTPose inference expects SimCC x and y output tensors")
            pred_x = torch.as_tensor(raw_outputs[0])
            pred_y = torch.as_tensor(raw_outputs[1])
        else:
            tensor = torch.from_numpy(batch).to(context["device"])
            with torch.inference_mode():
                pred_x, pred_y = model(tensor)
            pred_x = pred_x.detach().cpu()
            pred_y = pred_y.detach().cpu()

        coordinates_batched, scores_batched = simcc_argmax(pred_x, pred_y, ratio)
        coordinates = coordinates_batched[0]
        keypoint_scores = scores_batched[0]
        homogeneous = np.concatenate(
            [coordinates, np.ones((len(coordinates), 1), dtype=np.float32)], axis=-1
        )
        source_coordinates = np.einsum("ij,kj->ki", inverse, homogeneous)
        keypoints = np.concatenate(
            [source_coordinates, keypoint_scores[:, None]], axis=1
        ).astype(np.float32)
        detection = (
            box.reshape(1, 4),
            np.asarray([float(keypoint_scores.mean())], dtype=np.float32),
            np.asarray([int(box_record.get("class_id", 0))], dtype=np.int64),
            keypoints[None],
        )
        rendered, instance_records = _render_pose(
            rendered,
            detection,
            context["class_names"],
            context["skeleton"],
            show_boxes=settings["show_boxes"],
            show_labels=settings["show_labels"],
            show_confidence=settings.get("show_confidence", True),
            show_keypoints=settings["show_keypoints"],
            show_skeletons=settings["show_skeletons"],
            confidence_threshold=settings["keypoint_confidence"],
            point_radius=settings["point_radius"],
            line_width=settings["line_width"],
        )
        records.extend(instance_records)
    return rendered, records


def _write_video(
    source_path,
    output_path,
    frame_predictor,
    all_records,
    tracker=None,
    class_names=None,
    progress_callback=None,
    reid_encoder=None,
):
    from animalposetracker.postprocessing.workflows import track_frame_predictions

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source {source_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Inference writes tables only; the video is drawn afterwards by render-2d, which reads
    # the table and the source. Passing no path keeps the fast path free of encoding.
    writer = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(fps),
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Could not create output video {output_path}")
    frame_index = 0
    total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    processed_records = []
    try:
        if progress_callback is not None:
            progress_callback(0, total_frames)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rendered, records = frame_predictor(frame)
            if tracker is not None:
                from animalposetracker.inference.reid import attach_embeddings

                tracked_records = track_frame_predictions(
                    attach_embeddings(records, frame, reid_encoder),
                    tracker,
                    frame_index,
                    frame=frame,
                    class_names=class_names,
                )
                for detection in tracked_records:
                    box = detection.get("bbox_xyxy")
                    if box is not None:
                        x1, y1 = int(round(box[0])), int(round(box[1]))
                        cv2.putText(
                            rendered,
                            f"ID: {detection['track_id']}",
                            (x1, max(18, y1 - 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                processed_records.append({
                    "source": str(source_path),
                    "frame": frame_index,
                    "predictions": tracked_records,
                })
            if writer is not None:
                writer.write(rendered)
            all_records.append({
                "source": str(source_path),
                "frame": frame_index,
                "predictions": records,
            })
            frame_index += 1
            if progress_callback is not None:
                progress_callback(frame_index, total_frames)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return frame_index, processed_records


def _make_argument_parser():
    from dataclasses import fields


    parser = argparse.ArgumentParser(
        prog="animalpose-cli pose2d",
        description="Predict AnimalRTPose or AnimalViTPose on a project dataset split.",
    )
    parser.add_argument(
        "--config",
        default="project.yaml",
        help="Project directory or its configs/runtime.yaml (new-format projects)",
    )
    parser.add_argument("--weights",
                        help="Pose checkpoint (default: results/train/weights/best.pt)")
    parser.add_argument(
        "--clips", nargs="+",
        help="only process these recordings, e.g. --clips hand_0 hand_1 (the filename part "
             "before the trailing _camX)",
    )
    parser.add_argument("--render-2d", action="store_true",
                        help="also draw the 2D keypoints back onto each source video")
    parser.add_argument(
        "--detector-weights",
        help="Ultralytics YOLO detector (.pt or exported file) that supplies instance boxes to "
             "a top-down pose model; required for video sources, since they carry no annotations",
    )
    parser.add_argument(
        "--detector-conf",
        type=float,
        default=0.25,
        help="Detector confidence threshold (default: 0.25)",
    )
    parser.add_argument("--device", help="Inference device; defaults to the project setting")
    parser.add_argument(
        "--image-size", dest="image_size", type=int,
        help="Square input size for YOLO pose models; defaults to the project or artifact size",
    )
    parser.add_argument(
        "--conf",
        type=float,
        help="Prediction confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        help="Prediction NMS IoU threshold (default: 0.7)",
    )
    parser.add_argument("--max-detections", dest="max_det", type=int,
                        help="Maximum detections per image")
    parser.add_argument(
        "--keypoint-score-threshold", type=float,
        help="Hide keypoints below this confidence threshold",
    )
    parser.add_argument("--agnostic-nms", dest="agnostic_nms", action="store_true", default=None)
    parser.add_argument("--no-agnostic-nms", dest="agnostic_nms", action="store_false",
                        default=None)
    for option, config_key in (
        ("show-boxes", "show_boxes"),
        ("show-labels", "show_labels"),
        ("show-conf", "show_confidence"),
        ("show-keypoints", "show_keypoints"),
        ("show-skeletons", "show_skeletons"),
    ):
        parser.add_argument(f"--{option}", dest=config_key, action="store_true", default=None)
        parser.add_argument(f"--no-{option}", dest=config_key, action="store_false", default=None)
    parser.add_argument("--line-width", type=int, help="skeleton line width in pixels")
    parser.add_argument("--point-radius", dest="point_radius", type=int,
                        help="keypoint dot radius in pixels")
    return parser


def _split_session_camera(stem: str) -> tuple:
    """``hand_0_camA`` -> ``("hand_0", "camA")``.

    Session-level products have to be named after the clip, or a second recording
    overwrites the first. The trailing ``camX`` is the camera; everything before it is the
    session.
    """
    head, separator, tail = stem.rpartition("_")
    if separator and tail.lower().startswith("cam"):
        return head, tail
    return stem, "camera"


def _write_predictions_csv(results, path: Path, frame_counts=None) -> int:
    """One row per instance, and one placeholder row per frame with no detection.

    A missing row would shift every later frame against the video, so a frame without a
    target is written as ``instance = -1`` with NaN values: the frame number stays
    addressable and triangulation knows the frame exists but carries no point.
    """
    import csv as csv_module
    import math

    frame_counts = dict(frame_counts or {})
    by_frame = {}
    keypoint_count = 0
    for record in results:
        source = record.get("source", "")
        try:
            frame = int(record.get("frame", 0))
        except (TypeError, ValueError):
            frame = 0
        for prediction in record.get("predictions") or []:
            keypoints = prediction.get("keypoints") or []
            keypoint_count = max(keypoint_count, len(keypoints))
            by_frame.setdefault((source, frame), []).append((prediction, keypoints))

    columns = ["source", "frame", "instance", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "score"]
    for index in range(keypoint_count):
        columns.extend([f"kp{index}_x", f"kp{index}_y", f"kp{index}_conf"])

    def emit(writer, source, frame, instance_index, prediction=None, keypoints=()):
        row = {"source": source, "frame": frame, "instance": instance_index}
        if prediction is None:
            row.update({f"kp{index}_{axis}": math.nan
                        for index in range(keypoint_count) for axis in ("x", "y", "conf")})
            writer.writerow(row)
            return
        row["score"] = prediction.get("score", "")
        bbox = prediction.get("bbox_xyxy")
        if bbox is not None and len(bbox) >= 4:
            row.update({
                "bbox_x1": float(bbox[0]), "bbox_y1": float(bbox[1]),
                "bbox_x2": float(bbox[2]), "bbox_y2": float(bbox[3]),
            })
        for index, keypoint in enumerate(keypoints):
            if len(keypoint) >= 2:
                row[f"kp{index}_x"] = float(keypoint[0])
                row[f"kp{index}_y"] = float(keypoint[1])
                if len(keypoint) >= 3:
                    row[f"kp{index}_conf"] = float(keypoint[2])
        writer.writerow(row)

    rows_written = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv_module.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        sources_in_order = list(frame_counts) + [
            source for source in dict.fromkeys(key for key, _ in by_frame)
            if source not in frame_counts
        ]
        for source in sources_in_order:
            total = int(frame_counts.get(source) or 0)
            if total:
                for frame in range(total):
                    instances = by_frame.get((source, frame), [])
                    if instances:
                        for instance_index, (prediction, keypoints) in enumerate(instances):
                            emit(writer, source, frame, instance_index, prediction, keypoints)
                    else:
                        emit(writer, source, frame, -1)
                        rows_written += 1
                    rows_written += len(instances)
                continue
            for (row_source, frame), instances in sorted(
                (key, value) for key, value in by_frame.items() if key[0] == source
            ):
                for instance_index, (prediction, keypoints) in enumerate(instances):
                    emit(writer, row_source, frame, instance_index, prediction, keypoints)
                rows_written += len(instances)
    return rows_written


def _json_default(value):
    """Make numpy scalars and arrays storable in ``predictions.json``.

    ``PoseDetection.to_mapping`` hands back numpy on purpose -- the tracker wants arrays,
    not lists. Only the serialisation boundary needs plain Python, so the conversion
    lives here instead of costing every consumer a round trip.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _parse_float_list(value: str) -> Tuple[float, ...]:
    try:
        return tuple(float(item.strip()) for item in str(value).split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated numbers") from exc


def _print_predict_banner(
    *,
    weights_path,
    artifact_format: str,
    context: Dict[str, Any],
    head_name: str,
    video_count: int,
    tracker_name,
    output_dir: Path,
) -> None:
    if not sys.stdout.isatty():
        return
    from animalposetracker.console import environment_line, format_summary_block

    project = context.get("project") or {}
    model_type = str(project.get("model_type") or "model")
    model_scale = str(project.get("model_scale") or "")
    source_parts = []
    if video_count:
        source_parts.append(f"{video_count} videos")
    split = context.get("prediction_split")
    if split:
        source_parts.append(f"split={split}")
    tracking = str(tracker_name) if tracker_name else "off"
    rows = [
        ("Model", f"{model_type}-{model_scale}".rstrip("-") + f" ({artifact_format})"),
        ("Weights", str(weights_path)),
        ("Head", str(head_name)),
        ("Source", " · ".join(source_parts) if source_parts else "dataset split"),
        ("Tracking", tracking),
        ("Output", str(output_dir)),
    ]
    print()
    print(environment_line())
    print()
    print(format_summary_block(rows))
    print()


_PREDICT_CLI_TO_KEY = {
    "conf": "confidence",
    "iou": "iou",
    "max_det": "max_det",
    "keypoint_score_threshold": "keypoint_confidence",
    "agnostic_nms": "agnostic_nms",
    "show_boxes": "show_boxes",
    "show_labels": "show_labels",
    "show_confidence": "show_conf",
    "show_keypoints": "show_keypoints",
    "show_skeletons": "show_skeletons",
    "point_radius": "point_radius",
    "line_width": "line_width",
}


def run(argv=None, box_provider: InstanceBoxProvider = None) -> int:
    import torch

    args = _make_argument_parser().parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()
    project_dir = project_dir_from(config_path)
    # A two-stage model needs --detector-weights; a one-stage model simply omits it. The
    # project only decides where that file lives (results/detector/<name>.pt), not whether
    # one is used.
    detector_weights = getattr(args, "detector_weights", None)
    if box_provider is None and detector_weights:
        # A YOLO detector fills the gap that dataset annotations otherwise cover: top-down
        # pose models need a box per instance, and videos ship none.
        box_provider = DetectorBoxProvider(
            YoloBoxDetector(detector_weights, confidence=args.detector_conf, device=args.device)
        )
    overrides = {}
    if args.device is not None:
        overrides["common.device"] = args.device
    for field, key in _PREDICT_CLI_TO_KEY.items():
        value = getattr(args, field, None)
        if value is not None:
            overrides[f"predict.{key}"] = value
    resolved = resolve_scopes(
        project_dir, ("common", "train", "pose2d"), overrides=overrides
    )
    # runtime.yaml doubles as this project's argument record: a threshold passed once
    # stays for the next run. Device is excluded because it is a property of the machine.
    persist_overrides(project_dir, overrides, skip=("common.device",))
    weights_value = (
        str(args.weights) if args.weights
        else str(project_dir / "results" / "train" / "weights" / "best.pt")
    )
    remote_model = weights_value.startswith(("http://", "grpc://"))
    weights_path = (
        str(weights_value) if remote_model else Path(weights_value).expanduser().resolve()
    )
    artifact_metadata = {} if remote_model else read_artifact_metadata(weights_path)
    artifact_format = detect_artifact_format(weights_path, artifact_metadata)

    if artifact_format == "pt":
        model, config, context = load_project_runtime_model(
            project_dir, weights_path, resolved
        )
        # Fold Conv + BatchNorm for inference, matching ultralytics' PyTorch inference
        # backend (its predictor passes fuse=True to AutoBackend, which fuses on load).
        # Weights are restored above, so folding here cannot change what was loaded, and
        # prediction never writes a checkpoint back out.
        model.fuse()
        context["device"] = model.device if hasattr(model, "device") else next(model.parameters()).device
        context["model_nc"] = int(model.nc)
        context["kpt_shape"] = tuple(model.kpt_shape)
        head = model.model[-1]
        head_name = context["head_name"]
        if head_name == "SimCCHead":
            context["topdown_input_size"] = tuple(map(int, head.input_size))
            context["simcc_split_ratio"] = float(head.simcc_split_ratio)
    else:
        config, context = load_project_runtime_context(project_dir, resolved=resolved)
        model_spec, head_name, scale = configure_project_model_spec(config, context)
        context.update({
            "model_spec": model_spec,
            "head_name": head_name,
            "scale": scale,
            "model_nc": int(model_spec.get("nc", 1)),
            "kpt_shape": tuple(model_spec.get("kpt_shape") or context["dataset"].get("kpt_shape")),
            "device": __import__("animalposetracker.project.model_context", fromlist=["resolve_device"])
            .resolve_device(torch, args.device or config.device),
        })
        model = ModelArtifactBackend(
            weights_path,
            artifact_format,
            context["device"],
            metadata=artifact_metadata,
            use_opencv_dnn=bool(resolved.flat_for("pose2d").get("dnn", False)),
        )
        if head_name == "SimCCHead":
            head_args = model_spec["head"][-1][3]
            context["topdown_input_size"] = tuple(map(int, head_args[1]))
            context["simcc_split_ratio"] = float(head_args[3])

    if head_name not in {"YOLOPoseHead", "SimCCHead"}:
        raise NotImplementedError(f"Project prediction does not support model head {head_name!r}")
    dataset_names = context["dataset"].get("names") or {}
    dataset_names = list(dataset_names.values()) if isinstance(dataset_names, dict) else list(dataset_names)
    context["class_names"] = context["project"].get("classes_name") or dataset_names
    context["skeleton"] = context["project"].get("skeleton") or context["dataset"].get("skeleton") or []

    metadata_input_size = artifact_metadata.get("input_size")
    if head_name == "YOLOPoseHead" and metadata_input_size:
        config.image_size = int(metadata_input_size[0])
    elif head_name == "SimCCHead" and metadata_input_size:
        context["topdown_input_size"] = tuple(map(int, metadata_input_size[:2]))
    if args.image_size is not None:
        requested_size = int(args.image_size)
        if head_name == "SimCCHead":
            if tuple(context["topdown_input_size"]) != (requested_size, requested_size):
                raise ValueError(
                    "--imgsz cannot change the fixed AnimalViTPose SimCC input size; "
                    "change the model configuration instead"
                )
        elif artifact_format != "pt" and not artifact_metadata.get("dynamic", False):
            exported_size = tuple(map(int, metadata_input_size or (config.image_size, config.image_size)))
            if exported_size[:2] != (requested_size, requested_size):
                raise ValueError(
                    "--imgsz cannot change a fixed-size exported artifact; export with "
                    "--dynamic to use a different input size"
                )
        config.image_size = requested_size
    if head_name == "SimCCHead":
        context["preprocessing"] = dict(context["model_spec"].get("preprocessing") or {})

    project_dir = context["project_dir"]
    # The command belongs to the project: videos come from sources/videos, never from an
    # arbitrary path. `predict` is the entry point that accepts loose files.
    source_value = str(project_dir / "sources" / "videos")
    if head_name == "SimCCHead":
        if box_provider is not None and not hasattr(box_provider, "boxes_for_image"):
            box_provider = DetectorBoxProvider(box_provider)
        videos = _video_paths(source_value, project_dir, context["dataset"])
        if videos and box_provider is None:
            raise ValueError(
                "AnimalViTPose needs a detector for video prediction: pass --detector-weights"
            )
    else:
        videos = _video_paths(source_value, project_dir, context["dataset"])
    if not videos:
        raise ValueError(
            "pose2d reads videos only; use `predict` for images and dataset splits"
        )

    # Products always land in results/pose2d; the project layout is not configurable.
    config.output_dir = context["project_dir"] / "results" / "pose2d"
    # Inference overwrites: a rerun answers "what is the result now", and numbered
    # directories (camA2, camA3) only hide which one is current. Training keeps numbered
    # runs because each one is an experiment worth keeping.

    settings_values = {
        **context["resolved"].nested_for("pose2d"),
        **context["resolved"].nested_for("common"),
    }
    prediction_confidence = (
        args.conf
        if args.conf is not None
        else settings_values.get("confidence", PREDICT_NMS_CONF)
    )
    prediction_iou = (
        args.iou
        if args.iou is not None
        else settings_values.get("iou", PREDICT_NMS_IOU)
    )
    if not 0.0 <= float(prediction_confidence) <= 1.0:
        raise ValueError("Prediction confidence threshold must be between 0 and 1")
    if not 0.0 <= float(prediction_iou) <= 1.0:
        raise ValueError("Prediction NMS IoU threshold must be between 0 and 1")
    settings = {
        "confidence": float(prediction_confidence),
        "keypoint_confidence": float(settings_values.get("keypoint_confidence", 0.25)),
        "iou": float(prediction_iou),
        "max_detections": int(settings_values.get("max_det", PREDICT_NMS_MAX_DET)),
        "agnostic_nms": bool(settings_values.get("agnostic_nms", PREDICT_NMS_AGNOSTIC)),
        "show_boxes": bool(settings_values.get("show_boxes", True)),
        "show_labels": bool(settings_values.get("show_labels", True)),
        "show_confidence": bool(settings_values.get("show_conf", True)),
        "show_keypoints": bool(settings_values.get("show_keypoints", True)),
        "show_skeletons": bool(settings_values.get("show_skeletons", False)),
        "point_radius": int(settings_values.get("point_radius") or 4),
        "line_width": int(settings_values.get("line_width") or 2),
    }
    cli_settings = {
        "confidence": args.conf,
        "iou": args.iou,
        "max_detections": args.max_det,
        "keypoint_confidence": args.keypoint_score_threshold,
        "agnostic_nms": args.agnostic_nms,
        "show_boxes": args.show_boxes,
        "show_labels": args.show_labels,
        "show_confidence": args.show_confidence,
        "show_keypoints": args.show_keypoints,
        "show_skeletons": args.show_skeletons,
        "point_radius": args.point_radius,
        "line_width": args.line_width,
    }
    settings.update({key: value for key, value in cli_settings.items() if value is not None})
    # Tracking is not part of inference any more; the field stays in the config for the
    # live entry point, which still uses it.
    tracker_name = None
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _print_predict_banner(
        weights_path=weights_path,
        artifact_format=artifact_format,
        context=context,
        head_name=head_name,
        video_count=len(videos),
        tracker_name=tracker_name,
        output_dir=output_dir,
    )
    results = []
    video_frame_counts = {}
    tracked_results = []

    external_backend = artifact_format != "pt"
    started_at = time.time()

    # --clips narrows the run to a few recordings, e.g. --clips hand_0 hand_1. The clip is
    # the filename without the trailing _camX, the same key the later stages group by.
    if getattr(args, "clips", None):
        wanted = {str(clip) for clip in args.clips}
        videos = [video for video in videos
                  if Path(video).stem.rsplit("_", 1)[0] in wanted]
        if not videos:
            print(f"no videos match --clips {' '.join(sorted(wanted))}")
            return 1

    for video_path in videos:
        output_path = output_dir / "videos" / f"{_output_stem(video_path, videos)}.mp4"
        if head_name == "YOLOPoseHead":
            frame_predictor = lambda frame: _predict_frame(
                frame, model, config, context, settings, external_backend=external_backend
            )
        else:
            if box_provider is None:
                raise ValueError("AnimalViTPose video prediction requires an instance box provider")
            frame_predictor = lambda frame, path=video_path: _predict_topdown_image(
                frame,
                path,
                box_provider.boxes_for_image(frame, path),
                model,
                context,
                settings,
                external_backend=external_backend,
            )
        tracker = None
        processed_records = []
        reid_encoder = None

        video_progress = {"bar": None}

        def update_video_progress(current, total, name=video_path.name):
            bar = video_progress["bar"]
            if bar is None:
                bar = tqdm(
                    total=total if total > 0 else None,
                    desc=f"video {name}",
                    unit="frame",
                    dynamic_ncols=True,
                    leave=False,
                )
                video_progress["bar"] = bar
            elif total > 0 and bar.total != total:
                bar.total = total
                bar.refresh()
            if current > bar.n:
                bar.update(current - bar.n)

        video_records = []
        frame_count, processed_records = _write_video(
            video_path,
            None,
            frame_predictor,
            video_records,
            tracker=tracker,
            class_names=context["class_names"],
            progress_callback=update_video_progress,
            reid_encoder=reid_encoder,
        )
        if video_progress["bar"] is not None:
            video_progress["bar"].close()
        video_summary = {
            "source": str(video_path),
            "output": str(output_path),
            "frames": frame_count,
        }
        video_frame_counts[str(video_path)] = frame_count
        if tracker is not None:
            tracked_results.extend(processed_records)
            tracked_results.append(video_summary)
        results.append(video_summary)
        # One table per clip: hand_0_camA.csv. Written here rather than once at the end so
        # a folder of videos yields a folder of tables, the way Anipose's pose-2d does.
        _write_predictions_csv(
            [video_summary] + list(video_records),
            output_dir / f"{Path(video_path).stem}-2d-unfiltered.csv",
            {str(video_path): frame_count},
        )

    if args.render_2d:
        from animalposetracker.pose3d.render import load_skeleton, render_2d

        skeleton = load_skeleton(project_dir)
        video_dir = output_dir / "videos"
        for table in sorted(output_dir.glob("*.csv")):
            target = render_2d(table, video_dir, skeleton)
            print(f"wrote {target}")

    # Image sources are still one table, named after the image or after the run.
    else:
        row_count = sum(1 for _ in results)
    metadata_path = output_dir / "prediction_metadata.json"
    metadata_path.write_text(
        json.dumps({
            "model": str(weights_path),
            "model_format": artifact_format,
            "model_type": context["project"].get("model_type"),
            "split": context.get("prediction_split"),
            "tracker": tracker_name,
        }, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    video_frames = sum(int(result.get("frames", 0)) for result in results)
    elapsed = max(time.time() - started_at, 1e-6)
    print(
        f"Prediction complete: {len(videos)} videos, "
        f"{video_frames} video frames in {elapsed:.1f}s"
    )
    print(f"Predictions saved to {output_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(run())
