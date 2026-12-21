"""Offline 2D prediction over the project's videos: one table per clip, `.pt` only."""

import argparse
import hashlib
import sys
import threading
import time
from pathlib import Path
from queue import Full, Queue
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from animalposetracker.config import persist_overrides, resolve_scopes
from animalposetracker.config.resolver import project_dir_from
from animalposetracker.project.model_context import (
    load_project_runtime_model,
)
from animalposetracker.engine.runner import (
    detect_images,
    detect_topdown,
    detections_to_records,
)
from animalposetracker.postprocessing.nms_params import (
    PREDICT_NMS_AGNOSTIC,
    PREDICT_NMS_CONF,
    PREDICT_NMS_IOU,
    PREDICT_NMS_MAX_DET,
)
from animalposetracker.sources import VIDEO_SUFFIXES, collect_sources


def _output_stem(path: Path, peers: List[Path]) -> str:
    """Keep familiar output names while disambiguating equal stems from different folders."""
    path = Path(path).resolve()
    collisions = sum(Path(peer).stem.casefold() == path.stem.casefold() for peer in peers)
    if collisions <= 1:
        return path.stem
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    return f"{path.stem}_{digest}"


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


def _require_native_checkpoint(weights_value: str) -> str:
    """Accept a local ``.pt`` checkpoint; name the right entry point for anything else.

    The offline pipeline runs the training stack, so an exported artifact buys nothing and
    costs a second decoding path with slightly different numbers. Artifacts belong to the
    inference runtime, which is built to run without torch.
    """
    if str(weights_value).startswith(("http://", "grpc://")):
        raise ValueError(
            "pose2d reads a local .pt checkpoint; remote endpoints belong to the "
            "inference runtime"
        )
    path = str(Path(weights_value).expanduser().resolve())
    if Path(path).suffix.lower() != ".pt":
        raise ValueError(
            f"pose2d reads .pt checkpoints only (got {Path(path).name}); exported "
            "artifacts belong to the inference runtime, which runs without torch"
        )
    return path


def _write_video(
    source_path,
    output_path,
    batch_predictor,
    all_records,
    progress_callback=None,
    batch_size=1,
):
    """Run one video through ``batch_predictor`` and collect its per-frame records.

    Decoding runs in its own thread: ``cv2.read`` releases the GIL while it decompresses,
    so the next frames are ready by the time the model finishes the current batch.  The
    queue between the two is bounded, which stops a fast decoder from pulling the whole
    video into memory when the model is the slower side.

    ``batch_predictor`` takes a list of frames and returns one ``(rendered, records)`` per
    frame, in the same order; ``rendered`` may be ``None`` when nothing is being written.
    """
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
    total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    batch_size = max(1, int(batch_size))
    frames: "Queue" = Queue(maxsize=max(4, batch_size * 3))
    stop = threading.Event()
    failures = []

    def read_frames():
        """Hand decoded frames to the consumer until the video ends or it gives up."""
        try:
            while not stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                while not stop.is_set():
                    try:
                        frames.put(frame, timeout=0.2)
                        break
                    except Full:
                        continue
        except BaseException as error:  # re-raised by the consumer, not swallowed here
            failures.append(error)
        finally:
            while not stop.is_set():
                try:
                    frames.put(None, timeout=0.2)
                    break
                except Full:
                    continue

    frame_index = 0
    pending = []
    reader = None

    def consume(batch):
        nonlocal frame_index
        outputs = batch_predictor(batch)
        if len(outputs) != len(batch):
            raise RuntimeError(
                f"the batch predictor returned {len(outputs)} results for {len(batch)} frames"
            )
        for frame, (rendered, records) in zip(batch, outputs):
            if writer is not None and rendered is not None:
                writer.write(rendered)
            all_records.append({
                "source": str(source_path),
                "frame": frame_index,
                "predictions": records,
            })
            frame_index += 1
        if progress_callback is not None:
            progress_callback(frame_index, total_frames)

    try:
        if progress_callback is not None:
            progress_callback(0, total_frames)
        reader = threading.Thread(target=read_frames, name="pose2d-reader", daemon=True)
        reader.start()
        while True:
            item = frames.get()
            if item is not None:
                pending.append(item)
                if len(pending) < batch_size:
                    continue
            if pending:
                consume(pending)
                pending = []
            if item is None:
                break
        if failures:
            raise failures[0]
    finally:
        stop.set()
        if reader is not None:
            reader.join(timeout=2.0)
        capture.release()
        if writer is not None:
            writer.release()
    return frame_index


def _make_argument_parser():
    from dataclasses import fields


    parser = argparse.ArgumentParser(
        prog="animalpose-cli pose2d",
        description="Predict AnimalRTPose or AnimalViTPose on a project dataset split.",
    )
    parser.add_argument(
        "--config",
        default="project.yaml",
        help="Project directory or its project.yaml",
    )
    parser.add_argument("--weights",
                        help="Pose checkpoint, .pt only (default: engine/train/weights/best.pt)")
    parser.add_argument(
        "--clips", nargs="+",
        help="only process these recordings, e.g. --clips hand_0 hand_1 (the filename part "
             "before the trailing _camX)",
    )
    parser.add_argument("--render-2d", action="store_true",
                        help="also draw the 2D keypoints back onto each source video")
    parser.add_argument(
        "--video-batch", dest="video_batch", type=int,
        help="frames per forward pass (default: the project setting, 8); 1 disables batching",
    )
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
        help="Square input size for YOLO pose models; defaults to the project's setting",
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
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _parse_float_list(value: str) -> Tuple[float, ...]:
    try:
        return tuple(float(item.strip()) for item in str(value).split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated numbers") from exc


def _print_predict_banner(
    *,
    weights_path,
    context: Dict[str, Any],
    head_name: str,
    video_count: int,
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
    rows = [
        ("Model", f"{model_type}-{model_scale}".rstrip("-")),
        ("Weights", str(weights_path)),
        ("Head", str(head_name)),
        ("Source", " · ".join(source_parts) if source_parts else "dataset split"),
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
    "video_batch": "video_batch",
}


def run(argv=None, box_provider: InstanceBoxProvider = None) -> int:
    args = _make_argument_parser().parse_args(argv)
    from animalposetracker.project.gate import require_analysis

    if not require_analysis(args.config, "pose2d"):
        return 1
    config_path = Path(args.config).expanduser().resolve()
    project_dir = project_dir_from(config_path)
    # A two-stage model needs --detector-weights; a one-stage model simply omits it. The
    # project only decides where that file lives (build/detector/<name>.pt), not whether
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
            overrides[f"pose2d.{key}"] = value
    resolved = resolve_scopes(
        project_dir, ("common", "train", "pose2d"), overrides=overrides
    )
    # The configuration doubles as this project's argument record: a threshold passed once
    # stays for the next run. Device is excluded because it is a property of the machine.
    persist_overrides(project_dir, overrides, skip=("common.device",))
    weights_value = (
        str(args.weights) if args.weights
        else str(project_dir / "engine" / "train" / "weights" / "best.pt")
    )
    weights_path = _require_native_checkpoint(weights_value)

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

    if head_name not in {"YOLOPoseHead", "SimCCHead"}:
        raise NotImplementedError(f"Project prediction does not support model head {head_name!r}")
    dataset_names = context["dataset"].get("names") or {}
    dataset_names = list(dataset_names.values()) if isinstance(dataset_names, dict) else list(dataset_names)
    context["class_names"] = context["project"].get("classes_name") or dataset_names
    context["skeleton"] = context["project"].get("skeleton") or context["dataset"].get("skeleton") or []

    if args.image_size is not None:
        requested_size = int(args.image_size)
        if head_name == "SimCCHead":
            if tuple(context["topdown_input_size"]) != (requested_size, requested_size):
                raise ValueError(
                    "--imgsz cannot change the fixed AnimalViTPose SimCC input size; "
                    "change the model configuration instead"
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
        videos = collect_sources(source_value, project_dir, context["dataset"], VIDEO_SUFFIXES)
        if videos and box_provider is None:
            raise ValueError(
                "AnimalViTPose needs a detector for video prediction: pass --detector-weights"
            )
    else:
        videos = collect_sources(source_value, project_dir, context["dataset"], VIDEO_SUFFIXES)
    if not videos:
        raise ValueError(
            "pose2d reads videos only; use `predict` for images and dataset splits"
        )

    # Products always land in analysis/pose2d; the project layout is not configurable.
    config.output_dir = context["project_dir"] / "analysis" / "pose2d"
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
        "video_batch": int(settings_values.get("video_batch") or 8),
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
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _print_predict_banner(
        weights_path=weights_path,
        context=context,
        head_name=head_name,
        video_count=len(videos),
        output_dir=output_dir,
    )
    results = []
    video_frame_counts = {}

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
        from animalposetracker.analysis.layout import pose2d_dir

        output_path = pose2d_dir(project_dir) / "videos" / f"{_output_stem(video_path, videos)}.mp4"
        if head_name == "YOLOPoseHead":
            def predict_batch(frames, model=model):
                decoded = detect_images(frames, model, config, context, settings)
                # The table is the product here; render-2d draws the video afterwards from
                # that table, so nothing is annotated in this pass.
                return [(None, detections_to_records(item, context["class_names"]))
                        for item in decoded]
        else:
            if box_provider is None:
                raise ValueError("AnimalViTPose video prediction requires an instance box provider")

            def predict_batch(frames, path=video_path):
                outputs = []
                for frame in frames:
                    decoded = detect_topdown(
                        frame,
                        box_provider.boxes_for_image(frame, path),
                        model,
                        context,
                    )
                    outputs.append((None, detections_to_records(decoded, context["class_names"])))
                return outputs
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
        frame_count = _write_video(
            video_path,
            None,
            predict_batch,
            video_records,
            progress_callback=update_video_progress,
            batch_size=settings["video_batch"],
        )
        if video_progress["bar"] is not None:
            video_progress["bar"].close()
        video_summary = {
            "source": str(video_path),
            "output": str(output_path),
            "frames": frame_count,
        }
        video_frame_counts[str(video_path)] = frame_count
        results.append(video_summary)
        # One table per clip: hand_0_camA.csv. Written here rather than once at the end so
        # a folder of videos yields a folder of tables, the way Anipose's pose-2d does.
        from animalposetracker.analysis.layout import pose2d_dir

        _write_predictions_csv(
            [video_summary] + list(video_records),
            pose2d_dir(project_dir) / f"{Path(video_path).stem}.csv",
            {str(video_path): frame_count},
        )

    if args.render_2d:
        from animalposetracker.rendering.video2d import load_skeleton, render_2d

        skeleton = load_skeleton(project_dir)
        video_dir = output_dir / "videos"
        for table in sorted(pose2d_dir(project_dir).glob("*.csv")):
            target = render_2d(
                table, video_dir, skeleton,
                show_boxes=bool(settings["show_boxes"]),
                show_labels=bool(settings["show_labels"]),
                show_confidence=bool(settings["show_confidence"]),
                show_keypoints=bool(settings["show_keypoints"]),
                show_skeletons=bool(settings["show_skeletons"]),
                line_width=int(settings["line_width"]),
                point_radius=int(settings["point_radius"]),
                keypoint_confidence=float(settings["keypoint_confidence"]),
            )
            print(f"wrote {target}")

    video_frames = sum(int(result.get("frames", 0)) for result in results)
    elapsed = max(time.time() - started_at, 1e-6)
    print(
        f"Prediction complete: {len(videos)} videos, "
        f"{video_frames} video frames in {elapsed:.1f}s"
    )
    print(f"Predictions saved to {output_dir}")

    from animalposetracker.analysis.scope_defaults import analysis_state

    filtered_2d, _filtered_3d = analysis_state(argv)
    if filtered_2d:
        # The analysis is configured for smoothed 2D tables, so produce them here rather
        # than making the caller remember a separate filter-2d pass.
        from animalposetracker.analysis.commands.filter import run as filter_run

        filter_args = ["--config", str(project_dir)]
        if getattr(args, "clips", None):
            filter_args += ["--clips", *[str(clip) for clip in args.clips]]
        print("filter-2d (common.filtered_2d = true)")
        if filter_run("2d", filter_args):
            print("filter-2d failed")
            return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(run())
