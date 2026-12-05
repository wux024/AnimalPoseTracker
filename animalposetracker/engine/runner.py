"""Image-level prediction: model output in, source-pixel instances out.

This is the third step of the ``train`` → ``val`` → ``predict`` chain, and the piece
``pose2d`` builds its video pipeline on: frames go in one at a time or in a batch, the
same four arrays come out -- boxes in source pixels, scores, class ids, and keypoints
carrying a per-point confidence.

``inference/`` keeps its own torch-free decoding for exported artifacts; that path is
deliberately separate and is not built on this module.

A "detection" throughout is the 4-tuple ``(boxes, scores, classes, keypoints)``, one row
per instance.  ``boxes`` is ``(n, 4)`` in ``xyxy`` source pixels, ``keypoints`` is
``(n, k, 3)`` with ``x, y, score``.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from animalposetracker.data.topdown_defaults import ANIMALVITPOSE_PREPROCESSING
from animalposetracker.postprocessing.nms import pose_non_max_suppression
from animalposetracker.postprocessing.simcc_decode import simcc_argmax
from animalposetracker.preprocessing.letterbox import letterbox_image
from animalposetracker.preprocessing.topdown import _fix_aspect_ratio, _topdown_warp_matrix
from animalposetracker.rendering import PREDICTION_STYLE, draw_instance, pixel_box

Detections = Tuple[Any, Any, Any, Any]


def _letterbox(image: np.ndarray, size: int):
    canvas, scale, left, top = letterbox_image(image, size, size)
    return canvas, scale, float(left), float(top)


def _as_numpy(value):
    detach = getattr(value, "detach", None)
    return detach().cpu().numpy() if callable(detach) else np.asarray(value)


def _tensor_batch(canvases: Sequence[np.ndarray], device):
    """Stack letterboxed BGR frames into one ``(n, 3, h, w)`` float tensor."""
    import torch

    stacked = np.stack([
        cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1) for canvas in canvases
    ])
    return torch.from_numpy(np.ascontiguousarray(stacked)).to(
        device=device, dtype=torch.float32
    ).div_(255.0)


def _forward(tensor, model):
    """The decoded prediction block, shape ``(n, channels, candidates)``."""
    import torch

    with torch.inference_mode():
        output = model(tensor)
    if not isinstance(output, (tuple, list)) or len(output) != 2:
        raise TypeError("AnimalRTPose inference expects (decoded predictions, raw predictions)")
    return output[0]


def _nms(prediction, context, settings):
    spec = context.get("model_spec") or {}
    names = context.get("class_names") or {}
    shape = context.get("kpt_shape") or spec.get("kpt_shape") or (17, 3)
    num_classes = context.get("model_nc") or spec.get("nc") or len(names) or 1
    # The pose2d scope names the cap `max_det`; callers that never resolved that scope
    # only carry the predictor's own key, so both spellings resolve here.
    max_detections = settings.get("max_detections") or settings.get("max_det") or 300
    return pose_non_max_suppression(
        prediction.float(),
        num_classes=int(num_classes),
        num_keypoints=int(shape[0]),
        keypoint_dimensions=int(shape[1]),
        confidence_threshold=float(settings.get("confidence", 0.25)),
        iou_threshold=float(settings.get("iou", 0.45)),
        max_detections=int(max_detections),
        agnostic=bool(settings.get("agnostic_nms", False)),
        multi_label=False,  # prediction keeps only the best class, like Ultralytics predict
    )


def _to_source(detection, shape, geometry):
    """Undo the letterbox so boxes and keypoints land in source pixels."""
    scale, pad_x, pad_y = geometry[1], geometry[2], geometry[3]
    height, width = shape[:2]
    boxes, scores, classes, keypoints = detection
    if boxes.numel():
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / scale).clamp(0, width)
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / scale).clamp(0, height)
        keypoints[..., 0] = ((keypoints[..., 0] - pad_x) / scale).clamp(0, width)
        keypoints[..., 1] = ((keypoints[..., 1] - pad_y) / scale).clamp(0, height)
    return boxes, scores, classes, keypoints


def detect_images(
    images: Sequence[np.ndarray],
    model,
    config,
    context,
    settings,
) -> List[Detections]:
    """Run the one-stage pose head over N frames in a single forward pass.

    Native checkpoints only: the offline pipeline never sees an exported artifact, whose
    batch axis is fixed at whatever the export used. Deployment formats run through the
    live inference engine instead.
    """
    if not images:
        return []
    geometry = [_letterbox(image, config.image_size) for image in images]
    tensor = _tensor_batch([item[0] for item in geometry], context["device"])
    decoded = _nms(_forward(tensor, model), context, settings)
    return [
        _to_source(detection, image.shape, letterbox)
        for detection, image, letterbox in zip(decoded, images, geometry)
    ]


def detect_image(
    image: np.ndarray,
    model,
    config,
    context,
    settings,
) -> Detections:
    """One frame, same path as the batch, so both share a single decoder."""
    return detect_images([image], model, config, context, settings)[0]


def detect_topdown(
    image: np.ndarray,
    boxes: Sequence[Any],
    model,
    context,
) -> Detections:
    """Decode every supplied instance box with the SimCC head.

    The boxes of one frame are already known, so this never waits for future data.  Each
    crop still goes through the model on its own: SimCC decoding depends on the crop's
    own inverse warp, and the batch axis here buys nothing measurable at handful-of-boxes
    scale.
    """
    import torch

    original = image
    width, height = context["topdown_input_size"]
    padding = float(context["preprocessing"].get("bbox_padding", 1.25))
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

    collected = []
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
        collected.append((
            box.reshape(1, 4),
            np.asarray([float(keypoint_scores.mean())], dtype=np.float32),
            np.asarray([int(box_record.get("class_id", 0))], dtype=np.int64),
            keypoints[None],
        ))

    if not collected:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 0, 3), dtype=np.float32),
        )
    return (
        np.concatenate([item[0] for item in collected], axis=0),
        np.concatenate([item[1] for item in collected], axis=0),
        np.concatenate([item[2] for item in collected], axis=0),
        np.concatenate([item[3] for item in collected], axis=0),
    )


def _pixel_points(points_value, visible) -> List[Optional[Tuple[int, int]]]:
    """Integer pixel coordinate per keypoint, ``None`` where not visible."""
    rounded = np.rint(points_value[:, :2]).astype(int)
    return [
        tuple(int(value) for value in rounded[index]) if visible[index] else None
        for index in range(points_value.shape[0])
    ]


def _class_name(class_names: Sequence[str], class_value: int) -> str:
    return class_names[class_value] if class_value < len(class_names) else str(class_value)


def detections_to_records(detections: Detections, class_names: Sequence[str]) -> List[dict]:
    """The plain-dictionary form every product is written from.

    Keypoint confidences are kept unfiltered: filtering belongs to the drawing step and
    to the later temporal filter, not to the record that has to stay reversible.
    """
    boxes, scores, classes, keypoints = detections
    records = []
    for box, score, class_value, points in zip(boxes, scores, classes, keypoints):
        box_value = _as_numpy(box).reshape(-1)
        points_value = _as_numpy(points).astype(np.float32, copy=False)
        class_id = int(class_value)
        records.append({
            "bbox_xyxy": [float(value) for value in box_value.tolist()],
            "score": float(_as_numpy(score).item()),
            "class_id": class_id,
            "class_name": _class_name(class_names, class_id),
            "keypoints": points_value.tolist(),
        })
    return records


def draw_detections(
    image: np.ndarray,
    detections: Detections,
    class_names: Sequence[str],
    skeleton: Sequence[Sequence[int]],
    *,
    show_boxes: bool,
    show_labels: bool,
    show_confidence: bool,
    show_keypoints: bool,
    show_skeletons: bool,
    confidence_threshold: float,
    point_radius: int,
    line_width: int,
) -> np.ndarray:
    """A copy of ``image`` with every instance drawn on it, in the prediction style."""
    rendered = image.copy()
    boxes, scores, classes, keypoints = detections
    for box, score, class_id, points in zip(boxes, scores, classes, keypoints):
        box_value = _as_numpy(box).reshape(-1)
        score_value = float(_as_numpy(score).item())
        class_value = int(class_id)
        points_value = _as_numpy(points).astype(np.float32, copy=False)
        class_name = _class_name(class_names, class_value)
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
    return rendered


__all__ = [
    "Detections",
    "detect_image",
    "detect_images",
    "detect_topdown",
    "detections_to_records",
    "draw_detections",
]
