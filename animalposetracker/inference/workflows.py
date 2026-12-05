"""Compose pose detections with tracking and temporal filtering.

The functions here form an optional analysis layer after model prediction. They
do not load models, read videos, or modify GUI/live-inference behavior.
"""

from copy import deepcopy
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from animalposetracker.inference.tracking import PoseDetection


def track_frame_predictions(
    detections: Sequence[Mapping[str, Any]],
    tracker,
    frame_index: int,
    frame=None,
    class_names: Optional[Sequence[str]] = None,
) -> list:
    """Attach sequence-local track IDs to one frame of pose predictions."""
    observations = [PoseDetection.from_mapping(item) for item in detections]
    tracked = tracker.update(observations, frame_index=frame_index, frame=frame)
    names = list(class_names or [])
    results = []
    for item in tracked:
        record = item.to_mapping()
        record["bbox_xyxy"] = (
            None if item.bbox_xyxy is None else list(item.bbox_xyxy)
        )
        record["keypoints"] = (
            None if item.keypoints is None
            else np.asarray(item.keypoints, dtype=np.float32).tolist()
        )
        record["embedding"] = (
            None if item.embedding is None
            else np.asarray(item.embedding, dtype=np.float32).tolist()
        )
        record["class_name"] = (
            names[item.class_id] if 0 <= item.class_id < len(names)
            else str(item.class_id)
        )
        results.append(record)
    return results


__all__ = [
    "track_frame_predictions",
]
