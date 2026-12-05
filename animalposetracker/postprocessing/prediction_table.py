"""Read a keypoint table back into per-frame records.

``pose2d`` writes one row per instance -- ``source, frame, instance, bbox_*, score,
kp{i}_x/y/conf`` -- while triangulation, rendering and 3D export all want the records grouped
by frame. The conversion lives here so those three do not each carry their own copy.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple


def read_prediction_table(path: Path) -> List[Dict[str, Any]]:
    """Rebuild per-frame records from the flat table ``pose2d`` writes.

    Rows are regrouped by ``(source, frame)`` because that is the shape triangulation wants
    when several instances share a frame. A rejected keypoint stays ``nan`` rather than
    disappearing, so the keypoint indices hold their meaning.
    """
    grouped: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        keypoint_indices = sorted({
            int(name[2:-2]) for name in fields
            if name.startswith("kp") and name.endswith("_x") and name[2:-2].isdigit()
        })
        for row in reader:
            source = row.get("source") or ""
            try:
                frame = int(float(row.get("frame") or 0))
            except ValueError:
                continue
            key = (source, frame)
            record = grouped.setdefault(key, {"source": source, "frame": frame, "predictions": []})
            keypoints = []
            for index in keypoint_indices:
                try:
                    keypoints.append([
                        float(row.get(f"kp{index}_x") or "nan"),
                        float(row.get(f"kp{index}_y") or "nan"),
                        float(row.get(f"kp{index}_conf") or "nan"),
                    ])
                except ValueError:
                    keypoints.append([float("nan")] * 3)
            bbox = None
            try:
                bbox = [float(row[f"bbox_{side}"]) for side in ("x1", "y1", "x2", "y2")]
            except (KeyError, TypeError, ValueError):
                bbox = None
            score_text = row.get("score")
            try:
                score = float(score_text) if score_text not in (None, "") else None
            except ValueError:
                score = None
            record["predictions"].append({
                "bbox_xyxy": bbox,
                "score": score,
                "keypoints": keypoints,
            })
    if not grouped:
        raise ValueError(f"{path} holds no prediction rows")
    return [grouped[key] for key in sorted(grouped)]


__all__ = ["read_prediction_table"]
