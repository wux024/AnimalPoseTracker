"""CSV read/write for the 3D keypoint table.

The 3D result is a table like the 2D one: one row per frame and instance, then an
``x``/``y``/``z``/``err``/``conf`` column group per keypoint. Keeping it in CSV means the
angles, the renderer, and any spreadsheet all read the same file, and a rejected keypoint
shows up as an empty cell instead of a nested ``valid`` flag.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

_PER_KEYPOINT_SUFFIXES = ("x", "y", "z", "err", "conf")


def _fmt(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not math.isfinite(number) else f"{number:.6f}"


def write_poses3d_csv(payload: Mapping[str, Any], path: Path | str) -> int:
    """Write the payload as a table; returns the number of instance rows."""
    destination = Path(path)
    frames = list(payload.get("frames") or [])
    keypoint_count = 0
    for entry in frames:
        for instance in entry.get("instances") or []:
            points = instance.get("keypoints_3d")
            if points is not None:
                keypoint_count = max(keypoint_count, len(points))

    columns = ["frame", "instance"]
    for index in range(keypoint_count):
        columns.extend(f"kp{index}_{suffix}" for suffix in _PER_KEYPOINT_SUFFIXES)

    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for entry in frames:
            frame = int(entry.get("frame", 0))
            for instance_index, instance in enumerate(entry.get("instances") or []):
                points = np.asarray(instance.get("keypoints_3d"), dtype=float)
                valid = np.asarray(instance.get("valid"), dtype=bool) \
                    if instance.get("valid") is not None else np.ones(len(points), dtype=bool)
                confidence = instance.get("confidence")
                errors = instance.get("reprojection_error")
                row: Dict[str, Any] = {"frame": frame, "instance": instance_index}
                for index in range(min(keypoint_count, len(points))):
                    if not bool(valid[index]):
                        continue  # leave the cell group empty: rejected point
                    row[f"kp{index}_x"] = _fmt(points[index][0])
                    row[f"kp{index}_y"] = _fmt(points[index][1])
                    row[f"kp{index}_z"] = _fmt(points[index][2])
                    if errors is not None and index < len(errors):
                        row[f"kp{index}_err"] = _fmt(errors[index])
                    if confidence is not None and index < len(confidence):
                        row[f"kp{index}_conf"] = _fmt(confidence[index])
                writer.writerow(row)
                rows += 1
    return rows


def read_poses3d_csv(path: Path | str, world_unit: str = "mm") -> Dict[str, Any]:
    """Rebuild the payload structure the renderer and angles expect."""
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        raw_rows = list(reader)

    indices = sorted({
        int(name[2:].split("_", 1)[0])
        for name in fields
        if name.startswith("kp") and "_" in name[2:] and name[2:].split("_", 1)[0].isdigit()
    })

    frames: List[Dict[str, Any]] = []
    for row in raw_rows:
        try:
            frame = int(float(row.get("frame") or 0))
            instance_index = int(float(row.get("instance") or 0))
        except ValueError:
            continue
        points, valid, errors, confidence = [], [], [], []
        for index in indices:
            try:
                x = float(row.get(f"kp{index}_x") or "nan")
                y = float(row.get(f"kp{index}_y") or "nan")
                z = float(row.get(f"kp{index}_z") or "nan")
            except ValueError:
                x = y = z = float("nan")
            points.append([x, y, z])
            valid.append(bool(np.isfinite([x, y, z]).all()))
            errors.append(float(row.get(f"kp{index}_err") or "nan"))
            confidence.append(float(row.get(f"kp{index}_conf") or "nan"))
        instance = {
            "keypoints_3d": points,
            "valid": valid,
            "reprojection_error": errors,
            "confidence": confidence,
        }
        if frames and frames[-1]["frame"] == frame:
            frames[-1]["instances"].append(instance)
        else:
            frames.append({"frame": frame, "instances": [instance]})
    return {"schema": "pose3d", "world_unit": world_unit, "frames": frames}


__all__ = ["read_poses3d_csv", "write_poses3d_csv"]
