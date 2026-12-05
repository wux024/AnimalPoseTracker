"""Joint angles from a pose3d sequence.

Anipose asks the user to list (a, b, c) triples in its config and computes the angle at
``b``. This module does the same and nothing more: which joint matters is a judgement about
the experiment, so a project that declares no ``angles`` gets no angle output rather than a
guess derived from the skeleton's degree counts.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

Triple = Tuple[int, int, int]


def joint_angle(first: np.ndarray, vertex: np.ndarray, third: np.ndarray) -> float:
    """Flexion at ``vertex`` in degrees: the angle between the two limbs, 0-180."""
    a = np.asarray(first, dtype=np.float64) - vertex
    b = np.asarray(third, dtype=np.float64) - vertex
    length_a = float(np.linalg.norm(a))
    length_b = float(np.linalg.norm(b))
    if length_a <= 1e-9 or length_b <= 1e-9:
        return math.nan
    cosine = float(np.clip(np.dot(a, b) / (length_a * length_b), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _frame_axes(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Two unit vectors spanning the plane perpendicular to ``axis``."""
    z = axis / np.linalg.norm(axis)
    x = np.array([1.0, 0.0, 0.0]) - z * float(np.dot(z, np.array([1.0, 0.0, 0.0])))
    if np.linalg.norm(x) <= 1e-9:
        x = np.array([0.0, 1.0, 0.0]) - z * float(np.dot(z, np.array([0.0, 1.0, 0.0])))
    x = x / np.linalg.norm(x)
    return x, np.cross(z, x)


def axis_angle(first: np.ndarray, vertex: np.ndarray, third: np.ndarray) -> float:
    """Rotation of the third limb about the ``vertex -> first`` axis, -180..180.

    Flexion says how far a joint bends; this says which way the following segment is turned
    around the bone itself, which is the quantity Anipose needed to explain fly walking.
    """
    axis = np.asarray(first, dtype=np.float64) - vertex
    limb = np.asarray(vertex, dtype=np.float64) - np.asarray(third, dtype=np.float64)
    if float(np.linalg.norm(axis)) <= 1e-9:
        return math.nan
    x, y = _frame_axes(axis)
    return math.degrees(math.atan2(float(np.dot(limb, y)), float(np.dot(limb, x))))


def cross_axis_angle(first: np.ndarray, vertex: np.ndarray, third: np.ndarray) -> float:
    """Same rotation measured about ``BA x BC``, the plane normal of the joint itself."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(vertex, dtype=np.float64)
    c = np.asarray(third, dtype=np.float64)
    normal = np.cross(a - b, b - c)
    if float(np.linalg.norm(normal)) <= 1e-9:
        return math.nan
    x, y = _frame_axes(normal)
    point = c - a
    return math.degrees(math.atan2(float(np.dot(point, y)), float(np.dot(point, x))))


ANGLE_FUNCTIONS = {
    "flex": joint_angle,
    "axis": axis_angle,
    "cross-axis": cross_axis_angle,
}


def parse_angle_definition(name: str, spec: Sequence[Any]) -> Tuple[str, Triple]:
    """One triple per joint; the three measures are all derived from it."""
    values = list(spec)
    if len(values) != 3:
        raise ValueError(f"angle '{name}' must be [a, b, c], got {spec!r}")
    return str(name), tuple(int(value) for value in values)


def measure_columns(name: str) -> List[str]:
    return [f"{name}_flex", f"{name}_axis", f"{name}_crossaxis"]


def compute_angles(
    payload: Mapping[str, Any],
    angles: Mapping[str, Sequence[Any]],
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Per-frame rows; every declared triple yields flexion, axis and cross-axis angles.

    AdamPosePlug's ``DataAnalysis.compute_angles`` works the same way: three points carry
    three independent measures, so computing only flexion throws two of them away.
    """
    resolved: Dict[str, Triple] = {}
    for name, spec in angles.items():
        label, triple = parse_angle_definition(str(name), spec)
        resolved[label] = triple
    if not resolved:
        raise ValueError("no angles declared; list (a, b, c) triples under `angles` in dataset.yaml")

    columns: List[str] = []
    for name in resolved:
        columns.extend(measure_columns(name))

    rows: List[Dict[str, Any]] = []
    for entry in payload.get("frames") or []:
        frame = int(entry["frame"])
        for instance_index, instance in enumerate(entry.get("instances") or []):
            points = np.asarray(instance.get("keypoints_3d"), dtype=np.float64)
            valid = np.asarray(instance.get("valid"), dtype=bool)
            if points.ndim != 2 or points.shape[0] == 0:
                continue
            row: Dict[str, Any] = {"frame": frame, "instance": instance_index}
            for name, (first, middle, third) in resolved.items():
                flex_key, axis_key, cross_key = measure_columns(name)
                if max(first, middle, third) >= len(valid) or not (
                    valid[first] and valid[middle] and valid[third]
                ):
                    row[flex_key] = row[axis_key] = row[cross_key] = math.nan
                    continue
                first_point, middle_point, third_point = (
                    points[first], points[middle], points[third]
                )
                row[flex_key] = joint_angle(first_point, middle_point, third_point)
                row[axis_key] = axis_angle(first_point, middle_point, third_point)
                row[cross_key] = cross_axis_angle(first_point, middle_point, third_point)
            rows.append(row)
    return columns, rows


def write_angles_csv(path: Path | str, columns: Sequence[str],
                     rows: Sequence[Mapping[str, Any]]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ["frame", "instance"] + list(columns)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return destination


__all__ = ["axis_angle", "compute_angles", "cross_axis_angle", "joint_angle",
           "measure_columns", "parse_angle_definition", "write_angles_csv"]
