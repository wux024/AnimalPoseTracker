"""Column-wise smoothing for keypoint tables.

DeepLabCut separates inference (``analyze_videos``) from smoothing (``filterpredictions``),
and this mirrors that: prediction writes a table, a separate command smooths it. Both 2D
and 3D tables have the same shape -- one row per frame and instance, one column per
quantity -- so one implementation serves both.

Rows are smoothed per ``(source, instance)`` group: that is the trajectory. Placeholder rows
(``instance = -1``, written for frames without a detection) are left untouched, and gaps
inside a real track are interpolated only to inform the filter, then restored to NaN.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

#: Columns that carry measured values; ``frame`` is an index and is never smoothed.
_VALUE_PREFIXES = ("kp", "bbox_")
_VALUE_NAMES = ("score",)


def _smooth_series(values: np.ndarray, method: str, window: int, polyorder: int) -> np.ndarray:
    """Smooth one column; NaN positions stay NaN, short series pass through."""
    from scipy.signal import medfilt, savgol_filter

    finite = np.isfinite(values)
    if finite.sum() < 3:
        return values
    filled = values.astype(float).copy()
    if not finite.all():
        indices = np.arange(len(values))
        filled[~finite] = np.interp(indices[~finite], indices[finite], values[finite])

    size = max(3, int(window))
    if size % 2 == 0:
        size += 1
    if size >= len(values):
        size = len(values) if len(values) % 2 == 1 else len(values) - 1
    if size < 3:
        return values

    if method == "median":
        smoothed = medfilt(filled, kernel_size=size)
    else:
        order = max(1, min(int(polyorder), size - 1))
        smoothed = savgol_filter(filled, window_length=size, polyorder=order)
    smoothed = np.asarray(smoothed, dtype=float)
    smoothed[~finite] = np.nan
    return smoothed


def filter_table(
    input_path: Path | str,
    output_path: Path | str,
    method: str = "savgol",
    window: int = 5,
    polyorder: int = 2,
) -> int:
    """Smooth every value column per (source, instance) track. Returns rows written."""
    source = Path(input_path)
    destination = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"table not found: {source}")
    if method not in {"median", "savgol"}:
        raise ValueError(f"method must be median or savgol, got {method!r}")

    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    value_columns = [
        name for name in fields
        if name.startswith(_VALUE_PREFIXES) or name in _VALUE_NAMES
    ]
    if not value_columns:
        raise ValueError(f"{source} has no value columns to smooth")

    grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for row in rows:
        key = (row.get("source", ""), row.get("instance", ""))
        grouped.setdefault(key, []).append(row)

    for (_, instance), group in grouped.items():
        if instance in ("-1", ""):
            continue  # placeholder row for a frame without a detection
        group.sort(key=lambda item: int(float(item.get("frame") or 0)))
        for column in value_columns:
            try:
                values = np.array([float(item.get(column) or "nan") for item in group], dtype=float)
            except ValueError:
                continue
            smoothed = _smooth_series(values, method, window, polyorder)
            for item, value in zip(group, smoothed):
                item[column] = "" if not math.isfinite(float(value)) else f"{float(value):.6f}"

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


__all__ = ["filter_table"]
