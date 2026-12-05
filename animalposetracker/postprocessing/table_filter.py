"""Column-wise smoothing for keypoint tables.

DeepLabCut separates inference (``analyze_videos``) from smoothing (``filterpredictions``),
and this mirrors that: prediction writes a table, a separate command smooths it. Both 2D
and 3D tables have the same shape -- one row per frame and instance, one column per
quantity -- so one implementation serves both.

The table is read once into a ``(rows, columns)`` float matrix. Smoothing then runs along
the time axis of one trajectory at a time: ``savgol_filter(..., axis=0)`` filters every
column in one call, and the median path pads with zeros and takes a sliding median, which
is what ``scipy.signal.medfilt`` does column by column. Placeholder rows (``instance = -1``,
written for frames without a detection) are left untouched, and gaps inside a real track
are interpolated only to inform the filter, then restored to NaN.

Only two things stay per-column: the interpolation of gaps (``np.interp`` takes one series
at a time) and the parse of a column that refuses to be numbers, which is left as written.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

#: Columns that carry measured values; ``frame`` is an index and is never smoothed.
_VALUE_PREFIXES = ("kp", "bbox_")
_VALUE_NAMES = ("score",)


def _is_value_column(name: str) -> bool:
    return name.startswith(_VALUE_PREFIXES) or name in _VALUE_NAMES


def _window_for(length: int, window: int) -> int:
    """The odd kernel the series can actually take, or 0 when it is too short to filter."""
    size = max(3, int(window))
    if size % 2 == 0:
        size += 1
    if size >= length:
        size = length if length % 2 == 1 else length - 1
    return size if size >= 3 else 0


def _smooth_block(block: np.ndarray, method: str, window: int, polyorder: int) -> np.ndarray:
    """Smooth a ``(frames, columns)`` block along time; NaN positions stay NaN.

    Columns with fewer than three finite values pass through untouched, which is what the
    per-column implementation did: there is nothing to fit.
    """
    from scipy.signal import savgol_filter

    finite = np.isfinite(block)
    usable = finite.sum(axis=0) >= 3
    if not usable.any():
        return block

    smoothed = block.copy()
    working = smoothed[:, usable]
    size = _window_for(working.shape[0], window)
    if size == 0:
        return block

    # Interpolate the gaps so the filter sees a continuous series; the positions are
    # restored to NaN afterwards. np.interp is one series at a time, hence the loop.
    column_mask = finite[:, usable]
    if not column_mask.all():
        positions = np.arange(working.shape[0])
        for column in range(working.shape[1]):
            present = column_mask[:, column]
            if present.all():
                continue
            working[~present, column] = np.interp(
                positions[~present], positions[present], working[present, column]
            )

    if method == "median":
        # scipy.signal.medfilt zero-pads and then takes a sliding median; the sliding
        # window makes that explicit so the whole block goes through one call.
        pad = size // 2
        padded = np.pad(working, ((pad, pad), (0, 0)), mode="constant", constant_values=0.0)
        windows = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)
        filtered = np.median(windows, axis=-1)
    else:
        order = max(1, min(int(polyorder), size - 1))
        filtered = savgol_filter(working, window_length=size, polyorder=order, axis=0)

    filtered = np.asarray(filtered, dtype=float)
    filtered[~column_mask] = np.nan
    smoothed[:, usable] = filtered
    return smoothed


def _read_rows(source: Path) -> Tuple[List[str], List[List[str]]]:
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        fields = next(reader, [])
        return fields, [row for row in reader]


def _value_matrix(rows: Sequence[Sequence[str]], positions: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """The value columns as floats, plus a mask saying which columns parsed cleanly.

    A column that refuses to parse stays exactly as it was written -- the old code skipped
    such a column too, and it may be a hand-edited note rather than a measurement.
    """
    numbers = np.full((len(rows), len(positions)), np.nan, dtype=float)
    parsed = np.zeros(len(positions), dtype=bool)
    for slot, column in enumerate(positions):
        cells = [row[column] if column < len(row) else "" for row in rows]
        try:
            numbers[:, slot] = np.array(
                [cell if cell else "nan" for cell in cells], dtype=float
            )
            parsed[slot] = True
        except ValueError:
            continue
    return numbers, parsed


def _track_groups(
    rows: Sequence[Sequence[str]], index: Dict[str, int]
) -> Dict[Tuple[str, str], List[int]]:
    """Row indices per trajectory, sorted by frame; placeholder rows stay out."""
    source_at = index.get("source")
    instance_at = index.get("instance")
    frame_at = index.get("frame")
    grouped: Dict[Tuple[str, str], List[int]] = {}
    for position, row in enumerate(rows):
        source = row[source_at] if source_at is not None and source_at < len(row) else ""
        instance = row[instance_at] if instance_at is not None and instance_at < len(row) else ""
        if instance in ("-1", ""):
            continue
        grouped.setdefault((source, instance), []).append(position)

    if frame_at is not None:
        for positions in grouped.values():
            positions.sort(
                key=lambda item: float(rows[item][frame_at] or 0)
                if frame_at < len(rows[item]) else 0
            )
    return grouped


def _formatted_text(numbers: np.ndarray) -> np.ndarray:
    """``%.6f`` for every finite cell, an empty string otherwise."""
    text = np.char.mod("%.6f", numbers)
    text[~np.isfinite(numbers)] = ""
    return text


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

    fields, rows = _read_rows(source)
    if not fields:
        raise ValueError(f"{source} has no value columns to smooth")

    positions = [position for position, name in enumerate(fields) if _is_value_column(name)]
    if not positions:
        raise ValueError(f"{source} has no value columns to smooth")

    numbers, parsed = _value_matrix(rows, positions)
    index = {name: position for position, name in enumerate(fields)}
    touched = np.zeros(len(rows), dtype=bool)
    columns = np.arange(len(positions))

    for positions_of_track in _track_groups(rows, index).values():
        chosen = np.asarray(positions_of_track, dtype=int)
        block = numbers[np.ix_(chosen, columns)]
        numbers[np.ix_(chosen, columns)] = _smooth_block(block, method, window, polyorder)
        touched[chosen] = True

    text = _formatted_text(numbers)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for position, row in enumerate(rows):
            if not touched[position]:
                writer.writerow(row)
                continue
            updated = list(row)
            updated.extend([""] * (len(fields) - len(updated)))
            for slot, column in enumerate(positions):
                if parsed[slot]:
                    updated[column] = text[position, slot]
            writer.writerow(updated)
    return len(rows)


__all__ = ["filter_table"]
