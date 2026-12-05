"""Where the analysis tables live.

The path is the provenance: which 2D state went in, and whether the 3D table was smoothed
afterwards. Nothing is encoded in a filename suffix, so the two filtering stages can be
combined without ever colliding or being confused for one another:

    analysis/pose2d/unfiltered/<clip>_<cam>.csv
    analysis/pose2d/filtered/<clip>_<cam>.csv
    analysis/pose3d/2d-unfiltered/3d-unfiltered/<clip>.csv
    analysis/pose3d/2d-unfiltered/3d-filtered/<clip>.csv   (3D smoothing on raw geometry)
    analysis/pose3d/2d-filtered/3d-unfiltered/<clip>.csv   (filtered 2D, triangulated)
    analysis/pose3d/2d-filtered/3d-filtered/<clip>.csv     (both)
    analysis/pose3d/angles/2d-<state>/3d-<state>/<clip>.csv
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "UNFILTERED", "FILTERED",
    "pose2d_dir", "pose3d_dir", "angles_dir", "table_paths", "pose3d_states",
]

UNFILTERED = "unfiltered"
FILTERED = "filtered"


def _state(filtered) -> str:
    if isinstance(filtered, str):
        return FILTERED if filtered == FILTERED else UNFILTERED
    return FILTERED if filtered else UNFILTERED


def pose2d_dir(project: Path, filtered=False) -> Path:
    """``analysis/pose2d/<state>``."""
    return Path(project) / "analysis" / "pose2d" / _state(filtered)


def pose3d_dir(project: Path, filtered_2d=False, filtered_3d=False) -> Path:
    """``analysis/pose3d/2d-<state>/3d-<state>``."""
    return (Path(project) / "analysis" / "pose3d"
            / f"2d-{_state(filtered_2d)}" / f"3d-{_state(filtered_3d)}")


def angles_dir(project: Path, filtered_2d=False, filtered_3d=False) -> Path:
    """Angles follow the 3D table they came from, so they repeat both states."""
    return (Path(project) / "analysis" / "pose3d" / "angles"
            / f"2d-{_state(filtered_2d)}" / f"3d-{_state(filtered_3d)}")


def pose3d_states() -> list:
    """Every ``(filtered_2d, filtered_3d)`` combination, in pipeline order."""
    return [(f2d, f3d) for f2d in (False, True) for f3d in (False, True)]


def table_paths(project: Path, kind: str = "pose3d", *state) -> list:
    """Every ``.csv`` in that directory, sorted; empty when the stage has not run."""
    if kind == "pose2d":
        directory = pose2d_dir(project, *state)
    else:
        directory = pose3d_dir(project, *state)
    return sorted(directory.glob("*.csv")) if directory.is_dir() else []
