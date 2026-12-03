"""``animalpose-cli angles``: joint angles as a table of their own.

Anipose keeps angles in a separate ``angles/`` directory and this follows: coordinates in
``poses3d.csv``, angles in ``angles.csv``, both keyed by frame and instance. Keeping them
apart means a change to the angle definitions does not rewrite the geometry.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .angles import compute_angles, write_angles_csv


def _project_dir(config: str) -> Path:
    path = Path(config).expanduser().resolve()
    return path.parent.parent if path.name == "runtime.yaml" else path


def _clip_of(stem: str) -> str:
    """Strip every filter-state segment: hand_0-2d-filtered-3d-filtered -> hand_0."""
    states = ("-2d-unfiltered", "-2d-filtered", "-3d-filtered")
    stripped = True
    while stripped:
        stripped = False
        for state in states:
            if stem.endswith(state):
                stem = stem[: -len(state)]
                stripped = True
                break
    return stem


def _tables(project: Path) -> list:
    """Every 3D table under results/pose3d, skipping the derived ones."""
    root = project / "results" / "pose3d"
    if not root.is_dir():
        return []
    states = ("-2d-unfiltered", "-2d-filtered", "-3d-filtered")
    tables = []
    for table in sorted(root.glob("*.csv")):
        if table.stem.endswith("-angles"):
            continue
        if not any(table.stem.endswith(state) for state in states):
            continue
        tables.append(table)
    return tables


def run(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="animalpose-cli angles",
        description="Compute joint angles from the 3D keypoint tables.",
    )
    parser.add_argument("--config", default="configs/runtime.yaml",
                        help="project directory or its configs/runtime.yaml")
    parser.add_argument("--poses", help="one explicit 3D table instead of all of them")
    parser.add_argument("--clips", nargs="+",
                        help="only these recordings, e.g. --clips hand_0 hand_1")
    args = parser.parse_args(list(argv) if argv is not None else None)

    from .export import _configured_angles, load_poses

    project = _project_dir(args.config)
    declared = _configured_angles(project)
    if not declared:
        print("no `angles` in configs/dataset.yaml; nothing to compute")
        return 0

    tables = [Path(args.poses).expanduser()] if args.poses else _tables(project)
    if getattr(args, "clips", None):
        wanted = {str(clip) for clip in args.clips}
        tables = [table for table in tables if _clip_of(table.stem) in wanted]
    if not tables:
        print(f"no 3D tables under {project / 'results' / 'pose3d'}; run pose3d first")
        return 1

    for table in tables:
        if not table.is_file():
            print(f"skip missing {table}")
            continue
        payload = load_poses(table)
        columns, rows = compute_angles(payload, declared)
        output = table.with_name(f"{table.stem}-angles.csv")
        write_angles_csv(output, columns, rows)
        print(f"wrote {output} ({len(rows)} rows, {len(columns)} angle columns)")
    return 0


__all__ = ["run"]
