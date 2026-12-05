"""``animalpose-cli angles``: joint angles as a table of their own.

Anipose keeps angles in a separate ``angles/`` directory and this follows: coordinates in
``poses3d.csv``, angles in ``angles.csv``, both keyed by frame and instance. Keeping them
apart means a change to the angle definitions does not rewrite the geometry.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from animalposetracker.analysis.pose3d.angles import compute_angles, write_angles_csv


def _project_dir(config: str) -> Path:
    from animalposetracker.config.resolver import project_dir_from

    return project_dir_from(config)


def _clip_of(stem: str) -> str:
    """The clip a table belongs to; the state now lives in the directory, not the name."""
    return stem


def _tables(project: Path) -> list:
    """``(state, table)`` for every 3D table, one entry per filtering state."""
    from animalposetracker.analysis.layout import pose3d_states, table_paths

    return [((f2d, f3d), table)
            for f2d, f3d in pose3d_states()
            for table in table_paths(project, "pose3d", f2d, f3d)]


def run(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="animalpose-cli angles",
        description="Compute joint angles from the 3D keypoint tables.",
    )
    parser.add_argument("--config", default="project.yaml",
                        help="project directory or its project.yaml")
    parser.add_argument("--clips", nargs="+",
                        help="only these recordings, e.g. --clips hand_0 hand_1")
    args = parser.parse_args(list(argv) if argv is not None else None)
    from animalposetracker.project.gate import require_analysis

    if not require_analysis(args.config, "angles"):
        return 1

    from animalposetracker.analysis.pose3d.export import _configured_angles, load_poses

    project = _project_dir(args.config)
    declared = _configured_angles(project)
    if not declared:
        print("no `angles` in configs/dataset.yaml; nothing to compute")
        return 0

    tables = _tables(project)
    if getattr(args, "clips", None):
        wanted = {str(clip) for clip in args.clips}
        tables = [(state, table) for state, table in tables
                  if _clip_of(table.stem) in wanted]
    if not tables:
        print(f"no 3D tables under {project / 'results' / 'pose3d'}; run pose3d first")
        return 1

    from animalposetracker.analysis.layout import angles_dir

    for state, table in tables:
        if not table.is_file():
            print(f"skip missing {table}")
            continue
        payload = load_poses(table)
        columns, rows = compute_angles(payload, declared)
        output = angles_dir(project, *state) / f"{table.stem}.csv"
        write_angles_csv(output, columns, rows)
        print(f"wrote {output} ({len(rows)} rows, {len(columns)} angle columns)")
    return 0


__all__ = ["run"]
