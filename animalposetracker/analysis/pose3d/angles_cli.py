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
    from animalposetracker.analysis.scope_defaults import analysis_state

    project = _project_dir(args.config)
    declared = _configured_angles(project)
    if not declared:
        print("no angles.joints in configs/analysis.yaml; nothing to compute")
        return 0

    # One pair of states, picked by the project, decides which table this reads; scanning
    # the other combinations would write angle tables nothing asked for.
    filtered_2d, filtered_3d = analysis_state(argv)

    from animalposetracker.analysis.layout import angles_dir, table_paths

    tables = table_paths(project, "pose3d", filtered_2d, filtered_3d)
    if getattr(args, "clips", None):
        wanted = {str(clip) for clip in args.clips}
        tables = [table for table in tables if _clip_of(table.stem) in wanted]
    if not tables:
        print(f"no 3D tables under {project / 'analysis' / 'pose3d'}; run pose3d first")
        return 1

    for table in tables:
        if not table.is_file():
            print(f"skip missing {table}")
            continue
        payload = load_poses(table)
        columns, rows = compute_angles(payload, declared)
        output = angles_dir(project, filtered_2d, filtered_3d) / f"{table.stem}.csv"
        write_angles_csv(output, columns, rows)
        print(f"wrote {output} ({len(rows)} rows, {len(columns)} angle columns)")
    return 0


__all__ = ["run"]
