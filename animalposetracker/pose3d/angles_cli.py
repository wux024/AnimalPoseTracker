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


def run(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="animalpose-cli angles",
        description="Compute joint angles from the 3D keypoint table.",
    )
    parser.add_argument("--config", required=True,
                        help="project directory or its configs/runtime.yaml")
    parser.add_argument("--poses",
                        help="3D table (default: results/pose3d/poses3d.csv)")
    parser.add_argument("--output", help="angle table (default: results/pose3d/angles.csv)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    from .export import _configured_angles, load_poses

    project = _project_dir(args.config)
    poses_path = Path(args.poses).expanduser() if args.poses else (
        project / "results" / "pose3d" / "poses3d.csv"
    )
    if not poses_path.is_file():
        print(f"no 3D table at {poses_path}; run pose3d first")
        return 1
    declared = _configured_angles(project)
    if not declared:
        print("no `angles` in configs/dataset.yaml; nothing to compute")
        return 0

    payload = load_poses(poses_path)
    columns, rows = compute_angles(payload, declared)
    output = Path(args.output).expanduser() if args.output else poses_path.with_name("angles.csv")
    write_angles_csv(output, columns, rows)
    print(f"wrote {output} ({len(rows)} rows, {len(columns)} angle columns)")
    return 0


__all__ = ["run"]
