"""``animalpose-cli pose3d``: triangulate the project's 2D predictions into 3D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence

from animalposetracker.config.resolver import project_dir_from

from .calibration import CalibrationError
from .reconstruct import reconstruct_project


def _discover_sessions(project: Path, filtered: bool = False) -> dict:
    """Group the flat 2D tables by clip: hand_0_camA.csv -> hand_0: {camA: path}.

    The filename carries the clip, so nothing needs declaring up front and a new recording
    is picked up by rerunning.
    """
    root = project / "results" / "pose2d"
    if not root.is_dir():
        return {}
    wanted = "2d-filtered" if filtered else "2d-unfiltered"
    grouped = {}
    for table in sorted(root.glob(f"*-{wanted}.csv")):
        stem = table.stem[: -len(f"-{wanted}")]
        head, separator, tail = stem.rpartition("_")
        if not separator or not tail.lower().startswith("cam"):
            continue
        grouped.setdefault(head, {})[tail] = table
    return grouped


def run(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="animalpose-cli pose3d",
        description=(
            "Triangulate one predictions.json per camera into results/pose3d of a project "
            "created with --pose3d."
        ),
        epilog=(
            "By default each camera reads <project>/results/predict/<camera>/predictions.json "
            "and the calibration comes from <project>/configs/cameras.yaml."
        ),
    )
    parser.add_argument("--config", default="project.yaml", help="project runtime config")
    parser.add_argument("--calibration", help="camera calibration file (default: configs/cameras.yaml)")
    parser.add_argument("--association", default="index", choices=["index", "epipolar"],
                        help="how instances correspond across cameras: 'index' pairs the n-th "
                             "instance of every camera (only safe with one animal per frame), "
                             "'epipolar' matches them by the epipolar constraint (required when "
                             "several animals share a frame)")
    parser.add_argument("--max-sampson", type=float, default=25.0,
                        help="epipolar association: reject a pairing beyond this median Sampson "
                             "distance in px")
    parser.add_argument("--backend", default="numpy", choices=["auto", "numpy", "numba", "jax-gpu"],
                        help="batched solver: numpy needs nothing extra, numba and jax-gpu "
                             "need their extras")
    parser.add_argument("--no-refine", action="store_true",
                        help="skip the per-joint least-squares polish; the batched path gets "
                             "several times faster, the reprojection error grows slightly")
    parser.add_argument("--output", help="output directory (default: <project>/results/pose3d)")
    parser.add_argument("--confidence-threshold", type=float, default=0.05)
    parser.add_argument("--reprojection-threshold", type=float, default=8.0)
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--clips", nargs="+",
                        help="only triangulate these recordings, e.g. --clips hand_0 hand_1")
    parser.add_argument("--filtered", action="store_true",
                        help="triangulate the smoothed 2D tables (<clip>_<cam>-2d-filtered.csv)")
    parser.add_argument("--render-3d", action="store_true",
                        help="also render the 3D view")
    parser.add_argument("--check-sync", action="store_true",
                        help="estimate the frame offset between cameras and refuse a mismatch")
    args = parser.parse_args(list(argv) if argv is not None else None)

    project_dir = project_dir_from(args.config)
    pose_filter = None

    try:
        sessions = _discover_sessions(project_dir, filtered=bool(args.filtered))
        if args.clips:
            wanted = {str(clip) for clip in args.clips}
            sessions = {name: views for name, views in sessions.items() if name in wanted}
        if not sessions:
            print(f"no 2D tables under {project_dir / 'results' / 'pose2d'}; run pose2d first")
            return 1
        reports = []
        for session, views in sessions.items():
            print(f"pose3d {session}")
            reports.append((session, reconstruct_project(
                project_dir,
                session=session,
                filtered_input=bool(args.filtered),
                calibration_path=args.calibration,
                association=args.association,
                confidence_threshold=args.confidence_threshold,
                reprojection_threshold=args.reprojection_threshold,
                min_views=args.min_views,
                max_sampson_px=args.max_sampson,
                check_sync=bool(args.check_sync),
                pose_filter=pose_filter,
                backend=args.backend,
                refine=not args.no_refine,
            )))
    except (CalibrationError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"pose3d failed: {exc}")
        return 1

    if args.render_3d:
        from .render_cli import run as render_run

        config_arg = ["--config", str(Path(args.config).expanduser().resolve())]
        if args.clips:
            config_arg += ["--clips", *args.clips]
        print("render-3d")
        if render_run("3d", config_arg):
            print("render-3d failed")
            return 1

    target = project_dir / "results" / "pose3d"
    for session, report in reports:
        summary = report["summary"]
        print(
            f"pose3d {session}: {summary['frames']} frames | {summary['instances']} instances | "
            f"{summary['points']} points ({summary['dropped_ratio'] * 100:.1f}% dropped) | "
            f"reprojection median {summary['reprojection_median_px']} px, "
            f"p90 {summary['reprojection_p90_px']} px"
        )
        print(f"wrote {target / (session + '.csv')}"
              + (f" (+ {session}-filter.csv)" if report["outputs"]["poses3d_filtered"] else ""))

    return 0


__all__ = ["run"]
