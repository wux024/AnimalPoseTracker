"""``filter-2d`` / ``filter-3d``: smooth a keypoint table, separate from inference.

Inference and smoothing are different jobs with different failures. Keeping them apart
means a re-filter never re-runs the network, and the smoothing parameters can be tuned
against one table without touching the weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from animalposetracker.postprocessing.table_filter import filter_table


def _project_dir(config: str) -> Path:
    path = Path(config).expanduser().resolve()
    return path.parent.parent if path.name == "runtime.yaml" else path


def _build_parser(kind: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"animalpose-cli filter-{kind}",
        description=f"Smooth the {kind} keypoint table column by column.",
    )
    parser.add_argument("--config", default="configs/runtime.yaml",
                        help="project directory or its configs/runtime.yaml")
    parser.add_argument("--input",
                        help="table to smooth (default: the project's existing tables)")
    parser.add_argument("--output",
                        help="destination (default: next to the input, suffixed '-filter')")
    parser.add_argument("--clips", nargs="+",
                        help="only these recordings, e.g. --clips hand_0 hand_1")
    parser.add_argument("--method", choices=("median", "savgol"), default="savgol")
    parser.add_argument("--window", type=int, default=5,
                        help="odd window length; larger smooths more (default: 5)")
    parser.add_argument("--polyorder", type=int, default=2,
                        help="Savitzky-Golay polynomial order (default: 2)")
    return parser


def _default_targets(kind: str, project: Path, clips=()) -> list:
    """Every table the stage before produced, narrowed to the requested clips."""
    wanted = set(clips or ())
    if kind == "2d":
        targets = sorted((project / "results" / "pose2d").glob("*-2d-unfiltered.csv"))
        if wanted:
            targets = [table for table in targets
                       if table.stem.rsplit("_", 1)[0] in wanted]
        return targets
    root = project / "results" / "pose3d"
    # Both 2D states get a 3D pass, so the full cross product exists.
    targets = sorted(list(root.glob("*-2d-unfiltered.csv"))
                     + list(root.glob("*-2d-filtered.csv")))
    if wanted:
        targets = [table for table in targets
                   if table.stem.rsplit("-2d-unfiltered", 1)[0] in wanted]
    return targets


def run(kind: str, argv=None) -> int:
    args = _build_parser(kind).parse_args(list(argv) if argv is not None else None)
    project = _project_dir(args.config)
    targets = ([Path(args.input).expanduser()] if args.input
               else _default_targets(kind, project, args.clips))
    if not targets:
        print(f"no {kind} tables found under {project / 'results'}")
        return 0
    for source in targets:
        if not source.is_file():
            print(f"skip missing {source}")
            continue
        if args.output:
            destination = Path(args.output).expanduser()
        elif kind == "2d":
            base = source.stem[: -len("-2d-unfiltered")]
            destination = source.with_name(f"{base}-2d-filtered{source.suffix}")
        else:
            destination = source.with_name(f"{source.stem}-3d-filtered{source.suffix}")
        rows = filter_table(source, destination, method=args.method,
                            window=args.window, polyorder=args.polyorder)
        print(f"{source} -> {destination} ({rows} rows, {args.method} w={args.window})")
    return 0


__all__ = ["run"]
