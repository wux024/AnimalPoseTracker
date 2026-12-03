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
    parser.add_argument("--config", required=True,
                        help="project directory or its configs/runtime.yaml")
    parser.add_argument("--input",
                        help="table to smooth (default: the project's existing tables)")
    parser.add_argument("--output",
                        help="destination (default: next to the input, suffixed '-filter')")
    parser.add_argument("--method", choices=("median", "savgol"), default="savgol")
    parser.add_argument("--window", type=int, default=5,
                        help="odd window length; larger smooths more (default: 5)")
    parser.add_argument("--polyorder", type=int, default=2,
                        help="Savitzky-Golay polynomial order (default: 2)")
    return parser


def _default_targets(kind: str, project: Path) -> list:
    if kind == "2d":
        return sorted((project / "results" / "pose2d").glob("*/predictions.csv"))
    return [project / "results" / "pose3d" / "poses3d.csv"]


def run(kind: str, argv=None) -> int:
    args = _build_parser(kind).parse_args(list(argv) if argv is not None else None)
    project = _project_dir(args.config)
    targets = [Path(args.input).expanduser()] if args.input else _default_targets(kind, project)
    if not targets:
        print(f"no {kind} tables found under {project / 'results'}")
        return 0
    for source in targets:
        if not source.is_file():
            print(f"skip missing {source}")
            continue
        destination = (
            Path(args.output).expanduser() if args.output
            else source.with_name(f"{source.stem}-filter{source.suffix}")
        )
        rows = filter_table(source, destination, method=args.method,
                            window=args.window, polyorder=args.polyorder)
        print(f"{source} -> {destination} ({rows} rows, {args.method} w={args.window})")
    return 0


__all__ = ["run"]
