"""``filter-2d`` / ``filter-3d``: smooth a keypoint table, separate from inference.

Inference and smoothing are different jobs with different failures. Keeping them apart
means a re-filter never re-runs the network, and the smoothing parameters can be tuned
against one table without touching the weights.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

from animalposetracker.postprocessing.table_filter import filter_table


def _project_dir(config: str) -> Path:
    from animalposetracker.config.resolver import project_dir_from

    return project_dir_from(config)


def _build_parser(kind: str, argv=None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"animalpose-cli filter-{kind}",
        description=f"Smooth the {kind} keypoint table along time.",
    )
    from animalposetracker.analysis.scope_defaults import scope_value

    def configured(key, fallback):
        return scope_value(argv, "filter", key, fallback)

    parser.add_argument("--config", default="project.yaml",
                        help="project directory or its project.yaml")
    parser.add_argument("--input",
                        help="table to smooth (default: the project's existing tables)")

    parser.add_argument("--clips", nargs="+",
                        help="only these recordings, e.g. --clips hand_0 hand_1")
    parser.add_argument("--method", choices=("median", "savgol"),
                        default=configured("method", "savgol"))
    parser.add_argument("--window", type=int, default=configured("window", 5),
                        help="odd window length; larger smooths more (default: 5)")
    parser.add_argument("--polyorder", type=int, default=configured("polyorder", 2),
                        help="Savitzky-Golay polynomial order (default: 2)")
    parser.add_argument("--workers", type=int, default=configured("workers", 0),
                        help="processes for the tables (default 0: one per table, capped at "
                             "the CPU count; 1 keeps everything in one process)")
    return parser


def _default_targets(kind: str, project: Path, clips=()) -> list:
    """``(source, destination)`` for every table the stage before produced."""
    from animalposetracker.analysis.layout import (
        pose2d_dir, pose3d_dir, table_paths,
    )

    wanted = set(clips or ())
    pairs = []
    if kind == "2d":
        for source in table_paths(project, "pose2d", False):
            if wanted and source.stem.rsplit("_", 1)[0] not in wanted:
                continue
            pairs.append((source, pose2d_dir(project, True) / source.name))
        return pairs
    # A 3D table from either 2D state can be smoothed; the copy stays under its own 2D state.
    for filtered_2d in (False, True):
        for source in table_paths(project, "pose3d", filtered_2d, False):
            if wanted and source.stem not in wanted:
                continue
            pairs.append((source, pose3d_dir(project, filtered_2d, True) / source.name))
    return pairs


def run(kind: str, argv=None) -> int:
    args = _build_parser(kind, argv).parse_args(list(argv) if argv is not None else None)
    from animalposetracker.project.gate import require_analysis

    if not require_analysis(args.config, "filter"):
        return 1

    project = _project_dir(args.config)
    if args.input:
        chosen = Path(args.input).expanduser().resolve()
        targets = [(chosen, _destination(kind, project, chosen))]
    else:
        targets = _default_targets(kind, project, args.clips)
    if not targets:
        print(f"no {kind} tables found in {project / 'analysis'}")
        return 0

    tasks = []
    for source, destination in targets:
        if not source.is_file():
            print(f"skip missing {source}")
            continue
        tasks.append((source, destination, args.method, args.window, args.polyorder))
    if not tasks:
        return 0

    workers = _worker_count(args.workers, [task[0] for task in tasks])
    if workers <= 1:
        for task in tasks:
            _report(_filter_one(task))
        return 0

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(_filter_one, tasks):
            _report(result)
    return 0


def _destination(kind: str, project: Path, source: Path) -> Path:
    """Where an explicit ``--input`` table's filtered copy belongs (same name, next state)."""
    from animalposetracker.analysis.layout import pose2d_dir, pose3d_dir

    if kind == "2d":
        return pose2d_dir(project, True) / source.name
    return pose3d_dir(project, False, True) / source.name


def _filter_one(task):
    """One table, in whichever process is running. Module level so spawn can pickle it."""
    source, destination, method, window, polyorder = task
    rows = filter_table(source, destination, method=method, window=window, polyorder=polyorder)
    return source, destination, rows, method, window


def _report(result) -> None:
    source, destination, rows, method, window = result
    print(f"{source} -> {destination} ({rows} rows, {method} w={window})")


def _worker_count(requested: int, sources: Sequence[Path]) -> int:
    """How many processes the tables are worth: one per table, capped at the CPU count.

    The tables of one recording are independent -- three cameras means three tasks -- and
    on Linux the workers fork in milliseconds. Windows pays a spawn per worker, which is
    still bounded by the table count; ``--workers 1`` keeps everything in one process.
    """
    if requested and requested > 0:
        return max(1, min(int(requested), len(sources)))
    if len(sources) < 2:
        return 1
    return max(1, min(len(sources), os.cpu_count() or 1))


__all__ = ["run"]
