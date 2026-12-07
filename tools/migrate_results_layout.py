"""Move a project's old ``results/`` products into the ``build/`` and ``analysis/`` trees.

Before the layout change a product announced its filter state in the file name
(``koipose1_camA-2d-filtered.csv``, ``koipose0-2d-unfiltered-3d-filtered.csv``); now the
state is a directory and the name is just the clip. This script reads the old names,
writes them under the directory the current code looks in, and leaves anything it does
not recognise where it is.

    python tools/migrate_results_layout.py --dry-run <project> [<project> ...]
    python tools/migrate_results_layout.py <project> [<project> ...]

``train``, ``val``, ``predict``, ``export`` move from ``results/<stage>`` to
``build/<stage>``. ``pose2d``/``pose3d`` tables move into ``analysis/``. ``compare`` and
anything else stay untouched: they are experiment leftovers, not products.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

_STATE = r"(unfiltered|filtered)"
_POSE2D = re.compile(rf"^(?P<stem>.+)-2d-{_STATE}$")
_POSE3D = re.compile(rf"^(?P<clip>.+)-2d-{_STATE}(?:-3d-{_STATE})?$")
_ANGLES = re.compile(rf"^(?P<clip>.+)-2d-{_STATE}(?:-3d-{_STATE})?-angles$")
_BUILD_STAGES = ("train", "val", "predict", "export", "inference")


def _move(source: Path, target: Path, dry_run: bool, moved: list, skipped: list) -> None:
    if target.exists():
        skipped.append(f"{target} exists")
        return
    moved.append(f"{source} -> {target}")
    if not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))


def migrate(project: Path, dry_run: bool) -> None:
    results = project / "results"
    if not results.is_dir():
        print(f"{project.name}: no results/")
        return

    moved: list = []
    skipped: list = []

    for stage in _BUILD_STAGES:
        old = results / stage
        if old.is_dir():
            _move(old, project / "build" / stage, dry_run, moved, skipped)

    pose2d = results / "pose2d"
    if pose2d.is_dir():
        for path in sorted(pose2d.iterdir()):
            match = _POSE2D.match(path.stem)
            if not match or path.suffix not in (".csv", ".json"):
                skipped.append(f"pose2d/{path.name}")
                continue
            state = match.group(2)
            target = project / "analysis" / "pose2d" / state / (match.group("stem") + path.suffix)
            _move(path, target, dry_run, moved, skipped)

    pose3d = results / "pose3d"
    if pose3d.is_dir():
        for path in sorted(pose3d.iterdir()):
            if path.suffix not in (".csv", ".json"):
                skipped.append(f"pose3d/{path.name}")
                continue
            tail = "-report" if path.stem.endswith("-report") else ""
            core = path.stem[: -len(tail)] if tail else path.stem
            if core.endswith("-angles"):
                match = _ANGLES.match(core)
                if not match:
                    skipped.append(f"pose3d/{path.name}")
                    continue
                two_d = match.group(2)
                three_d = match.group(3) or "unfiltered"
                target = (project / "analysis" / "pose3d" / "angles"
                          / f"2d-{two_d}" / f"3d-{three_d}" / (match.group("clip") + path.suffix))
                _move(path, target, dry_run, moved, skipped)
                continue
            match = _POSE3D.match(core)
            if not match:
                skipped.append(f"pose3d/{path.name}")
                continue
            two_d = match.group(2)
            three_d = match.group(3) or "unfiltered"
            target = (project / "analysis" / "pose3d" / f"2d-{two_d}" / f"3d-{three_d}"
                      / (match.group("clip") + tail + path.suffix))
            _move(path, target, dry_run, moved, skipped)

    print(f"{project.name}: {len(moved)} moved, {len(skipped)} skipped")
    for line in moved[:6]:
        print(f"  {line}")
    if len(moved) > 6:
        print(f"  ... {len(moved) - 6} more")
    for line in skipped[:6]:
        print(f"  left: {line}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("projects", nargs="+", help="project directories")
    parser.add_argument("--dry-run", action="store_true", help="report without moving")
    args = parser.parse_args(argv)

    for name in args.projects:
        project = Path(name).expanduser().resolve()
        if not (project / "project.yaml").is_file():
            print(f"{project}: not a project, skipped")
            continue
        migrate(project, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
