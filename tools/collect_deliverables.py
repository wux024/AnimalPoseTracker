"""Collect the rendered videos of the analysis projects into one classified tree.

Every project keeps its products where the pipeline wrote them, which is right for the
pipeline and awkward for looking at results. This builds a flat, human tree under
``--out`` that groups by project, then by kind (2D / 3D / combined), then by filter state,
and points each entry at the original file with a symlink -- the videos are not copied, so
the tree costs no space and never drifts from the source.

    python tools/collect_deliverables.py --out /path/to/deliverables \
        --projects /path/to/projects/KoiPose-* ...

``--prune`` removes entries whose target disappeared (a re-render deletes the old file
before writing the new one), so the tree can be refreshed after a render without hand
cleaning.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

STATES = ((False, False), (False, True), (True, False), (True, True))
NAMES = {False: "unfiltered", True: "filtered"}


def _label(project: Path) -> str:
    meta = yaml.safe_load((project / "project.yaml").read_text(encoding="utf-8")) or {}
    parts = [str(meta.get("project_name") or project.name), str(meta.get("model_type") or "")]
    scale = meta.get("model_scale")
    if scale:
        parts.append(str(scale))
    return "-".join(part for part in parts if part)


def _link(source: Path, target: Path, made: list, missing: list) -> None:
    if not source.is_file():
        missing.append(str(source))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        target.unlink()
    os.symlink(source, target)
    made.append(target)


def collect(project: Path, out: Path) -> tuple:
    name = _label(project)
    made: list = []
    missing: list = []
    analysis = project / "analysis"

    for state in (False, True):
        folder = out / name / "2D" / NAMES[state]
        for video in sorted((analysis / "pose2d" / NAMES[state] / "videos").glob("*.mp4")):
            _link(video, folder / video.name, made, missing)

    for state_2d, state_3d in STATES:
        stem = f"2d-{NAMES[state_2d]}__3d-{NAMES[state_3d]}"
        for video in sorted(
            (analysis / "pose3d" / f"2d-{NAMES[state_2d]}" / f"3d-{NAMES[state_3d]}" / "videos").glob("*.mp4")
        ):
            kind = "combined" if video.stem.endswith("-combined") else "3D"
            _link(video, out / name / kind / stem / video.name, made, missing)
    return made, missing


def prune(out: Path) -> int:
    removed = 0
    for path in sorted(out.rglob("*")):
        if path.is_symlink() and not path.exists():
            path.unlink()
            removed += 1
    for path in sorted(out.rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return removed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="directory where the links are collected")
    parser.add_argument("--projects", nargs="+", required=True)
    parser.add_argument("--prune", action="store_true", help="drop links whose target is gone")
    args = parser.parse_args(argv)

    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.prune:
        print(f"pruned {prune(out)} stale links")

    for name in args.projects:
        project = Path(name).expanduser().resolve()
        if not (project / "project.yaml").is_file():
            print(f"{project}: not a project, skipped")
            continue
        made, missing = collect(project, out)
        print(f"{_label(project)}: {len(made)} linked, {len(missing)} pending")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
