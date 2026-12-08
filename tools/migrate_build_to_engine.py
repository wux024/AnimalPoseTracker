"""Rename ``build/`` to ``engine/`` and drop the leftover empty ``results/``.

The model-side products used to sit under ``build/``; the configuration tree is called
``engine`` and now the directory matches it. The old ``results/`` tree only survived as
empty directories after the product migration, so it goes when it holds nothing but
directories -- a ``results/`` that still carries files is reported and left alone.

    python tools/migrate_build_to_engine.py --root <projects> --dry-run
    python tools/migrate_build_to_engine.py --root <projects>
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _only_directories(path: Path) -> bool:
    return all(item.is_dir() for item in path.rglob("*"))


def migrate(project: Path, dry_run: bool) -> list:
    notes = []
    build = project / "build"
    engine = project / "engine"
    if build.is_dir():
        if engine.exists():
            notes.append(f"{project.name}: engine/ already exists, build/ left in place")
        else:
            if not dry_run:
                build.rename(engine)
            notes.append(f"{project.name}: build -> engine")
    results = project / "results"
    if results.is_dir():
        if _only_directories(results):
            if not dry_run:
                shutil.rmtree(results)
            notes.append(f"{project.name}: removed empty results/")
        else:
            notes.append(f"{project.name}: results/ still holds files, kept")
    return notes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="directory holding the projects")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    changed = kept = 0
    for project in sorted(p for p in root.iterdir() if (p / "project.yaml").is_file()):
        for note in migrate(project, args.dry_run):
            print(note)
            if "kept" in note or "left in place" in note:
                kept += 1
            else:
                changed += 1
    print(f"changed: {changed}, kept: {kept}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
