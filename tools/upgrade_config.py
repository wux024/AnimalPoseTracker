"""Rewrite a pre-refactor runtime.yaml to the current shape.

The configuration refactor renamed three groups and merged two keys:

    train.shared.runtime       -> train.runtime
    train.shared.training      -> train.schedule
    train.metrics              -> metrics (its own scope)
    train.models.<n>.validation  removed; the thresholds live in predict now
    export.half / export.int8  -> export.bits

This is a manual tool. Nothing calls it at load time -- an unconverted project
is expected to be converted once, then left alone.

Examples:

    python tools/upgrade_config.py projects/foo/configs/runtime.yaml --in-place
    python tools/upgrade_config.py projects/ --root
    python tools/upgrade_config.py projects/foo/configs/runtime.yaml  # dry run
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

VALID_BITS = ("fp32", "fp16", "int8")


def upgrade_tree(tree: Dict[str, Any]) -> Dict[str, Any]:
    """Fold the old sections into their current homes, in place.

    Returns the same mapping so callers can chain; ``tree`` is modified.
    """
    train = tree.get("train")
    if isinstance(train, dict):
        shared = train.pop("shared", None)
        if isinstance(shared, dict):
            if isinstance(shared.get("runtime"), dict):
                train.setdefault("runtime", shared["runtime"])
            if isinstance(shared.get("training"), dict):
                train.setdefault("schedule", shared["training"])

        metrics = train.pop("metrics", None)
        if isinstance(metrics, dict):
            tree.setdefault("metrics", metrics)

        for model in (train.get("models") or {}).values():
            if isinstance(model, dict):
                model.pop("validation", None)

    export = tree.get("export")
    if isinstance(export, dict):
        if "bits" not in export:
            if export.pop("int8", False):
                export["bits"] = "int8"
            elif export.pop("half", False):
                export["bits"] = "fp16"
        export.pop("half", None)
        export.pop("int8", None)
        bits = export.get("bits")
        if bits is not None and bits not in VALID_BITS:
            raise ValueError(f"export.bits must be one of {VALID_BITS}, got {bits!r}")

    return tree


def find_runtime_files(root: Path) -> List[Path]:
    """Every ``configs/runtime.yaml`` under ``root`` (``root`` may be one file)."""
    if root.is_file():
        return [root]
    return sorted(root.glob("*/configs/runtime.yaml")) + sorted(root.glob("configs/runtime.yaml"))


def upgrade_file(path: Path, in_place: bool) -> bool:
    """Convert one file. Returns True when the tree actually changed."""
    original_text = path.read_text(encoding="utf-8")
    tree = yaml.safe_load(original_text) or {}
    if not isinstance(tree, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")

    before = yaml.safe_dump(tree, sort_keys=False)
    upgraded = upgrade_tree(tree)
    after = yaml.safe_dump(upgraded, sort_keys=False)
    if before == after:
        print(f"unchanged  {path}")
        return False

    if not in_place:
        print(f"would upgrade  {path}")
        print(after)
        return True

    backup = path.with_suffix(path.suffix + ".bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(after, encoding="utf-8")
    print(f"upgraded   {path}   (backup: {backup.name})")
    return True


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path,
                        help="A runtime.yaml, a project directory, or a directory of projects")
    parser.add_argument("--root", action="store_true",
                        help="Treat path as a directory of projects")
    parser.add_argument("--in-place", action="store_true",
                        help="Write the result back (a .bak is kept next to the original)")
    args = parser.parse_args(argv)

    target = args.path.expanduser()
    if not target.exists():
        parser.error(f"{target} does not exist")

    if args.root or target.is_dir():
        files = find_runtime_files(target)
    else:
        files = [target]

    if not files:
        print(f"no runtime.yaml found under {target}")
        return 1

    changed = 0
    for path in files:
        try:
            if upgrade_file(path, args.in_place):
                changed += 1
        except Exception as error:  # noqa: BLE001 - report and keep going
            print(f"failed     {path}: {error}", file=sys.stderr)

    print(f"\n{changed} of {len(files)} file(s) changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
