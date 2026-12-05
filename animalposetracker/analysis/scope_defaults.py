"""Read a stage's defaults from ``configs/analysis.yaml`` while a parser is being built.

Each analysis command parses its arguments before it knows which project it is working on, so
the config value cannot be the parser's default through the usual route. This helper scans
argv for ``--config`` first, resolves the one key, and hands the value back as that default --
which keeps the flag and the file in one place instead of duplicating the number in the parser.
"""

from __future__ import annotations

import sys
from typing import Any

__all__ = ["scope_value", "analysis_state"]


def analysis_state(argv=None) -> tuple:
    """``(filtered_2d, filtered_3d)``: the two states every analysis stage reads.

    They live in ``common`` so one pair of switches decides, once, which table each
    stage consumes and writes; a stage never scans the other combinations.
    """
    try:
        from animalposetracker.config import resolve_scopes
        from animalposetracker.config.resolver import project_dir_from

        resolved = resolve_scopes(project_dir_from(_config_arg(argv)), ("common",))
        common = resolved.nested_for("common")
    except Exception:
        return False, False
    return bool(common.get("filtered_2d", False)), bool(common.get("filtered_3d", False))


def _config_arg(argv) -> str:
    raw = list(argv) if argv is not None else sys.argv[1:]
    for index, item in enumerate(raw):
        if item == "--config" and index + 1 < len(raw):
            return raw[index + 1]
        if item.startswith("--config="):
            return item.split("=", 1)[1]
    return "project.yaml"


def scope_value(argv, scope: str, key: str, fallback: Any) -> Any:
    """The project's value for ``scope.key``, or ``fallback`` when it cannot be read."""
    try:
        from animalposetracker.config import resolve_scopes
        from animalposetracker.config.resolver import project_dir_from

        resolved = resolve_scopes(project_dir_from(_config_arg(argv)), (scope,))
        value = resolved.value(f"{scope}.{key}")
        return fallback if value is None else value
    except Exception:
        return fallback
