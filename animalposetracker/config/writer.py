"""The one write path for project configuration.

Everything that saves configuration -- the GUI forms, the CLI, future tools -- goes through
here, so the split files have exactly one author. A scope is written into the file that owns
it (``configs/engine.yaml`` for the model side, ``configs/analysis.yaml`` for the analysis
side) and the other sections of that file are left as they are.

What this writer deliberately does not do: migrate. A project that predates the split is
not repaired here -- it is rebuilt, because a half-split project has two authors and no
single source of truth.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from animalposetracker.config.resolver import ConfigFormatError, file_for_scope
from animalposetracker.config.schema import SCOPES

__all__ = ["write_scope", "persist_overrides"]


def _read_file(path: Path) -> dict:
    """One configuration file, or an empty tree when it does not exist yet."""
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        tree = yaml.safe_load(stream) or {}
    if not isinstance(tree, dict):
        raise ConfigFormatError(f"Expected a YAML mapping in {path}")
    return tree


def _write_file(path: Path, tree: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(
                dict(tree),
                stream,
                indent=2,
                sort_keys=False,
                default_flow_style=False,
                allow_unicode=True,
            )
    except OSError as error:
        raise ConfigFormatError(f"Failed to write {path}: {error}") from error
    return path


def _target_for(project_dir: Path, scope: str) -> Path:
    """The file a scope belongs in."""
    return project_dir / file_for_scope(scope)


def write_scope(project_dir, scope: str, subtree: Mapping[str, Any]) -> Path:
    """Write one scope's subtree into the file that owns it.

    Args:
        project_dir: The project directory.
        scope: One of the known scopes; other sections of that file stay as they are.
        subtree: The scope's full subtree (what gets written verbatim).

    Returns the path written.
    """
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope {scope!r}; expected one of {SCOPES}")
    if not isinstance(subtree, Mapping):
        raise ValueError("The scope subtree must be a mapping")

    project_dir = Path(project_dir)
    target = _target_for(project_dir, scope)
    tree = _read_file(target)
    tree[scope] = deepcopy(dict(subtree))
    return _write_file(target, tree)


def persist_overrides(
    project_dir,
    overrides: Mapping[str, Any],
    *,
    skip: Sequence[str] = (),
) -> Path | None:
    """Record dotted-path command-line overrides into the file each scope belongs to.

    Command-line values used to live for a single process. A run started with ``--imgsz 192``
    therefore forgot the size once it finished, and the later validation read the file's
    stale ``640`` -- predicting at the wrong scale. Writing the overrides back keeps the
    project's memory honest: whatever this run actually used is what the next run starts
    from.

    ``skip`` names dotted prefixes that describe the run rather than the project (output
    directory, run name, device). Those must not become permanent.

    Returns the last path written, or ``None`` when nothing changed.
    """
    if not overrides:
        return None

    project_dir = Path(project_dir)
    trees: dict = {}
    touched: list = []
    for dotted, value in overrides.items():
        dotted = str(dotted)
        if any(dotted == prefix or dotted.startswith(f"{prefix}.") for prefix in skip):
            continue
        parts = dotted.split(".")
        if len(parts) < 2:
            continue
        scope, rest = parts[0], parts[1:]
        if scope not in SCOPES:
            continue
        target = _target_for(project_dir, scope)
        tree = trees.get(target)
        if tree is None:
            tree = trees[target] = _read_file(target)
        node = tree.get(scope)
        if not isinstance(node, dict):
            node = {}
            tree[scope] = node
        for part in rest[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        if node.get(rest[-1]) != value:
            node[rest[-1]] = value
            if target not in touched:
                touched.append(target)

    if not touched:
        return None
    written = None
    for target in touched:
        written = _write_file(target, trees[target])
    return written
