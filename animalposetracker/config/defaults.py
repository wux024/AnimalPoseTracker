"""Default values: the read side of the defaults files.

Two files under ``cfg/defaults/``: ``engine.yaml`` (common, train, metrics,
export) and ``analysis.yaml`` (the analysis scopes). This module is the one access point --
callers ask it for a scope's default subtree instead of reading the YAML
themselves, so "where does the default come from" has a single answer.

The ``infer`` pipeline is deliberately absent: it reads no project files and
its defaults live in the neutral constants (``postprocessing/nms_params.py``
and friends), shared with this package rather than owned by it.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import yaml

from animalposetracker.cfg import ANALYSIS_CFG_PATH, ENGINE_CFG_PATH

__all__ = [
    "DEFAULTS_DIR",
    "MODEL_SEED_DEFAULTS",
    "runtime_defaults",
    "training_defaults",
    "default_subtree",
    "missing_field_defaults",
    "orphan_default_paths",
]

DEFAULTS_DIR = Path(ENGINE_CFG_PATH).parent

#: Recipes whose own training setup seeds differently. `create` writes the value into the one
#: `train.run.seed` key, so a project has a single seed to read and edit.
MODEL_SEED_DEFAULTS: Dict[str, int] = {"AnimalViTPose": 21}

from animalposetracker.config.schema import SCOPES


@lru_cache(maxsize=None)
def _read(path: Path) -> Mapping[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


#: Which default file carries a scope. The pair mirrors the project's own two files, so
#: "where does this default live" has the same answer as "which file do I edit".
#: ``common`` is the one scope the two files share: device belongs to the engine, the
#: analysis filter states belong to the analysis config.
_SCOPE_FILES: Dict[str, Tuple[Path, ...]] = {
    "common": (ENGINE_CFG_PATH, ANALYSIS_CFG_PATH),
    "train": (ENGINE_CFG_PATH,),
    "metrics": (ENGINE_CFG_PATH,),
    "export": (ENGINE_CFG_PATH,),
    **{scope: (ANALYSIS_CFG_PATH,) for scope in (
        "pose2d", "pose3d", "calibrate", "render", "filter_2d", "filter_3d",
        "angles", "pipeline",
    )},
}


def _default_section(scope: str) -> Dict[str, Any]:
    """The default subtree of one scope, merged across the files that carry it."""
    merged: Dict[str, Any] = {}
    for path in _SCOPE_FILES[scope]:
        merged.update(_tree(path).get(scope) or {})
    return merged

#: ``train`` nests its keys under the model profile and carries derived keys, so its
#: alignment is checked separately; every other scope is a flat section.
_CHECKED_SCOPES: Tuple[str, ...] = tuple(scope for scope in SCOPES if scope != "train")

_DEFAULT_TREES: Dict[Path, Dict[str, Any]] = {}


def _tree(path: Path) -> Dict[str, Any]:
    if path not in _DEFAULT_TREES:
        _DEFAULT_TREES[path] = _read(path)
    return _DEFAULT_TREES[path]


def runtime_defaults() -> Mapping[str, Any]:
    """Every scope's defaults, stitched into the tree callers expect."""
    merged: Dict[str, Any] = {}
    for scope in _CHECKED_SCOPES:
        merged[scope] = _default_section(scope)
    return merged


def training_defaults() -> Mapping[str, Any]:
    """The ``train`` section of the build defaults."""
    return dict(_tree(ENGINE_CFG_PATH).get("train") or {})


def _flatten_model_profile(section: Dict[str, Any], model_type: Any) -> Dict[str, Any]:
    """Lift the active model's profile out of ``models`` and into the section itself.

    The package file keeps one profile per model -- that is how two recipes ship in one
    document -- but a project has already chosen its model, so a second level would only
    invite edits in the wrong branch.
    """
    profiles = section.get("models") or {}
    if not isinstance(profiles, dict) or not profiles:
        return section
    name = str(model_type or "")
    if name not in profiles:
        name = next(iter(profiles))
    profile = profiles.get(name) or {}
    flattened = {key: value for key, value in section.items() if key != "models"}
    for key, block in profile.items():
        flattened.setdefault(key, block)
    return flattened


def default_subtree(scope: str, model_type: Any = None) -> Dict[str, Any]:
    """A deep copy of one scope's default subtree.

    ``train`` returns the whole training.yaml tree; the runtime scopes return
    their section of the bundled defaults (empty mapping when absent).
    """
    if scope not in SCOPES:
        raise ValueError(f"Unknown scope {scope!r}; expected one of {SCOPES}")
    section = _default_section(scope)
    if scope == "train":
        section = _flatten_model_profile(section, model_type)
    return deepcopy(section)


def _flatten(scope: str) -> List[Tuple[str, str, str]]:
    """The (scope, group, key) triples present in a runtime defaults section.

    A mapping value becomes a group (``tracking.enabled``); scalars (including
    null) become plain keys.
    """
    entries: List[Tuple[str, str, str]] = []
    for key, value in (runtime_defaults().get(scope) or {}).items():
        if isinstance(value, dict):
            for sub_key in value:
                entries.append((scope, str(key), str(sub_key)))
        else:
            entries.append((scope, "", str(key)))
    return entries


def missing_field_defaults() -> List[str]:
    """Registered common/predict/export fields that have no default value.

    Empty means the defaults file covers every runtime field in the schema.
    (The train scope's alignment is checked when training.yaml adopts the
    canonical spellings, in the package-cleanup wave.)
    """
    from animalposetracker.config.schema import fields

    present = set()
    for scope in _CHECKED_SCOPES:
        present.update(_flatten(scope))

    missing = []
    for field in fields():
        if field.scope in _CHECKED_SCOPES and (field.scope, field.group, field.key) not in present:
            missing.append(field.path)
    return missing


def orphan_default_paths() -> List[str]:
    """Paths in the runtime defaults file that no registered field owns."""
    from animalposetracker.config.schema import fields

    known = {(field.scope, field.group, field.key) for field in fields()}
    orphans = []
    for scope in _CHECKED_SCOPES:
        for entry in _flatten(scope):
            if entry not in known:
                orphans.append(".".join(part for part in entry if part))
    return orphans
