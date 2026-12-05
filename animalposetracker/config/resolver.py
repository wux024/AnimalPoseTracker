"""Three-layer configuration resolution: defaults < project < overrides.

The project's ``configs/engine.yaml`` and ``configs/analysis.yaml`` carry a section per scope
(``common`` / ``train`` / ``predict`` / ``export``). Resolution flattens each
layer to dotted paths (``export.opset``, ``train.models.training.batch_size``),
merges them in priority order and records where every final value came from.

Two deliberate choices, both from the refactor plan:

- **No legacy reads.** A project still carrying ``configs/other.yaml`` is
  refused with a message naming the new file, instead of being silently
  translated. (Author's decision, 2026-10-14: test-stage projects, no
  migration.)
- **Ownership discipline.** Keys in a project file that the registry does not
  know are refused outright, without guessing at older spellings
  name (``batch`` -> ``batch_size``). The train scope is exempt from the
  strict check for now: its section is a two-profile tree whose registered
  paths carry the active model's name, which the package-cleanup wave will
  pin down (see the refactor plan, wave W2).

``infer`` has no scope on purpose: it reads no project files.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import yaml

from animalposetracker.config.defaults import default_subtree
from animalposetracker.config.schema import SCOPES, field_for

__all__ = [
    "ConfigFormatError",
    "ResolvedValue",
    "ResolvedScopes",
    "project_dir_from",
    "read_project_yaml",
    "read_runtime_tree",
    "resolve_scopes",
]

ENGINE_CONFIG_RELATIVE = "configs/engine.yaml"
ANALYSIS_CONFIG_RELATIVE = "configs/analysis.yaml"
#: Which file owns a scope. The build side always exists; the analysis side only in a
#: project whose ``project.yaml`` sets ``analysis: true``.
SCOPE_FILES = {
    "common": ENGINE_CONFIG_RELATIVE,
    "train": ENGINE_CONFIG_RELATIVE,
    "metrics": ENGINE_CONFIG_RELATIVE,
    "export": ENGINE_CONFIG_RELATIVE,
    "pose2d": ANALYSIS_CONFIG_RELATIVE,
    "pipeline": ANALYSIS_CONFIG_RELATIVE,
    "pose3d": ANALYSIS_CONFIG_RELATIVE,
    "calibrate": ANALYSIS_CONFIG_RELATIVE,
    "render": ANALYSIS_CONFIG_RELATIVE,
    "filter_2d": ANALYSIS_CONFIG_RELATIVE,
    "filter_3d": ANALYSIS_CONFIG_RELATIVE,
    "angles": ANALYSIS_CONFIG_RELATIVE,
}


def file_for_scope(scope: str) -> str:
    """The configuration file a scope belongs in."""
    try:
        return SCOPE_FILES[scope]
    except KeyError:
        raise ValueError(
            f"Scope {scope!r} has no configuration file; expected one of "
            f"{', '.join(SCOPE_FILES)}"
        ) from None

#: Scopes whose project-file keys are checked against the registry one by one.
_STRICT_SCOPES: Tuple[str, ...] = (
    "common", "pose2d", "export", "pipeline",
    "pose3d", "calibrate", "render", "filter_2d", "filter_3d", "angles",
)


class ConfigFormatError(ValueError):
    """The project carries configuration this version cannot read."""


@dataclass(frozen=True)
class ResolvedValue:
    """One final value, where it came from, and the package default behind it."""

    value: Any
    source: str  # "default" | "project" | "cli"
    default: Any = None  # the value the package defaults would have supplied


@dataclass(frozen=True)
class ResolvedScopes:
    """The merged view over the requested scopes, keyed by dotted path."""

    values: Mapping[str, ResolvedValue]

    def value(self, path: str, default: Any = None) -> Any:
        entry = self.values.get(path)
        return entry.value if entry is not None else default

    def source(self, path: str) -> Optional[str]:
        entry = self.values.get(path)
        return entry.source if entry is not None else None

    def flat_for(self, scope: str) -> Dict[str, Any]:
        """The scope's plain values without the scope prefix or sources.

        This is what a flow builds its working ``values`` mapping from; the
        keys are the leaf names the flow's code already speaks.
        """
        prefix = f"{scope}."
        flat: Dict[str, Any] = {}
        for path, entry in self.values.items():
            if path.startswith(prefix):
                flat[path[len(prefix):]] = entry.value
        return flat

    def cli_overrides(self) -> Dict[str, Any]:
        """Only the values the command line re-decided (for the banner)."""
        return {
            path: entry.value
            for path, entry in self.values.items()
            if entry.source == "cli"
        }

    def nested_for(self, scope: str) -> Dict[str, Any]:
        """The scope's values rebuilt as a nested mapping.

        Consumers that read a mapping block whole (``predict.tracking``) get
        the same shape the config file carries, with the three layers already
        merged into every leaf.
        """
        prefix = f"{scope}."
        nested: Dict[str, Any] = {}
        for path, entry in self.values.items():
            if not path.startswith(prefix):
                continue
            parts = path[len(prefix):].split(".")
            node = nested
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = entry.value
        return nested

    def project_values(self) -> Dict[str, Any]:
        """Only the values the project file re-decided."""
        return {
            path: entry.value
            for path, entry in self.values.items()
            if entry.source == "project"
        }

    def changed_from_defaults(self) -> Dict[str, Any]:
        """Values a layer above the defaults actually re-decided.

        A project snapshot carries every registered key, so "source is
        project" alone says nothing; a value counts only when it differs from
        what the package defaults would have supplied.
        """
        return {
            path: entry.value
            for path, entry in self.values.items()
            if entry.source != "default" and entry.value != entry.default
        }


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

def project_dir_from(config_arg) -> Path:
    """Accept a project directory, its ``project.yaml``, or a file under ``configs/``."""
    path = Path(config_arg).expanduser().resolve()
    if path.is_dir():
        return path
    if path.name == "project.yaml":
        return path.parent
    if path.name in ("engine.yaml", "analysis.yaml") and path.parent.name == "configs":
        return path.parent.parent
    return path.parent  # a custom file name: the project is its directory's parent


def read_project_yaml(project_dir: Path, name: str, *, required: bool = True) -> Dict[str, Any]:
    """Read one YAML mapping from the project; empty when absent and optional."""
    path = Path(project_dir) / name
    if not path.is_file():
        if required:
            raise ConfigFormatError(f"Project file is missing: {path}")
        return {}
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    if not isinstance(value, dict):
        raise ConfigFormatError(f"Expected a YAML mapping in {path}")
    return value


def _read_tree_file(path: Path) -> Dict[str, Any]:
    """One configuration file as a scope -> subtree mapping, section names checked."""
    with path.open("r", encoding="utf-8") as stream:
        tree = yaml.safe_load(stream) or {}
    if not isinstance(tree, dict):
        raise ConfigFormatError(f"Expected a YAML mapping in {path}")

    unknown = [str(key) for key in tree if key not in SCOPES]
    if unknown:
        raise ConfigFormatError(
            f"{path} carries unknown sections {', '.join(sorted(unknown))}; "
            f"expected only {', '.join(SCOPES)}"
        )
    return tree


def config_files(project_dir: Path) -> Sequence[Path]:
    """The configuration files this project has, in merge order: build, then analysis."""
    project_dir = Path(project_dir)
    found = []
    for relative in (ENGINE_CONFIG_RELATIVE, ANALYSIS_CONFIG_RELATIVE):
        path = project_dir / relative
        if path.is_file():
            found.append(path)
    return tuple(found)


def read_runtime_tree(project_dir: Path) -> Dict[str, Any]:
    """Read the project's configuration: ``engine.yaml`` and, when it exists, ``analysis.yaml``.

    The two files are merged into the scope tree every caller already expects. A project
    without ``engine.yaml`` is not a project this version can read: there is no single-file
    fallback, because a project is either built by this version or rebuilt.
    """
    project_dir = Path(project_dir)
    build_path = project_dir / ENGINE_CONFIG_RELATIVE
    if not build_path.is_file():
        raise ConfigFormatError(
            f"Project is missing {build_path}; create it with `animalpose-cli create`"
        )

    tree: Dict[str, Any] = {}
    for path in config_files(project_dir):
        for scope, subtree in _read_tree_file(path).items():
            if scope in tree:
                # ``common`` is deliberately shared: the engine file keeps device, the
                # analysis file keeps the two filter states, and readers see one section.
                if scope == "common" and isinstance(tree[scope], dict) and isinstance(subtree, dict):
                    merged = dict(tree[scope])
                    merged.update(subtree)
                    tree[scope] = merged
                    continue
                raise ConfigFormatError(
                    f"{path} repeats the {scope!r} section, which another file already carries"
                )
            tree[scope] = subtree
    return tree


# ---------------------------------------------------------------------------
# flattening and validation
# ---------------------------------------------------------------------------

def _flatten(tree: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Flatten a nested mapping to dotted paths; scalars (incl. null) are leaves."""
    flat: Dict[str, Any] = {}
    for key, value in (tree or {}).items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{path}."))
        else:
            flat[path] = value
    return flat


def _check_project_keys(scope: str, subtree: Mapping[str, Any], source_name: str) -> None:
    """Refuse keys the registry does not own, and values that do not fit their type."""
    if scope not in _STRICT_SCOPES:
        return
    for path, value in _flatten(subtree).items():
        key = path.rsplit(".", 1)[-1]
        group = path.rsplit(".", 1)[0] if "." in path else ""
        field = field_for(key, scope, group)
        if field is None:
            raise ConfigFormatError(
                f"Unknown configuration key '{scope}.{path}' in {source_name}"
            )
        if not field.accepts(value):
            expected = " / ".join(
                getattr(item, "__name__", str(item)) for item in field.type
            )
            raise ConfigFormatError(
                f"'{scope}.{path}' in {source_name} expects {expected}, "
                f"got {type(value).__name__} ({value!r})"
            )


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------

def _default_behind(entry: Optional[ResolvedValue]) -> Any:
    """The package default an entry shadows (for change tracking)."""
    if entry is None:
        return None
    return entry.value if entry.source == "default" else entry.default


def resolve_scopes(
    project_dir,
    scopes: Sequence[str],
    overrides: Optional[Mapping[str, Any]] = None,
) -> ResolvedScopes:
    """Merge the three layers for the requested scopes.

    Args:
        project_dir: The project directory (or one of its ``configs/*.yaml`` files).
        scopes: Scope names to resolve, e.g. ``("common", "export")``.
        overrides: Explicit run-time values keyed by dotted path, highest
            priority (``{"export.opset": 18}``).
    """
    project_dir = Path(project_dir)
    for scope in scopes:
        if scope not in SCOPES:
            raise ValueError(f"Unknown scope {scope!r}; expected one of {SCOPES}")

    project_tree = read_runtime_tree(project_dir)
    model_type = None
    root = project_dir_from(project_dir)
    identity_path = Path(root) / "project.yaml"
    if identity_path.is_file():
        import yaml as _yaml

        model_type = (_yaml.safe_load(identity_path.read_text(encoding="utf-8")) or {}).get("model_type")
    source_name = str(project_dir / ENGINE_CONFIG_RELATIVE)

    merged: Dict[str, ResolvedValue] = {}
    for scope in scopes:
        defaults = default_subtree(scope, model_type)
        for path, value in _flatten(defaults).items():
            merged[f"{scope}.{path}"] = ResolvedValue(value, "default")

    for scope in scopes:
        subtree = project_tree.get(scope) or {}
        if not isinstance(subtree, dict):
            raise ConfigFormatError(f"Section '{scope}' in {source_name} must be a mapping")
        _check_project_keys(scope, subtree, source_name)
        for path, value in _flatten(subtree).items():
            key = f"{scope}.{path}"
            merged[key] = ResolvedValue(
                deepcopy(value),
                "project",
                default=_default_behind(merged.get(key)),
            )

    for path, value in (overrides or {}).items():
        scope = str(path).split(".", 1)[0]
        if scope not in SCOPES:
            raise ValueError(
                f"Override path {path!r} starts with unknown scope {scope!r}; "
                f"expected one of {SCOPES}"
            )
        if scope not in scopes:
            continue  # an override for a scope we were not asked to resolve
        _check_override_path(str(path))
        key = str(path)
        merged[key] = ResolvedValue(
            value,
            "cli",
            default=_default_behind(merged.get(key)),
        )

    return ResolvedScopes(values=merged)


def _check_override_path(path: str) -> None:
    """Overrides come from our own CLI code; a wrong path is a coding bug."""
    scope, _, rest = path.partition(".")
    key = rest.rsplit(".", 1)[-1]
    group = rest.rsplit(".", 1)[0] if "." in rest else ""
    if scope in _STRICT_SCOPES and field_for(key, scope, group) is None:
        raise ValueError(f"Override path {path!r} is not a registered configuration key")
