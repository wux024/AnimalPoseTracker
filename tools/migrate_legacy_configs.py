"""Split a legacy ``configs/runtime.yaml`` into the two files this version reads.

Projects created before the engine/analysis split carry one ``runtime.yaml``. This
rewrites each one as ``configs/engine.yaml`` (common / train / metrics / export) plus
``configs/analysis.yaml`` (the analysis scopes), keeping every value it recognises and
printing the ones it does not, so they can be checked by hand.

    python tools/migrate_legacy_configs.py --root /root/wux024/projects --dry-run
    python tools/migrate_legacy_configs.py --root /root/wux024/projects

The old file is left in place as ``runtime.yaml.bak`` (numbered if that name is taken).
Running the script twice does nothing the second time: a project that already has
``engine.yaml`` is reported as migrated and skipped.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


# Old layouts kept some values under a group that no longer exists. These are read first,
# then dropped: the value has already been carried to its new home by the mapping below.
_LEGACY_KEYS: Dict[str, Tuple[str, ...]] = {
    "common": ("project", "name", "exist_ok", "selected_weights"),
    "pose2d": ("tracking", "pose_filter"),
}

# A model-side project has no analysis file; this script only rewrites ones that have it.
_ANALYSIS_SCOPES = (
    "pose2d", "pose3d", "calibrate", "render", "filter_2d", "filter_3d",
    "angles", "pipeline",
)


def _load(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _registered(scope: str) -> Tuple[set, Dict[str, set]]:
    """The keys a scope may carry: plain keys and grouped ones, from the live registry."""
    from animalposetracker.config.schema import fields

    plain = set()
    grouped: Dict[str, set] = {}
    for field in fields(scope=scope):
        if field.group:
            grouped.setdefault(field.group, set()).add(field.key)
        else:
            plain.add(field.key)
    return plain, grouped


def _keep_registered(scope: str, section: Dict[str, Any], dropped: List[str]) -> Dict[str, Any]:
    """``section`` with only registered keys kept; everything else is reported."""
    plain, grouped = _registered(scope)
    kept: Dict[str, Any] = {}
    for key, value in (section or {}).items():
        if isinstance(value, dict) and key in grouped:
            kept[key] = {sub: sub_value for sub, sub_value in value.items()
                         if sub in grouped[key]}
            dropped.extend(f"{scope}.{key}.{sub}" for sub in value if sub not in grouped[key])
        elif key in plain:
            kept[key] = value
        else:
            dropped.append(f"{scope}.{key}")
    return kept


def _flatten_train(train: Dict[str, Any], model_type: str | None) -> Dict[str, Any]:
    """``train`` as this version stores it: one flat profile, no ``models`` menu."""
    body = dict(train or {})
    # The oldest layout called the run block `runtime`; the current name is `run`.
    runtime = body.pop("runtime", None)
    if isinstance(runtime, dict):
        body.setdefault("run", {})
        for key, value in runtime.items():
            body["run"].setdefault(key, value)
    profiles = body.pop("models", None)
    if isinstance(profiles, dict) and profiles:
        name = str(model_type or "")
        profile = profiles.get(name)
        if not isinstance(profile, dict):
            profile = next((item for item in profiles.values() if isinstance(item, dict)), {})
        for key, value in profile.items():
            body.setdefault(key, value)
    return body


def _fill(scope: str, section: Dict[str, Any], model_type: str | None = None) -> Dict[str, Any]:
    """Defaults first, then whatever the old file carried on top of them."""
    from animalposetracker.config.defaults import default_subtree

    merged = default_subtree(scope, model_type)
    for key, value in (section or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def _carry_precision(export: Dict[str, Any]) -> Dict[str, Any]:
    """Old exports chose precision with two booleans; this version stores one ``bits``."""
    body = dict(export)
    if "bits" in body:
        return body
    if body.pop("int8", False):
        body["bits"] = "int8"
    elif body.pop("half", False):
        body["bits"] = "fp16"
    else:
        body.pop("half", None)
    return body


def build_trees(project: Path, old: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """The engine and analysis trees the project becomes, plus the keys left behind."""
    from animalposetracker.config.defaults import default_subtree

    model_type = _load(project / "project.yaml").get("model_type")
    dropped: List[str] = []

    old_common = dict(old.get("common") or {})
    old_pipeline = dict(old.get("pipeline") or {})
    old_pose3d = dict(old.get("pose3d") or {})
    for key in _LEGACY_KEYS["common"]:
        if key in old_common:
            dropped.append(f"common.{key}")
            del old_common[key]
    # The two states used to live in the pipeline switch and the pose3d flag; carry the
    # value forward so a project that filtered keeps filtering.
    filtered_2d = bool(old_pipeline.get("filter_2d", old_pose3d.get("filtered", False)))
    filtered_3d = bool(old_pipeline.get("filter_3d", False))

    engine = {
        "common": _keep_registered("common", old_common, dropped),
        # ``train`` is copied as-is: the registry does not audit that scope key by key,
        # and the per-scale layer decay table is read from the profile, not from a field.
        "train": _flatten_train(old.get("train") or {}, model_type),
        "metrics": _keep_registered("metrics", old.get("metrics") or default_subtree("metrics"), dropped),
        "export": _keep_registered("export", _carry_precision(old.get("export") or default_subtree("export")), dropped),
    }
    engine["common"] = _fill("common", engine["common"])
    engine["common"].pop("filtered_2d", None)
    engine["common"].pop("filtered_3d", None)
    engine["train"] = _fill("train", engine["train"], model_type)
    for scope in ("metrics", "export"):
        engine[scope] = _fill(scope, engine[scope])

    analysis: Dict[str, Any] = {"common": {"filtered_2d": filtered_2d, "filtered_3d": filtered_3d}}
    pose2d_body = dict(old.get("pose2d") or {})
    for key in _LEGACY_KEYS["pose2d"]:
        if key in pose2d_body:
            dropped.append(f"pose2d.{key}")
            del pose2d_body[key]
    analysis["pose2d"] = _fill("pose2d", _keep_registered("pose2d", pose2d_body, dropped))
    for scope in ("pose3d", "calibrate", "render", "filter_2d", "filter_3d"):
        body = _keep_registered(scope, old.get(scope) or {}, dropped)
        analysis[scope] = _fill(scope, body)
    analysis["angles"] = _fill("angles", _keep_registered("angles", old.get("angles") or {}, dropped))
    analysis["pipeline"] = _fill(
        "pipeline", _keep_registered("pipeline", {"angles": old_pipeline.get("angles", True)}, dropped)
    )
    return engine, analysis, dropped


def migrate(project: Path, dry_run: bool, keep_backup: bool) -> str:
    configs = project / "configs"
    runtime_path = configs / "runtime.yaml"
    if not runtime_path.is_file():
        return "skip: no runtime.yaml"
    if (configs / "engine.yaml").is_file():
        return "skip: already migrated"

    old = _load(runtime_path)
    engine, analysis, dropped = build_trees(project, old)
    if dropped:
        print(f"  not carried over: {', '.join(sorted(set(dropped)))}")
    if dry_run:
        return f"would write engine.yaml ({len(engine)} scopes) + analysis.yaml ({len(analysis)} scopes)"

    if keep_backup:
        backup = configs / "runtime.yaml.bak"
        index = 2
        while backup.exists():
            backup = configs / f"runtime.yaml.bak{index}"
            index += 1
        shutil.copy2(runtime_path, backup)

    for name, tree in (("engine.yaml", engine), ("analysis.yaml", analysis)):
        (configs / name).write_text(
            yaml.safe_dump(tree, indent=2, sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )
    return "wrote engine.yaml + analysis.yaml"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="directory holding the project folders")
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    parser.add_argument("--no-backup", action="store_true", help="do not copy runtime.yaml")
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    projects = sorted(path for path in root.iterdir() if (path / "project.yaml").is_file())
    if not projects:
        print(f"no projects under {root}")
        return 0

    for project in projects:
        status = migrate(project, args.dry_run, not args.no_backup)
        print(f"{project.name}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
