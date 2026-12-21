"""Project projectconfiguration responsibilities."""

from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Mapping
import os
import yaml

from animalposetracker.cfg import DATA_YAML_PATHS, MODEL_YAML_PATHS


class ProjectConfigurationMixin:
    def _validate_keypoints_params(
        self,
        keypoints: int,
        keypoint_names: Optional[List[str]],
        skeleton: Optional[List[List[int]]]
    ) -> None:
        """Validate keypoints-related parameters."""
        if keypoint_names is not None and len(keypoint_names) != keypoints:
            raise ValueError(
                f"keypoint_names length ({len(keypoint_names)}) must match keypoints ({keypoints})"
            )

        if skeleton is not None:
            for connection in skeleton:
                if any(idx >= keypoints for idx in connection):
                    raise ValueError(
                        f"Skeleton contains invalid keypoint index (max {keypoints-1})"
                    )

    def _init_config(self, default: Dict[str, Any]) -> Dict[str, Any]:
        return default.copy()

    def load_config_file(self) -> None:
        """Load the project: identity, dataset, model structure, and the build/analysis pair."""
        for config_type, name in (
            ("project", "project.yaml"),
            ("dataset", "configs/dataset.yaml"),
            ("model", "configs/model.yaml"),
        ):
            self._load_config_file(config_type, self._project_path / name)

        from animalposetracker.config.resolver import (
            ANALYSIS_CONFIG_RELATIVE,
            ENGINE_CONFIG_RELATIVE,
        )

        build_path = self._project_path / ENGINE_CONFIG_RELATIVE
        if not build_path.is_file():
            raise FileNotFoundError(f"Config file not found: {build_path}")
        self._load_config_file("runtime", build_path)

        analysis_path = self._project_path / ANALYSIS_CONFIG_RELATIVE
        if analysis_path.is_file():
            with open(analysis_path, "r", encoding="utf-8") as stream:
                extra = yaml.safe_load(stream) or {}
            self.runtime_config.update(extra)
        # Once the project exists the file is the truth: `analysis` decides whether the
        # project carries the analysis side at all, so a loaded project must not be masked
        # by the constructor's default.
        self.analysis = bool((self.project_config or {}).get("analysis", False))

    def create_from_public_dataset(self, dataname: str = 'AP10K') -> None:
        """Create a project using a public dataset configuration."""
        if dataname not in DATA_YAML_PATHS:
            raise ValueError(f"Invalid dataset name. Available: {list(DATA_YAML_PATHS.keys())}")

        # Recorded before the configs are written: this field is what keeps the 3D stage out
        # of a benchmark project later on, and the CLI's `create` records it the same way.
        self.analysis = False
        self.project_config["analysis"] = False
        self.project_config["public_dataset"] = dataname
        self._create_project_structure()
        self._load_config_from_file("dataset", DATA_YAML_PATHS[dataname])
        self._update_configs_from_dataset()
        self.load_config_file()

    def _update_configs_from_dataset(self) -> None:
        """Update configurations based on dataset settings.

        The dataset file is the shape's single source now: the project file
        keeps identity only, and the model file takes its output shape from
        the dataset here.
        """
        self.update_config("project", {"project_path": str(self._project_path)})
        self.update_config("dataset", {'path': str(self._project_path / "datasets")})
        self._sync_model_config_from_dataset()
        self.save_configs()

    def _sync_model_config_from_dataset(self) -> None:
        """Keep the model YAML's output shape aligned with the project dataset."""
        model_nc = (
            1 if self.project_config.get("model_type") == "AnimalViTPose"
            else len(self.dataset_config.get("names") or {}) or 1
        )
        self.model_config.update({
            'nc': model_nc,
            'kpt_shape': list(self.dataset_config['kpt_shape']),
        })
        if self.project_config.get("model_type") != "AnimalViTPose":
            return

        head_entries = self.model_config.get("head") or []
        if not head_entries or len(head_entries[-1]) < 4 or head_entries[-1][2] != "SimCCHead":
            raise ValueError("AnimalViTPose model configuration must end with a SimCCHead")
        head_args = head_entries[-1][3]
        if not isinstance(head_args, list) or not head_args:
            raise ValueError("AnimalViTPose SimCCHead configuration has no keypoint count")
        if head_args[0] != "num_keypoints":
            head_args[0] = int(self.dataset_config['kpt_shape'][0])

    def load_project_config(self, config_path: Union[str, Path]) -> None:
        """Load a project configuration from file."""
        self._load_config_from_file("project", config_path)
        self.local_path = Path(config_path).parent.parent
        self.load_config_file()
        self._update_configs_from_dataset()

    def _load_config_from_file(self, config_type: str, file_path: Union[str, Path]) -> None:
        """Load configuration from a YAML file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
                setattr(self, f"{config_type}_config", config)
        except (IOError, yaml.YAMLError) as e:
            raise RuntimeError(f"Failed to load {config_type} config: {e}")

    def _load_config_file(self, config_type: str, config_path: Path) -> None:
        """Helper to load a configuration file."""
        self._load_config_from_file(config_type, config_path)

    def save_configs(self, config_type: str = "all") -> None:
        """Save configurations to files."""
        configs_to_save = self.CONFIG_TYPES if config_type == "all" else {config_type}
        if config_type not in self.CONFIG_TYPES and config_type != "all":
            raise ValueError(f"Invalid config type. Must be one of {self.CONFIG_TYPES} or 'all'")

        for ct in configs_to_save:
            self._save_config(ct)

    def _save_config(self, config_type: str) -> None:
        """Save a single configuration to file."""
        if config_type == "runtime":
            self._save_runtime_config()
            return

        config = getattr(self, f"{config_type}_config")
        config_path = (
            self._project_path / f"{config_type}.yaml"
            if config_type == "project"
            else self._project_path / "configs" / f"{config_type}.yaml"
        )

        try:
            config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(
                    config,
                    f,
                    indent=2,
                    sort_keys=False,
                    default_flow_style=False
                )
        except IOError as e:
            raise RuntimeError(f"Failed to save {config_type} config: {e}")

    # Documents the GUI Manage Configure page can open as raw files. engine.yaml and
    # analysis.yaml are the two halves of the runtime configuration; cameras.yaml is the
    # calibration template. They are edited as documents, not as one config object.
    _DOCUMENT_FILES = {
        "project": "project.yaml",
        "dataset": "configs/dataset.yaml",
        "model": "configs/model.yaml",
        "engine": "configs/engine.yaml",
        "analysis": "configs/analysis.yaml",
        "cameras": "configs/cameras.yaml",
    }

    def config_document_path(self, config_type: str):
        """The YAML file a configuration type lives in."""
        relative = self._DOCUMENT_FILES.get(str(config_type).lower())
        if relative is None:
            raise ValueError(
                f"Unknown configuration type {config_type!r}; expected one of "
                f"{', '.join(sorted(self._DOCUMENT_FILES))}"
            )
        return self._project_path / relative

    def read_config_document(self, config_type: str) -> Dict[str, Any]:
        """Read one configuration file as a plain mapping, without touching the caches."""
        path = self.config_document_path(config_type)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as stream:
            document = yaml.safe_load(stream) or {}
        if not isinstance(document, dict):
            raise ValueError(f"{path} does not hold a YAML mapping")
        return document

    def write_config_document(self, config_type: str, document: Mapping[str, Any]) -> Path:
        """Write one configuration file and refresh the in-memory configuration."""
        path = self.config_document_path(config_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            yaml.safe_dump(dict(document), stream, indent=2, sort_keys=False,
                           default_flow_style=False)
        if str(config_type).lower() in ("engine", "analysis"):
            # The runtime tree is the merge of both files; reloading keeps the GUI and
            # the next command on the same view of it.
            self.load_config_file()
        return path

    def _save_runtime_config(self) -> None:
        """Write the two configuration files the scopes belong to.

        The model side always exists; the analysis side is written only when the project is
        an analysis project, so a model-only project never carries an empty one.
        """
        from animalposetracker.config.resolver import (
            ANALYSIS_CONFIG_RELATIVE,
            ENGINE_CONFIG_RELATIVE,
            SCOPE_FILES,
        )

        buckets = {ENGINE_CONFIG_RELATIVE: {}, ANALYSIS_CONFIG_RELATIVE: {}}
        analysis_common_keys = ("filtered_2d", "filtered_3d")
        for scope, subtree in (self.runtime_config or {}).items():
            if scope == "common" and isinstance(subtree, dict):
                # The two filter states belong to the analysis file, next to the stages
                # that read them; device stays where the engine side expects it.
                engine_part = {k: v for k, v in subtree.items() if k not in analysis_common_keys}
                analysis_part = {k: v for k, v in subtree.items() if k in analysis_common_keys}
                if engine_part:
                    buckets[ENGINE_CONFIG_RELATIVE]["common"] = engine_part
                if analysis_part:
                    buckets[ANALYSIS_CONFIG_RELATIVE]["common"] = analysis_part
                continue
            buckets[SCOPE_FILES.get(scope, ENGINE_CONFIG_RELATIVE)][scope] = subtree

        analysis_on = bool((self.project_config or {}).get("analysis", False))
        try:
            for relative, tree in buckets.items():
                if not tree:
                    continue
                if relative == ANALYSIS_CONFIG_RELATIVE and not analysis_on:
                    continue
                path = self._project_path / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    yaml.safe_dump(
                        tree,
                        f,
                        indent=2,
                        sort_keys=False,
                        default_flow_style=False
                    )
        except IOError as e:
            raise RuntimeError(f"Failed to save runtime config: {e}")

    def create_project_config(self) -> None:
        """Create and save the project configuration."""
        self._save_config("project")

    def create_dataset_config(self) -> None:
        """Create and save the dataset configuration."""
        self.dataset_config['path'] = str(self._project_path / "datasets")
        self._save_config("dataset")

    def create_model_config(self) -> None:
        """Create and save the model configuration."""
        model_type = self.project_config.get("model_type")
        if model_type not in MODEL_YAML_PATHS:
            raise ValueError(f"Invalid model type. Available: {list(MODEL_YAML_PATHS.keys())}")

        self._load_config_from_file("model", MODEL_YAML_PATHS[model_type])
        self._sync_model_config_from_dataset()
        self._save_config("model")

    def update_config(self, config_type: str, params: Dict[str, Any]) -> None:
        """Update configuration values."""
        if config_type not in self.CONFIG_TYPES:
            raise ValueError(f"Invalid config type. Must be one of {self.CONFIG_TYPES}")

        config = getattr(self, f"{config_type}_config")
        config.update({k: v for k, v in params.items() if k in config})

        if config_type == "project" and any(
            key in params for key in ("project_name", "worker", "model_type", "model_scale", "date")
        ):
            # Those five components build the directory name, so the path is recomputed here.
            self._project_path = self._generate_project_path()

    def create_runtime_config(self) -> None:
        """Create the runtime configuration from the package defaults.

        A snapshot, not a diff: the project file carries every registered
        default so it reads (and edits) without consulting the package, and a
        later package update never rewrites a project's behaviour silently.
        """
        from animalposetracker.config import default_subtree
        from animalposetracker.config.defaults import MODEL_SEED_DEFAULTS

        self.runtime_config = {
            "common": default_subtree("common"),
            # Already flattened onto the chosen model: the project never carries a `models` menu.
            "train": default_subtree("train", self.project_config.get("model_type")),
            "metrics": default_subtree("metrics"),
            "export": default_subtree("export"),
        }
        # The analysis scopes only exist in an analysis project; a model-only one must not
        # carry an analysis.yaml at all.
        wants_analysis = bool((self.project_config or {}).get("analysis", False)) or bool(
            getattr(self, "analysis", False)
        )
        if wants_analysis:
            for scope in ("pose2d", "pose3d", "calibrate", "render", "filter_2d", "filter_3d", "angles", "pipeline"):
                self.runtime_config[scope] = default_subtree(scope)
        # One seed key, filled with the recipe's own value: the ViTPose configs seed at 21,
        # and a project that wants another number edits the same line everyone else edits.
        recipe_seed = MODEL_SEED_DEFAULTS.get(str(self.project_config.get("model_type")))
        if recipe_seed is not None:
            self.runtime_config["train"]["run"]["seed"] = recipe_seed
        self._save_config("runtime")

    def set_runtime_value(self, dotted_path: str, value: Any) -> None:
        """Write one value into the runtime tree by dotted path."""
        parts = [part for part in str(dotted_path).split(".") if part]
        if len(parts) < 2 or parts[0] not in self.runtime_config:
            raise ValueError(f"Unknown runtime path: {dotted_path}")
        node = self.runtime_config
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def get_runtime_value(self, dotted_path: str, default: Any = None) -> Any:
        """Read one value from the runtime tree by dotted path."""
        node = self.runtime_config
        for part in str(dotted_path).split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def apply_runtime_overrides(self, values: Dict[str, Any]) -> None:
        """Place flat create-time values into the runtime tree.

        Command-line spellings are canonical now; each key lands in the
        section the trainer's flatten actually reads it from.
        """
        from animalposetracker.engine.training.profiles import train_key_targets

        model_type = self.project_config.get("model_type", "AnimalRTPose")
        targets = train_key_targets(model_type)
        for key, value in (values or {}).items():
            if key in ("device", "project", "name", "exist_ok"):
                self.set_runtime_value(f"common.{key}", value)
            elif key in ("pretrained", "pretrained_weights"):
                self.set_runtime_value(f"train.run.{key}", value)
            elif key in targets:
                self.set_runtime_value(targets[key], value)
