"""The resolver merges three layers and records where values came from.

Also pins the writer's round trip and the new-format context loader that
``export`` now uses -- the first flow migrated off the legacy other.yaml
path (refactor wave W1).
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from animalposetracker.config import (
    ConfigFormatError,
    persist_overrides,
    project_dir_from,
    resolve_scopes,
    write_scope,
)
from animalposetracker.project.model_context import load_project_runtime_context


PROJECT_YAML = {
    "project_name": "probe",
    "worker": "wux",
    "model_type": "AnimalRTPose",
    "model_scale": "N",
    "date": "20261014",
}

DATASET_YAML = {
    "names": {0: "probe"},
    "kpt_shape": [2, 3],
}

MODEL_YAML = {
    "nc": 1,
    "kpt_shape": [2, 3],
}


def _make_project(temporary: str, runtime: dict | None = None,
                  analysis: dict | None = None) -> Path:
    root = Path(temporary)
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "project.yaml").write_text(yaml.safe_dump(PROJECT_YAML), encoding="utf-8")
    (root / "configs" / "engine.yaml").write_text(yaml.safe_dump(runtime or {}), encoding="utf-8")
    if analysis is not None:
        (root / "configs" / "analysis.yaml").write_text(
            yaml.safe_dump(analysis), encoding="utf-8"
        )
    (root / "configs" / "dataset.yaml").write_text(yaml.safe_dump(DATASET_YAML), encoding="utf-8")
    (root / "configs" / "model.yaml").write_text(yaml.safe_dump(MODEL_YAML), encoding="utf-8")
    return root


class ResolverTests(unittest.TestCase):
    def test_defaults_fill_unspecified_keys(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary)
            resolved = resolve_scopes(root, ("common", "pose2d", "export"))

        self.assertEqual(resolved.value("export.opset"), 17)
        self.assertEqual(resolved.source("export.opset"), "default")
        self.assertEqual(resolved.value("pose2d.confidence"), 0.25)
        self.assertEqual(resolved.value("common.device"), "auto")
        self.assertIsNone(resolved.value("export.format"))

    def test_project_values_beat_defaults(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, {"export": {"format": "onnx", "opset": 16}})
            resolved = resolve_scopes(root, ("export",))

        self.assertEqual(resolved.value("export.format"), "onnx")
        self.assertEqual(resolved.source("export.format"), "project")
        self.assertEqual(resolved.value("export.opset"), 16)
        # Untouched keys still come from the defaults.
        self.assertEqual(resolved.value("export.workspace"), 4.0)

    def test_cli_overrides_beat_everything(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, {"export": {"opset": 16, "simplify": False}})
            resolved = resolve_scopes(root, ("export",), overrides={"export.opset": 14})

        self.assertEqual(resolved.value("export.opset"), 14)
        self.assertEqual(resolved.source("export.opset"), "cli")
        self.assertEqual(resolved.cli_overrides(), {"export.opset": 14})
        # Only the final provenance is recorded: the shadowed project value
        # does not appear, while untouched project keys still do.
        self.assertEqual(resolved.project_values(), {"export.simplify": False})

    def test_partial_project_section_merges_deeply(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(
                temporary,
                {"train": {"training": {"batch_size": 8}}},
            )
            resolved = resolve_scopes(root, ("train",))

        self.assertEqual(resolved.value("train.training.batch_size"), 8)
        # The sibling keys of the same mapping block keep their defaults.
        self.assertEqual(resolved.value("train.training.image_size"), 640)
        self.assertEqual(resolved.value("train.training.epochs"), 1000)

    def test_the_analysis_file_is_merged_into_the_same_tree(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(
                temporary,
                {"common": {"device": "cpu"}},
                analysis={"pose2d": {"confidence": 0.4}},
            )
            resolved = resolve_scopes(root, ("common", "pose2d"))

        self.assertEqual(resolved.value("common.device"), "cpu")
        self.assertEqual(resolved.value("pose2d.confidence"), 0.4)
        self.assertEqual(resolved.value("pose2d.iou"), 0.7)

    def test_a_scope_in_both_files_is_refused(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, {"pose2d": {"confidence": 0.4}},
                                 analysis={"pose2d": {"iou": 0.5}})
            with self.assertRaises(ConfigFormatError):
                resolve_scopes(root, ("pose2d",))

    def test_missing_build_file_is_refused(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary)
            (root / "configs" / "engine.yaml").unlink()
            with self.assertRaises(ConfigFormatError):
                resolve_scopes(root, ("export",))

    def test_unknown_key_is_refused_with_legacy_hint(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, {"pose2d": {"prediction_confidence": 0.4}})
            with self.assertRaises(ConfigFormatError) as raised:
                resolve_scopes(root, ("pose2d",))

        message = str(raised.exception)
        self.assertIn("prediction_confidence", message)
        self.assertIn("confidence", message)  # the hint names the canonical key

    def test_unknown_section_is_refused(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, {"infer": {"confidence": 0.3}})
            with self.assertRaises(ConfigFormatError):
                resolve_scopes(root, ("export",))

    def test_overrides_for_unresolved_scopes_are_skipped(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary)
            resolved = resolve_scopes(root, ("export",), overrides={"pose2d.iou": 0.5})

        self.assertIsNone(resolved.value("pose2d.iou"))

    def test_override_paths_are_checked(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary)
            with self.assertRaises(ValueError):
                resolve_scopes(root, ("export",), overrides={"exports.opset": 1})
            with self.assertRaises(ValueError):
                resolve_scopes(root, ("export",), overrides={"export.op_set": 1})

    def test_flat_for_strips_the_scope_prefix(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, {"export": {"format": "onnx"}})
            resolved = resolve_scopes(root, ("common", "export"))

        export_flat = resolved.flat_for("export")
        self.assertEqual(export_flat["format"], "onnx")
        self.assertEqual(export_flat["workspace"], 4.0)
        self.assertNotIn("device", export_flat)  # that one lives in common
        self.assertEqual(resolved.flat_for("common")["device"], "auto")

    def test_nested_for_rebuilds_mapping_blocks(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(
                temporary,
                {"train": {"training": {"batch_size": 8}}},
            )
            resolved = resolve_scopes(root, ("train",))

        tree = resolved.nested_for("train")
        self.assertEqual(tree["training"]["batch_size"], 8)
        self.assertEqual(tree["training"]["image_size"], 640)
        self.assertIsInstance(tree["training"], dict)
        self.assertIsInstance(tree["training"], dict)

    def test_registered_train_keys_point_at_real_defaults(self):
        # A key's group decides where a command-line override lands; if the
        # group disagrees with the defaults tree, the profile default silently
        # re-decides the value. Pin the alignment for every registered key.
        from animalposetracker.config.defaults import default_subtree
        from animalposetracker.engine.training.profiles import train_key_targets

        # Each project carries one model's flat profile; a key must exist in the model
        # that owns it, so both recipes are checked.
        trees = [default_subtree("train", model) for model in ("AnimalRTPose", "AnimalViTPose")]

        def exists(parts):
            for tree in trees:
                node = tree
                found = True
                for part in parts:
                    if not isinstance(node, dict) or part not in node:
                        found = False
                        break
                    node = node[part]
                if found:
                    return True
            return False

        missing = []
        for key, path in train_key_targets("AnimalRTPose").items():
            if key in ("model", "data"):
                continue  # derived from the project structure, never stored
            parts = path.split(".")[1:]
            if not exists(parts):
                missing.append(path)
        self.assertEqual(missing, [])

    def test_changed_from_defaults_ignores_snapshot_values(self):
        # A project snapshot carries every registered key; only values that
        # actually differ from the package defaults count as changed.
        with TemporaryDirectory() as temporary:
            root = _make_project(
                temporary,
                {"export": {"format": "onnx", "opset": 17}},  # 17 is the default
            )
            resolved = resolve_scopes(root, ("export",))

        self.assertEqual(resolved.changed_from_defaults(), {"export.format": "onnx"})

    def test_project_training_values_win_over_the_model_defaults(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(
                temporary,
                {"train": {"training": {"epochs": 300}}},
            )
            resolved = resolve_scopes(root, ("train",))

        self.assertEqual(resolved.value("train.training.epochs"), 300)
        self.assertEqual(resolved.source("train.training.epochs"), "project")
        # A key the project never touched still comes from the model's flat profile.
        self.assertEqual(resolved.source("train.training.batch_size"), "default")

    def test_project_dir_accepts_directory_or_file(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary)
            self.assertEqual(project_dir_from(root), root.resolve())
            self.assertEqual(project_dir_from(root / "configs" / "engine.yaml"), root.resolve())


class WriterTests(unittest.TestCase):
    def test_roundtrip_updates_one_scope(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, {"export": {"format": "onnx"}, "pose2d": {"iou": 0.5}})
            write_scope(root, "export", {"format": "engine", "workspace": 8.0})

            resolved = resolve_scopes(root, ("pose2d", "export"))

        self.assertEqual(resolved.value("export.format"), "engine")
        self.assertEqual(resolved.value("export.workspace"), 8.0)
        self.assertEqual(resolved.value("export.opset"), 17)  # not written back: default applies
        self.assertEqual(resolved.value("pose2d.iou"), 0.5)  # the other section survived

    def test_the_writer_puts_each_scope_in_its_own_file(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, {"common": {"device": "cpu"}})
            write_scope(root, "export", {"format": "onnx"})
            write_scope(root, "pose2d", {"confidence": 0.4})

            build = yaml.safe_load((root / "configs" / "engine.yaml").read_text(encoding="utf-8"))
            analysis = yaml.safe_load(
                (root / "configs" / "analysis.yaml").read_text(encoding="utf-8")
            )

        self.assertEqual(build["export"]["format"], "onnx")
        self.assertEqual(build["common"]["device"], "cpu")
        self.assertEqual(analysis["pose2d"]["confidence"], 0.4)
        self.assertNotIn("pose2d", build)


class RuntimeContextTests(unittest.TestCase):
    def test_context_assembles_from_the_two_files(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, {"export": {"format": "onnx"}})
            config, context = load_project_runtime_context(root)

        self.assertEqual(config.image_size, 640)  # AnimalRTPose profile default
        self.assertEqual(config.device, "auto")
        self.assertEqual(Path(config.model), root / "configs" / "model.yaml")
        self.assertEqual(Path(config.data), root / "configs" / "dataset.yaml")
        self.assertEqual(context["runtime"]["format"], "onnx")
        self.assertEqual(context["runtime"]["device"], "auto")
        self.assertEqual(context["resolved"].source("export.format"), "project")

    def test_context_follows_the_active_model_profile(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary)
            (root / "project.yaml").write_text(
                yaml.safe_dump({**PROJECT_YAML, "model_type": "AnimalViTPose"}),
                encoding="utf-8",
            )
            config, _context = load_project_runtime_context(root)

        self.assertEqual(config.image_size, 256)  # the ViTPose profile's size

    def test_missing_model_file_is_reported(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary)
            (root / "configs" / "model.yaml").unlink()
            with self.assertRaises(FileNotFoundError):
                load_project_runtime_context(root)


if __name__ == "__main__":
    unittest.main()


class PersistOverridesTests(unittest.TestCase):
    """Command-line values must survive the process that introduced them."""

    def test_records_dotted_path_and_keeps_siblings(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary, runtime={"train": {"epochs": 10}})
            persist_overrides(root, {"train.training.image_size": 192})
            tree = yaml.safe_load((root / "configs" / "engine.yaml").read_text(encoding="utf-8"))

        self.assertEqual(tree["train"]["training"]["image_size"], 192)
        self.assertEqual(tree["train"]["epochs"], 10)

    def test_skips_run_scoped_keys(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary)
            result = persist_overrides(
                root, {"common.project": "results/x"}, skip=("common.project",)
            )
            tree = yaml.safe_load((root / "configs" / "engine.yaml").read_text(encoding="utf-8")) or {}

        self.assertIsNone(result)
        self.assertNotIn("project", tree.get("common", {}))

    def test_second_write_of_the_same_value_is_a_no_op(self):
        with TemporaryDirectory() as temporary:
            root = _make_project(temporary)
            persist_overrides(root, {"export.opset": 17})
            again = persist_overrides(root, {"export.opset": 17})

        self.assertIsNone(again)
