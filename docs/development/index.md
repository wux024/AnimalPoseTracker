# Developer guide

Repository layout, architecture boundaries, test organization, and release procedure for AnimalPoseTracker.

## Repository layout

| Path | Responsibility |
|---|---|
| `animalposetracker/cli.py` | `animalpose-cli` entry point dispatching 17 commands |
| `animalposetracker/artifacts.py`, `console.py`, `sources.py` | Artifact format/sidecar discovery, console summaries, source path resolution |
| `animalposetracker/project/` | `create`, `load`, project layout, config persistence, weights, subprocess jobs, analysis gate |
| `animalposetracker/config/` | Schema registry, defaults reader, 3-layer resolver, writer, doc generator |
| `animalposetracker/cfg/` | Package defaults (`defaults/{engine,analysis}.yaml`), model profiles (`models/`), 27 dataset descriptors (`datasets/`), `infer.example.yaml` |
| `animalposetracker/data/` | YOLO/COCO readers, augmentations, SimCC encoding, top-down crop datasets |
| `animalposetracker/engine/` | Model side: `commands/` (`train`, `val`, `predict`, `export`), `nn/` (YAML spec, registry, builder, heads), `training/`, `evaluation/`, `export/`, `runner.py` |
| `animalposetracker/analysis/` | Offline analysis side: `layout.py`, `scope_defaults.py`, `commands/` (`pose2d`, `pose3d`, `filter`, `render`, `pipeline`), `pose3d/` (calibration, bundle adjustment, sync, association, triangulation, angles, CSV tables) |
| `animalposetracker/inference/` | Torch-free deployment runtime: `cli.py`, `session.py`, `inferencer.py`, `stream_inference.py`, `detector_adapter.py`, `reid.py`, `workflows.py`, `backends/` (6 engines), `tracking/` (6 trackers) |
| `animalposetracker/preprocessing/` | Letterboxing and live/top-down preprocessing |
| `animalposetracker/postprocessing/` | Output decoders, NMS, SimCC decoding, CSV table readers, temporal filters |
| `animalposetracker/rendering/` | Frame annotation, 2D video replay (`video2d.py`), PyVista 3D rendering (`space.py`) |
| `animalposetracker/gui/` | Three PySide6 desktop windows (`mainpage`, `annotatorpage`, `inferencerpage`) |
| `animalposetracker/utils/` | Keyframe extraction, YOLO/COCO label converters, Qt video threads |

Place changes in the matching package: trackers in `inference/tracking/`, export formats in `engine/export/`, metrics in `engine/evaluation/`.

## Architecture

```text
config (schema + resolver)
      │
      ├── data ──► engine/training ──► checkpoint ──► engine/evaluation
      │                                     │
      └── engine/nn (YAML graph) ───────────┼──► engine/commands/predict ──► COCO JSON + drawings
                                            ├──► engine/export ──► inference/ (live + tracking)
                                            └──► analysis/commands/pose2d ──► CSV tables ──► filter / pose3d / angles / render
```

Key boundaries:

- **Offline vs. live formats**: offline analysis exchanges CSV tables (`analysis/pose2d/<state>/<clip>_<cam>.csv`, `analysis/pose3d/2d-<state>/3d-<state>/<clip>.csv`); live inference (`infer` / `animalpose-inferencer`) writes JSON Lines records.
- **Zero-torch deployment**: `animalposetracker/inference/` must not import `torch` or `animalposetracker/engine/training/`.
- **Decoder parity**: `AnimalRTPose` validation and PyTorch prediction share `postprocessing.nms_core`; `AnimalViTPose` validation and PyTorch prediction share `postprocessing.simcc_decode.simcc_argmax`; torch-free deployment uses NumPy implementations in `postprocessing.output_decoders`.

## Configuration registry

To add or change a configuration key:

1. Register the field in `animalposetracker/config/schema.py` (name, scope, group, type, apply level, GUI visibility, note, and `views`).
2. Add its default in `animalposetracker/cfg/defaults/engine.yaml` or `animalposetracker/cfg/defaults/analysis.yaml`.
3. Verify schema/default alignment with `python -m pytest tests/test_config_schema.py`.
4. Regenerate the reference page:

```bash
python -m animalposetracker.config.docs --write docs/pytorch/pytorch_config.md
```

GUI parameter trees and the generated Markdown table both read directly from `schema.py`.

## Models

`animalposetracker/engine/nn/spec.py` parses a YAML graph and infers channel counts and spatial ratios without importing PyTorch. `animalposetracker/engine/nn/builder.py` instantiates the PyTorch graph and computes head strides. Validate a model YAML without PyTorch using:

```bash
python -m animalposetracker.engine.nn path/to/model.yaml -s n
```

Adding a custom layer module requires implementing/exporting its class under `animalposetracker/engine/nn/{conv,block,transformer,head}.py` and registering its rule in `animalposetracker/engine/nn/registry.py`. See [Model architectures](../pytorch/architectures.md).

## Tests

| Area | Test files |
|---|---|
| CLI, config, and naming | `test_cli.py`, `test_config_resolver.py`, `test_config_schema.py`, `test_naming.py`, `test_export_cli.py` |
| Data and labels | `test_label_conversion.py`, `test_shape_collection.py`, `test_batch_probe.py` |
| Models, training, and evaluation | `test_animalvitpose_training.py`, `test_nms_core.py`, `test_topdown_validator_metrics.py` |
| Inference and tracking | `test_inference_session.py`, `test_inference_config.py`, `test_stream_inference.py`, `test_schema_resolution.py`, `test_detector_adapter.py`, `test_tracking.py`, `test_chimpact_tracking_eval.py` |
| Filtering and rendering | `test_table_filter.py`, `test_rendering.py` |
| 3D | `test_pose3d_accelerate.py`, `test_pose3d_associate.py`, `test_pose3d_bundle.py`, `test_pose3d_calibrate.py`, `test_pose3d_export.py`, `test_pose3d_gui_bridge.py`, `test_pose3d_protocol.py` |
| GUI and regressions | `test_gui.py`, `test_review_fixes.py` |

```bash
python -m pytest -q
python -m pytest tests/test_pose3d_protocol.py -q
```

## Docs build and deployment

`.github/workflows/docs.yml` builds and deploys the Jupyter Book site automatically on pushes to `main` touching `README.md`, `CONTRIBUTING.md`, `docs/**`, `_config.yml`, `_toc.yml`, `requirements-docs.txt`, or the workflow file itself. It also supports manual runs via `workflow_dispatch`.

Local build:

```bash
pip install -r requirements-docs.txt
jupyter-book build .
```

`_config.yml` enables `only_build_toc_files: true`, so every page must be added to `_toc.yml`, and missing targets fail the build.

## Releasing

1. Bump `__version__` in `animalposetracker/__init__.py` and the sidebar footer string in `docs/assets/custom.css`.
2. Update `### Major versions` and `## News` in `README.md`.
3. Tag the release (`vX.Y.Z`) and attach the source archive.
4. Pushing the updated `README.md` to `main` triggers automatic documentation deployment (or dispatch `.github/workflows/docs.yml` manually).

Release notes are maintained in `README.md` and git history (there is no separate `CHANGELOG.md`).
