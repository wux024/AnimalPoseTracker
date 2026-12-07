# Developer guide

How the repository is organized, where a change belongs, and how to check that it did not
break anything.

## Repository layout

| Path | Responsibility |
|---|---|
| `animalposetracker/cli.py` | the `animalpose-cli` entry point and 17-command dispatch |
| `animalposetracker/artifacts.py`, `console.py`, `sources.py` | artifact format/sidecar discovery, CLI summaries, and source path resolution |
| `animalposetracker/project/` | `create`, `load`, project layout/files, config persistence, weights, subprocess jobs, analysis gate |
| `animalposetracker/config/` | schema registry, defaults reader, 3-layer resolver, writer, generated config docs |
| `animalposetracker/cfg/` | package defaults (`defaults/{engine,analysis}.yaml`), model profiles (`models/`), 27 dataset descriptors (`datasets/`), `infer.example.yaml` |
| `animalposetracker/data/` | YOLO/COCO readers, augmentation, SimCC encoding, top-down crop datasets |
| `animalposetracker/engine/` | model side: `commands/` (`train`, `val`, `predict`, `export`), `nn/` (YAML graph spec, registry, builder, heads), `training/`, `evaluation/`, `export/`, `runner.py` |
| `animalposetracker/analysis/` | offline analysis side: `layout.py`, `scope_defaults.py`, `commands/` (`pose2d`, `pose3d`, `filter`, `render`, `pipeline`), `pose3d/` (calibration, bundle adjustment, sync, association, triangulation, angles, CSV tables) |
| `animalposetracker/inference/` | deployment runtime: `cli.py`, `session.py`, `inferencer.py`, `stream_inference.py`, `detector_adapter.py`, `reid.py`, `workflows.py`, `backends/` (6 engines), `tracking/` (6 trackers) |
| `animalposetracker/preprocessing/` | letterboxing and live/top-down preprocessing |
| `animalposetracker/postprocessing/` | output decoders, NMS, SimCC decoding, CSV table readers and temporal filters |
| `animalposetracker/rendering/` | frame annotation, 2D video replay (`video2d.py`), and PyVista 3D rendering (`space.py`) |
| `animalposetracker/gui/` | the three PySide6 desktop applications (`mainpage`, `annotatorpage`, `inferencerpage`) |
| `animalposetracker/utils/` | keyframe extraction, YOLO/COCO label converters, Qt video threads |

A change belongs in the package that owns the noun: a new tracker in `inference/tracking/`, a new export
format in `engine/export/`, a new metric in `engine/evaluation/`.

## Architecture

The data flow is one direction:

```text
config (schema + resolver)
      │
      ├── data ──► engine/training ──► checkpoint ──► engine/evaluation
      │                                     │
      └── engine/nn (YAML graph) ───────────┼──► engine/commands/predict ──► COCO JSON + drawings
                                            ├──► engine/export ──► inference/ (live + tracking)
                                            └──► analysis/commands/pose2d ──► CSV tables ──► filter / pose3d / angles / render
```

Two invariants keep it honest:

- **one table contract per side** — offline analysis exchanges CSV tables (`analysis/pose2d/<state>/<clip>_<cam>.csv`, `analysis/pose3d/2d-<state>/3d-<state>/<clip>.csv`) across `pose2d`, `filter-*`, `pose3d`, `angles`, and `render-*`, while live deployment (`infer` / `animalpose-inferencer`) writes JSON-lines records;
- **one decoder** — training, validation, prediction, and deployment share
  `postprocessing.output_decoders` / `simcc_decode`, so metrics describe what ships.

## Configuration registry

To add a key:

1. register it in `animalposetracker/config/schema.py` (name, scope, group, type, apply level,
   GUI visibility, one-line note, and the `views` it belongs to);
2. give it a default in `animalposetracker/cfg/defaults/engine.yaml` or `animalposetracker/cfg/defaults/analysis.yaml`;
3. run `python -m pytest tests/test_config_schema.py` — it checks the two stay aligned;
4. regenerate the reference:
   `python -m animalposetracker.config.docs --write docs/pytorch/pytorch_config.md`.

The GUI's parameter trees and the generated reference are both driven by that annotation, so a
registered key shows up everywhere and nowhere else.

## Models

`animalposetracker/engine/nn/spec.py` parses a YAML graph and infers shapes without importing torch; `animalposetracker/engine/nn/builder.py`
builds it. The split matters: `create` validates a model file on machines without PyTorch.

Adding a module means registering its name in `animalposetracker/engine/nn/registry.py` and using that name in a YAML
row. See [Model architectures](../pytorch/architectures.md) for the row grammar and the
positional-argument rules.

## Tests

The suite is organized by package; a change should come with the test file that covers it:

| Area | Test files |
|---|---|
| CLI, config, and naming | `test_cli.py`, `test_config_resolver.py`, `test_config_schema.py`, `test_naming.py`, `test_export_cli.py` |
| data and labels | `test_label_conversion.py`, `test_shape_collection.py`, `test_batch_probe.py` |
| models, training, and evaluation | `test_animalvitpose_training.py`, `test_nms_core.py`, `test_topdown_validator_metrics.py` |
| inference and tracking | `test_inference_session.py`, `test_inference_config.py`, `test_stream_inference.py`, `test_schema_resolution.py`, `test_detector_adapter.py`, `test_tracking.py`, `test_chimpact_tracking_eval.py` |
| filtering and rendering | `test_table_filter.py`, `test_rendering.py` |
| 3D | `test_pose3d_accelerate.py`, `test_pose3d_associate.py`, `test_pose3d_bundle.py`, `test_pose3d_calibrate.py`, `test_pose3d_export.py`, `test_pose3d_gui_bridge.py`, `test_pose3d_protocol.py` |
| GUI and regressions | `test_gui.py`, `test_review_fixes.py` |

```bash
python -m pytest -q                      # the whole suite
python -m pytest tests/test_pose3d_protocol.py -q
```

## CI and docs build

`.github/workflows/docs.yml` builds this book on every push to `main` that touches the book
(`README.md`, `docs/**`, the build config) and deploys it; `workflow_dispatch` rebuilds without a
push. For a local build:

```bash
jupyter-book build .
```

The config sets `only_build_toc_files: true`, so a page that is not referenced from `_toc.yml`
is not built — and a `_toc.yml` entry pointing at a missing file fails the build. Add the page
first, then the TOC entry.

## Releasing

1. bump `__version__` in `animalposetracker/__init__.py`;
2. update `## Major Versions` and `# News` in the README;
3. tag the release (`vX.Y.Z`), and attach the checkpoint-free source tarball;
4. the docs workflow deploys the book on the next manual dispatch.

There is no changelog file: the README's version section and the git history are the record.
