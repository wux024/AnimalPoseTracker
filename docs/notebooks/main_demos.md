# Main demos

Four CLI walkthroughs illustrating the core workflows on packaged benchmark descriptors.

| Guide | Covers |
|---|---|
| [Quickstart CLI](main_demos/01_quickstart_cli.md) | `create`, `train`, `val`, `predict`, and `export` with `AnimalRTPose` |
| [Top-down AnimalViTPose](main_demos/02_topdown_vitpose.md) | Bounding-box cropping, `SimCCHead`, `metrics.flip_tta`, and detector pairing |
| [Public benchmark](main_demos/03_public_benchmark.md) | Reproducible evaluation on `ap10k` and comparison conditions |
| [Tracking and filtering](main_demos/04_tracking_and_filtering.md) | Six online trackers, JSONL record format, and offline CSV smoothing |

## Before you start

- Activate the environment and verify `animalpose-cli --version`.
- Install `.[training]` (plus `.[export]` and `.[onnx-cpu]`/`[onnx-gpu]` for export and inference).
- Packaged descriptors under `animalposetracker/cfg/datasets/` define schemas and split names only; download images separately and pass `--dataset-root` or place them inside `datasets/`.
