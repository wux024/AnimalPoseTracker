# Inputs and outputs

## What each stage reads

- `create` — a dataset descriptor, or a registered name
- `train` — `configs/engine.yaml`, `dataset.yaml`, `model.yaml`
- `val` — the same, plus a checkpoint
- `predict` — a checkpoint, a split or `--source`
- `infer` — an exported artifact and `infer.yaml`
- `pose3d` — one `analysis/pose2d/unfiltered/hand_0_camA.csv` per camera and `cameras.yaml`

## What each stage writes

- `build/train/` — `weights/best.pt`, `last.pt`, `training.jsonl`, `results.png`
- `build/val/` — `metrics.json`
- `analysis/pose2d/` — `analysis/pose2d/unfiltered/hand_0_camA.csv`, renders
- `build/inference/` — `records.json`, `output.avi`
- `analysis/pose3d/` — `analysis/pose3d/2d-unfiltered/3d-unfiltered/hand_0.csv`, `report.json`, CSV, videos
- `build/export/` — `<model>.<format>` plus the `.json` sidecar

## Directory conventions

- splits are directories under `datasets/images/`
- labels mirror the split layout, or live in `annotations/`
- nothing writes outside the project directory except an explicit `--output-dir`
