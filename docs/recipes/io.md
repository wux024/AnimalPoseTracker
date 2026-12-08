# Inputs and outputs

## What each stage reads

- `create` — a dataset descriptor (registered name or YAML path) or inline `--keypoints`/`--classes` flags
- `load` — `project.yaml` and `configs/{dataset,model,engine}.yaml` (plus `configs/analysis.yaml` when present)
- `train` — `configs/engine.yaml`, `configs/dataset.yaml`, `configs/model.yaml`
- `val` — the same, plus `--weights <checkpoint.pt>`
- `predict` — `engine/train/weights/best.pt`, `configs/{dataset,model,engine}.yaml`, and `--source` or `--split`
- `export` — `--weights <checkpoint.pt>` and `configs/{dataset,model,engine}.yaml`
- `infer` — an exported artifact (plus its sidecar) and an optional `infer.yaml`
- `pose2d` — project videos under `sources/videos/`, a `.pt` checkpoint, and `configs/analysis.yaml` (plus `--detector-weights` for `AnimalViTPose`)
- `filter-2d` / `filter-3d` — raw 2D or 3D CSV tables and `configs/analysis.yaml`
- `calibrate` — ChArUco image folders or videos per `--view camera=path`
- `pose3d` — `analysis/pose2d/<state>/<clip>_<cam>.csv` per camera and `configs/cameras.yaml`
- `angles` / `render-2d` / `render-3d` / `render-combined` — 2D/3D CSV tables for the active `common.filtered_2d` / `common.filtered_3d` state in `configs/analysis.yaml`

## What each stage writes

- `engine/train/` — `weights/best.pt`, `weights/last.pt`, `training.jsonl`, `training.csv`, `results.png`
- `engine/val/` — `metrics.json`, `training.jsonl`
- `engine/predict/` — `coco.json`, `images/<stem>.jpg`
- `engine/export/` — `<stem>.<format>` + `<artifact>.json` (or `<stem>_<format>_model/metadata.json`)
- `engine/inference/` (`animalpose-inferencer` GUI) — `records.json` (JSONL), `output.avi` (`animalpose-cli infer` writes `--records` and `--output` to the paths you specify)
- `analysis/pose2d/` — `unfiltered/<clip>_<cam>.csv`, `filtered/<clip>_<cam>.csv`, and overlay videos under `videos/` (`pose2d --render-2d`) or `<state>/videos/` (`render-2d`)
- `analysis/pose3d/` — `2d-<state>/3d-<state>/<clip>.csv`, `<clip>-report.json`, `videos/<clip>.mp4`, `videos/<clip>-combined.mp4`, and `angles/2d-<state>/3d-<state>/<clip>.csv`

## Directory conventions

- splits are directories under `datasets/images/`
- labels mirror the split layout under `datasets/labels/`, or live under `datasets/annotations/`
- project commands stay inside the project directory unless an explicit `--output-dir`, `--output`, or `--plot` path points elsewhere
