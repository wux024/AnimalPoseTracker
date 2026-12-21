# Inputs and outputs

Summary of inputs read and artifacts written by each CLI stage.

## Stage inputs

| Command | Reads |
|---|---|
| `create` | Registered dataset name, custom YAML path, or inline `--keypoints`/`--classes` flags |
| `load` | `project.yaml`, `configs/{dataset,model,engine}.yaml` (plus `configs/analysis.yaml` when present) |
| `train` | `configs/engine.yaml`, `configs/dataset.yaml`, `configs/model.yaml` |
| `val` | Same as `train`, plus `--weights <checkpoint.pt>` |
| `predict` | `engine/train/weights/best.pt`, `configs/{dataset,model,engine}.yaml` (and `configs/analysis.yaml` if present), plus `--source` or `--split` |
| `export` | `--weights <checkpoint.pt>` and `configs/{dataset,model,engine}.yaml` |
| `infer` | Exported artifact (with sidecar metadata) and optional standalone `infer.yaml` |
| `pose2d` | Project videos in `sources/videos/`, `.pt` checkpoint, `configs/analysis.yaml` (plus `--detector-weights` for `AnimalViTPose`) |
| `filter-2d` / `filter-3d` | Unfiltered 2D or 3D CSV tables and `configs/analysis.yaml` |
| `calibrate` | ChArUco image folders or videos specified by `--view camera=path` |
| `pose3d` | `analysis/pose2d/<state>/<clip>_<cam>.csv` and `configs/cameras.yaml` |
| `angles` / `render-*` | CSV tables selected by `common.filtered_2d` and `common.filtered_3d` in `configs/analysis.yaml` |

## Stage outputs

| Stage | Output paths |
|---|---|
| `train` | `engine/train/weights/{best,last}.pt`, `training.jsonl`, `training.csv`, `results.png` |
| `val` | `engine/val/metrics.json`, `engine/val/training.jsonl` |
| `predict` | `engine/predict/coco.json`, `engine/predict/images/<stem>.jpg` |
| `export` | `engine/export/<stem>.<format>` + `<artifact>.json` (or `<stem>_<format>_model/metadata.json`; CoreML writes `<stem>.mlpackage.json` beside the bundle) |
| `infer` (GUI) | `engine/inference/records.json` (JSONL) and `engine/inference/output.avi` relative to the current working directory |
| `infer` (CLI) | Paths supplied via `--records` and `--output` |
| `pose2d` | `analysis/pose2d/unfiltered/<clip>_<cam>.csv` (and `analysis/pose2d/videos/<clip>_<cam>.mp4` with `--render-2d`) |
| `filter-2d` | `analysis/pose2d/filtered/<clip>_<cam>.csv` |
| `render-2d` | `analysis/pose2d/<state>/videos/<clip>_<cam>.mp4` |
| `pose3d` | `analysis/pose3d/2d-<state>/3d-unfiltered/<clip>.csv` and `<clip>-report.json` |
| `filter-3d` | `analysis/pose3d/2d-<state>/3d-filtered/<clip>.csv` |
| `render-3d` | `analysis/pose3d/2d-<state>/3d-<state>/videos/<clip>.mp4` |
| `render-combined` | `analysis/pose3d/2d-<state>/3d-<state>/videos/<clip>-combined.mp4` |
| `angles` | `analysis/pose3d/angles/2d-<state>/3d-<state>/<clip>.csv` |

## Directory conventions

- Dataset splits are under `datasets/images/` with YOLO labels under `datasets/labels/` or COCO JSONs under `datasets/annotations/`.
- Project commands write inside the project directory unless redirected with `--output-dir`, `--output`, `--project`, or `--plot`.
