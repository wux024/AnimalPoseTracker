# Utility scripts

`tools/` holds ten maintainer scripts that support dataset conversion, calibration import, legacy migration, evaluation, ReID export, and documentation assets rather than the main user workflow.

## What ships in `tools/`

| Script | Does |
|---|---|
| `anipose_toml_to_cameras.py` | converts an Anipose `calibration.toml` into `cameras.yaml` |
| `chimpact_tracking_eval.py` | scores ChimpACT tracking video by video (CLEAR-MOT MOTA/MOTP and IDF1) |
| `convert_coco_to_yolo_det.py` | converts a COCO keypoint dataset into a single-class YOLO detection dataset for top-down detectors |
| `convert_dlc_to_dataset.py` | converts a DeepLabCut project into AnimalPoseTracker's COCO pose dataset layout |
| `convert_legacy_checkpoint.py` | converts older checkpoint formats to the current `weights_only=True` format |
| `demo_clips.py` | renders stacked 2D/3D demonstration GIFs from source footage |
| `dlc_benchmark.py` | turns a JSON predictions file into a DeepLabCut benchmark submission payload |
| `migrate_legacy_configs.py` | splits a legacy `configs/runtime.yaml` into `configs/engine.yaml` and `configs/analysis.yaml` |
| `reid_export.py` | wraps torchvision/torch.hub backbones into `(N, D)` ONNX ReID encoders |
| `screenshots.py` | renders offscreen window screenshots into `docs/assets/screenshots/` |

## When to use them

- importing existing Anipose calibrations or DeepLabCut / COCO datasets;
- converting legacy checkpoints after a format change rather than retraining;
- regenerating demo clips or documentation screenshots when the UI changes;
- exporting ONNX ReID models or evaluating tracking / DeepLabCut benchmarks.

See [tools reference](tools.md) for the flags.
