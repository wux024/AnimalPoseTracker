# Utility scripts

`tools/` contains 15 standalone helper scripts for dataset conversion, calibration import, legacy layout migration, evaluation, ReID export, result archiving, and documentation assets. They are not part of the installed `animalposetracker` package.

## Scripts in `tools/`

| Script | Purpose |
|---|---|
| `anipose_toml_to_cameras.py` | Converts an Anipose `calibration.toml` into `cameras.yaml` |
| `archive_results.py` | Builds a symlink index (`INDEX.md`) over historical experiment folders |
| `chimpact_tracking_eval.py` | Evaluates ChimpACT tracking (CLEAR-MOT MOTA/MOTP and IDF1) |
| `collect_deliverables.py` | Organizes rendered analysis videos by project, type, and filter state using symlinks |
| `convert_coco_to_yolo_det.py` | Converts a COCO keypoint dataset into a single-class YOLO detection dataset |
| `convert_dlc_to_dataset.py` | Converts a DeepLabCut project into AnimalPoseTracker's COCO pose layout |
| `convert_legacy_checkpoint.py` | Converts legacy serialized `.pt` checkpoints to `weights_only=True` format |
| `demo_clips.py` | Renders stacked 2D/3D demo GIFs from local source footage |
| `dlc_benchmark.py` | Converts `engine/predict/coco.json` (or legacy `predictions.json`) into a DeepLabCut benchmark submission JSON |
| `migrate_build_to_engine.py` | Renames legacy `build/` directories to `engine/` and removes empty `results/` folders |
| `migrate_legacy_configs.py` | Splits a legacy `configs/runtime.yaml` into `configs/engine.yaml` and `configs/analysis.yaml` |
| `migrate_results_layout.py` | Moves legacy `results/` folders into `build/` and `analysis/` |
| `reid_export.py` | Wraps `torchvision`/`torch.hub` backbones into `(N, D)` ONNX ReID encoders |
| `render_all_states.py` | Batch-renders all four `(filtered_2d, filtered_3d)` analysis states |
| `screenshots.py` | Renders offscreen workspace screenshots into `docs/assets/screenshots/` |

See [tools/ reference](tools.md) for usage examples and flags.
