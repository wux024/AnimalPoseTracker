# tools/ reference

Standalone scripts under `tools/` are run directly from a repository checkout and may rely on optional dependencies outside the core runtime.

## Dataset and calibration converters

### `anipose_toml_to_cameras.py`

Converts an Anipose `calibration.toml` (Rodrigues vectors and OpenCV `(k1, k2, p1, p2)` distortion) into AnimalPoseTracker's `cameras.yaml` (`3x3` rotation matrices and `brown` distortion):

```bash
python tools/anipose_toml_to_cameras.py \
    --toml calibration.toml --out configs/cameras.yaml \
    --image-size 1280x1024 --names camA,camB,camC --world-unit mm
```

### `convert_coco_to_yolo_det.py`

Converts a COCO keypoint dataset (`annotations/{train,val,test}.json`) into a single-class YOLO bounding-box detection dataset (`images/`, `labels/`, and `data.yaml`):

```bash
python tools/convert_coco_to_yolo_det.py \
    --dataset /path/to/coco_dataset --out /path/to/yolo_det --class-name hand
```

### `convert_dlc_to_dataset.py`

Converts a DeepLabCut project (`config.yaml` and `labeled-data/*/CollectedData_*.csv`) into AnimalPoseTracker's COCO pose dataset layout (`images/{train,val,test}/`, `annotations/{train,val,test}.json`, and `dataset.yaml`):

```bash
python tools/convert_dlc_to_dataset.py \
    --project /path/to/dlc_project --out /path/to/dataset \
    --class-name koi --split 8:1:1 --seed 0 --flip eye_l-eye_r
```

## Evaluation and ReID tools

### `chimpact_tracking_eval.py`

Computes CLEAR-MOT (`MOTA`/`MOTP`) and `IDF1` across ChimpACT clips. Runs tracking on every frame and scores annotated stride-10 frames using `bbox_id_ori`:

```bash
python tools/chimpact_tracking_eval.py \
    --weights engine/export/best.onnx \
    --config projects/<project>/configs/dataset.yaml \
    --labels /path/to/ChimpACT/labels \
    --videos /path/to/ChimpACT/videos_full \
    --tracker bytetrack --output engine/tracking_eval/bytetrack
```

Writes `tracking_metrics.json` and `tracking_summary.csv`. Supports `--iou` (default `0.5`), `--max-clips`, `--max-frames`, and `--self-check`. The protocol is `loose-all-clips` (all clips scored, including clips whose frames entered pose training).

### `dlc_benchmark.py`

Converts prediction outputs into a DeepLabCut multi-animal benchmark submission JSON (Lauer et al., *Nature Methods* 2022), keyed by image name:

```bash
python tools/dlc_benchmark.py \
    --predictions engine/predict/coco.json \
    --dataset-yaml configs/dataset.yaml \
    --output trimouse-predictions.json
```

Accepts current `coco.json` documents (including zero-detection images) and legacy `predictions.json` arrays. Use `--keep-basename` for flat image names and `--min-score` to filter low-confidence detections.

### `reid_export.py`

Wraps a `torchvision` or `torch.hub` backbone with input normalization and pooling into an ONNX ReID encoder accepting `(N, 3, H, W)` inputs in `[0, 1]` and returning `(N, D)` embeddings:

```bash
python tools/reid_export.py --backbone dinov2_vits14 --imgsz 224 --output dinov2.onnx
```

Supported `--backbone` values: `dinov2_vits14`, `dinov2_vitb14`, `resnet50`, `convnext_tiny`. Enable the exported encoder in `animalpose-cli infer` with `--tracker botsort` (or `deepocsort`) plus `--track-with-reid --track-model dinov2.onnx`.

## Documentation and demo media tools

### `demo_clips.py`

Renders stacked 2D/3D demo GIFs via `ffmpeg` from local footage specified via `DEMO_SOURCE` and `DEMO_OUTPUT` environment variables. Supports `--frames`, `--stride` (default `2`), and `--fps` (default `15`).

### `screenshots.py`

Renders desktop workspace screenshots offscreen into `docs/assets/screenshots/` using a temporary analysis project:

```bash
# Linux / macOS
QT_QPA_PLATFORM=offscreen python -m tools.screenshots
```

```powershell
# Windows (PowerShell)
$env:QT_QPA_PLATFORM = "offscreen"
$env:QT_QPA_FONTDIR = "C:/Windows/Fonts"
python -m tools.screenshots
```

## Migration and maintenance scripts

### `convert_legacy_checkpoint.py`

Re-serializes an older `.pt` checkpoint into a `weights_only=True`-compatible file without altering weights:

```bash
python tools/convert_legacy_checkpoint.py old.pt new.pt
```

### `migrate_legacy_configs.py`

Splits legacy projects containing a single `configs/runtime.yaml` into `configs/engine.yaml` and `configs/analysis.yaml` (backs up the original to `runtime.yaml.bak` unless `--no-backup` is passed):

```bash
python tools/migrate_legacy_configs.py --root /path/to/projects --dry-run
python tools/migrate_legacy_configs.py --root /path/to/projects
```

### `migrate_build_to_engine.py`

Renames legacy `build/` directories to `engine/` and removes empty `results/` directories.

### `migrate_results_layout.py`

Moves older `results/` outputs into the `build/` and `analysis/` layout (run before `migrate_build_to_engine.py` when upgrading pre-split projects).

### `render_all_states.py`

Batch-renders all four `(filtered_2d, filtered_3d)` analysis states for selected projects (configures Linux headless EGL environment variables for PyVista).

### `archive_results.py` and `collect_deliverables.py`

Create symlink trees indexing historical experiment outputs (`--root`, `--out`) or collecting rendered analysis videos grouped by project, view type, and filter state (`--out`, `--projects`).

## Adding a tool

Add maintainer utilities under `tools/` when they are not part of the installed package or depend on tools outside the runtime dependencies.
