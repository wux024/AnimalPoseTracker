# User guide

Complete walkthrough of AnimalPoseTracker from project creation to deployment, organized into six phases. Each phase lists the command, example usage, key options, and outputs.

```text
Phase 1: Create and configure a project
Phase 2: Extract frames and label data
Phase 3: Train and evaluate a model
Phase 4: Predict, analyze videos, and reconstruct 3D pose
Phase 5: Review errors and refine the model
Phase 6: Export and run live inference
```

The same workflows are available in the desktop GUIs (`animalposetracker`, `animalpose-annotator`, and `animalpose-inferencer`). See [Desktop applications](../gui/PROJECT_GUI.md) for the GUI guide.

## Phase 1: Create and configure a project

Create a project directory and its configuration files. One command sets up the layout and writes `configs/engine.yaml` from the selected model profile defaults.

```bash
animalpose-cli create --keypoints 21 --classes 1 --class-names hand \
    --workspace projects --name demo --worker me \
    --model AnimalRTPose --scale N --date demo
```

For multi-camera or video analysis, add `--analysis`:

```bash
animalpose-cli create --keypoints 21 --classes 1 --class-names hand \
    --workspace projects --name demo --worker me \
    --model AnimalRTPose --scale N --date demo --analysis
```

Or initialize a project from one of the 27 packaged benchmark descriptors (see [Pretrained weights and benchmarks](../ModelZoo.md)):

```bash
animalpose-cli create --dataset trimouse --workspace projects --name demo --worker me \
    --model AnimalRTPose --scale N --date demo
```

Pass `--model AnimalViTPose --scale S` (or `B`/`L`/`H`) to use the top-down family.

### Project setup options

- `--workspace DIR`: parent directory for the project folder (default `.`).
- `--name NAME`: project identifier used in the directory name `name-worker-model-scale-date`.
- `--worker NAME`: author label included in the directory name.
- `--model {AnimalRTPose,AnimalViTPose}`: model family stored in `project.yaml`.
- `--scale SCALE`: `N`/`S`/`M`/`L`/`X` for `AnimalRTPose`, or `S`/`B`/`L`/`H` for `AnimalViTPose`.
- `--date DATE`: date suffix (default: current timestamp).
- `--dataset NAME|YAML`: packaged descriptor name under `animalposetracker/cfg/datasets/` or path to a custom dataset YAML.
- `--keypoints N`, `--classes N`, `--class-names A B ...`, `--skeleton 0-1,1-2`: define a custom dataset inline. Neither flags nor forms specify left-right symmetry; edit `flip_idx` in `configs/dataset.yaml` manually to enable horizontal flip augmentation.
- `--dataset-root DIR`: link or point the project at an existing dataset folder.
- `--annotation-format {yolo,coco}`: annotation format (auto-detected if omitted).
- `--analysis`: create `configs/analysis.yaml`, `configs/cameras.yaml`, `sources/`, and `analysis/` (custom projects only; refused on packaged benchmark descriptors).
- `--pretrained [PATH]` / `--no-pretrained`: set initial `train.run.pretrained` / `pretrained_weights` without downloading during `create`.

### GUI project creation

Launch `animalposetracker` and choose **Create Analysis Project** (video and multi-camera workflows) or **Create Model-Only Project** (pre-split or benchmark datasets). **Tools → Enable pose analysis for this project** upgrades an existing custom model-only project to an analysis project.

### Project layout

```text
projects/demo-me-AnimalRTPose-N-demo/
├── project.yaml
├── configs/
│   ├── dataset.yaml
│   ├── model.yaml
│   ├── engine.yaml
│   ├── analysis.yaml    # analysis projects only
│   └── cameras.yaml     # analysis projects only
├── datasets/
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── annotations/
├── sources/             # analysis projects only
│   ├── extracted/
│   └── videos/
├── pretrained/
├── engine/
│   ├── train/
│   ├── val/
│   ├── predict/
│   └── export/
└── analysis/            # analysis projects only
    ├── pose2d/
    └── pose3d/
```

`create` initializes empty split directories under `datasets/`; it does not copy images into them.

### Configuration files

Settings are separated by scope:

- `project.yaml`: identity and flags (`project_name`, `worker`, `model_type`, `model_scale`, `date`, `sources`, `analysis`, `public_dataset` as a dataset name string or `null`).
- `configs/dataset.yaml`: classes (`names`), `kpt_shape`, `keypoint_names`, `skeleton`, `flip_idx`, `kpt_oks_sigmas`, `path`, and split paths.
- `configs/model.yaml`: architecture graph, scaling rules, and model-specific preprocessing constants.
- `configs/engine.yaml`: `common.device`, `train`, `metrics`, and `export`.
- `configs/analysis.yaml` (analysis projects): `common.filtered_2d`, `common.filtered_3d`, `pose2d`, `pose3d`, `calibrate`, `render`, `filter_2d`, `filter_3d`, `angles`, and `pipeline`.
- `configs/cameras.yaml` (analysis projects): camera intrinsics and extrinsics written by `calibrate`.

Precedence order is `CLI > project config YAML > package defaults`. Command-line overrides for persistent keys are written back into `configs/engine.yaml` or `configs/analysis.yaml`. Run-level options (`--project`, `--name`, `--no-overwrite`, `--device`) apply only to the current run and are never saved.

For the complete key reference generated from `animalposetracker/config/schema.py`, see [Configuration reference](../pytorch/pytorch_config.md).

## Phase 2: Extract frames and label data

### Organizing videos and images

For analysis projects, place raw videos under `sources/videos/` (for multi-camera setups, name files `<clip>_<camera>.mp4` so `pose3d` groups synchronized camera views automatically). For benchmark or pre-split datasets, point `path` in `configs/dataset.yaml` at your dataset directory or place images and annotations inside `datasets/`.

### Extracting frames

Automatic frame extraction runs in the **Extract and Label Frames** tab of `animalposetracker` (analysis projects):

1. Select one or more videos under `sources/videos/`.
2. Choose an extraction method (`auto`, `manual`, or `all`). In `auto` mode, pick a sampling algorithm (`adaptive_kmeans`, `hierarchical`, `dbscan`, `kmeans`, or `uniform`).
3. Click **Start Extract** to save frames into `sources/extracted/`.

There is no CLI `extract` subcommand.

### Labeling

Open the annotator:

```bash
animalpose-annotator
```

Load `configs/dataset.yaml` and the extracted image directory, draw a bounding box per instance, place keypoints, and define skeleton links with **BuildSkeleton** / **Edit Skeleton**. Export annotations as YOLO-Pose TXT or COCO JSON from the **Export** menu, or build train/val/test splits in `datasets/` via **Start Create Datasets** in `animalposetracker`.

Use the visibility dropdown carefully:

- **Invisible** (`v=0`): absent or out-of-frame landmark; automatically recorded as `[0, 0, 0]` and skipped during evaluation.
- **Occluded** (`v=1`): landmark present but hidden; requires estimated coordinates and is scored during evaluation.
- **Visible** (`v=2`): clearly visible landmark.

### Checking project configuration and datasets

Validate the project YAML files from the terminal:

```bash
animalpose-cli load projects/demo-me-AnimalRTPose-N-demo
```

`load` checks `project.yaml` and `configs/{dataset,model,engine}.yaml`, then prints the project path, model family/scale, config paths, class count, `kpt_shape`, and any values differing from package defaults. It does not inspect image or annotation files on disk.

To verify YOLO split files (`datasets/images/<split>/` vs `datasets/labels/<split>/`), click **Check Datasets** in the `animalposetracker` workspace.

## Phase 3: Train and evaluate a model

### Training

```bash
animalpose-cli train --config configs/engine.yaml \
    --epochs 100 --batch-size 8 --image-size 640 --device 0
```

Outputs are written under `engine/train/`:

| Path | Contents |
|---|---|
| `weights/best.pt` | Checkpoint with the highest `best_metric` score |
| `weights/last.pt` | Most recent checkpoint (for `--resume`) |
| `training.jsonl` | Structured event log (startup, optimizer, batches, validation, `epoch_end`, `finished`) |
| `training.csv` | Per-epoch summary metrics table |
| `results.png` | Training loss and validation metric curves |

Key training options:

- `--epochs N`: total training epochs.
- `--batch-size N|auto`: global batch size across selected GPUs (must be divisible by GPU count). Passing `auto` probes the largest power-of-two batch fitting 60% of CUDA memory (CUDA required).
- `--image-size N` / `--imgsz N`: square input size (`640` default for AnimalRTPose; fixed `256` or configured model size for AnimalViTPose).
- `--device SPEC`: `auto`, `cpu`, `0`, or `0,1` for multi-GPU DDP (never saved to YAML).
- `--optimizer NAME`: `auto` or an explicit optimizer. For AnimalRTPose, `auto` chooses `MuSGD` when total iterations exceed 10,000 and `AdamW` (with adjusted learning rate) otherwise. AnimalViTPose defaults to `AdamW`.
- `--pretrained [PATH]` / `--no-pretrained`: on CLI `train`, AnimalViTPose automatically downloads its MAE backbone weights; AnimalRTPose expects `<project>/pretrained/animalrtpose-<scale>.pt` locally unless you pass an explicit path or `--no-pretrained` (GUI / `project.train()` downloads AnimalRTPose weights automatically).
- `--freeze N`: freeze the first `N` graph layers (use `5` to `10` for AnimalRTPose, or `1` for AnimalViTPose which has 2 graph layers).
- `--amp [true|false|fp16|bf16|fp32]`: mixed precision with automatic startup probe when set to `true`.
- `--resume PATH`: resume training from a checkpoint such as `engine/train/weights/last.pt`.
- `--patience N`: early stopping patience (stopping early is a normal completion with exit code 0).
- `--profile`: enable timing profiling (`train_profile/epoch_ms` in `training.jsonl`).
- `--project DIR`, `--name NAME`, `--no-overwrite`: control output directory placement for the current run without modifying `configs/engine.yaml`.

### Evaluation

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt
```

Validation runs on the configured split (default `val`) and writes `engine/val/metrics.json` containing `{weights, split, metrics}` with aggregate scalar metrics:

- Default (`metrics` / `best_metric: YOLO/AP`): `YOLO/AP`, `YOLO/AP50`, `YOLO/AP75`, `YOLO/P`, `YOLO/R`.
- When `train.schedule.best_metric: COCO/AP`: `COCO/AP`, `COCO/AP50`, `COCO/AP75`, `COCO/AR`.
- Keypoint metrics: `PCK`, `AUC`, `EPE`, `RMSE`, `EPE-p50`, `EPE-p75`, `EPE-p90`, `EPE-p95`, `EPE-p99`.
- Runtime and loss scalars: `images`, `instances`, `speed/preprocess_ms`, `speed/inference_ms`, `speed/postprocess_ms` (plus `speed/loss_ms` for AnimalRTPose).

For AnimalViTPose, flip test-time augmentation is off by default so reported scores match single-pass SimCC decoding. Enable it for validation by setting `metrics.flip_tta: true` in `configs/engine.yaml` (along with `metrics.oks_nms_threshold` and `metrics.keypoint_score_threshold`).

To keep a previous validation folder, pass `--no-overwrite` or `--output-dir <dir>`.

## Phase 4: Predict, analyze videos, and reconstruct 3D pose

Keep dataset/image prediction separate from project video analysis:

- `predict`: runs a `.pt` checkpoint on loose images or a dataset split, writing `engine/predict/coco.json` and rendered images under `engine/predict/images/`.
- `pose2d`: runs a `.pt` checkpoint on every video under `sources/videos/` (analysis projects), writing `analysis/pose2d/unfiltered/<clip>_<cam>.csv`.

### Image and split prediction

```bash
animalpose-cli predict --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --split test --conf 0.25
```

For AnimalViTPose, `--split` reads instance boxes from COCO JSON split annotations.

### Video prediction (`pose2d`)

For AnimalRTPose:

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt --conf 0.25 --video-batch 8
```

For AnimalViTPose, supply a YOLO detector (requires the `ultralytics` package installed separately, and a detector checkpoint placed at your chosen path such as `engine/detector/yolo26n.pt`):

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt \
    --detector-weights engine/detector/yolo26n.pt --detector-conf 0.25
```

Pass `--render-2d` to also draw overlay videos into `analysis/pose2d/videos/` using the active drawing switches (`--show-boxes`, `--show-labels`, `--show-conf`, `--show-keypoints`, `--show-skeletons`, `--line-width`, `--point-radius`, and their `--no-*` counterparts).

### Temporal filtering

Smooth 2D or 3D keypoint CSV tables without re-running the network:

```bash
animalpose-cli filter-2d --config configs/analysis.yaml --method savgol --window 5 --polyorder 2
animalpose-cli filter-3d --config configs/analysis.yaml --method savgol --window 5 --polyorder 2
```

`filter-2d` reads `analysis/pose2d/unfiltered/` and writes `analysis/pose2d/filtered/`. `filter-3d` reads `analysis/pose3d/2d-<state>/3d-unfiltered/` and writes `analysis/pose3d/2d-<state>/3d-filtered/`.

### Multi-camera calibration and 3D reconstruction

1. Calibrate the rig from ChArUco image folders or videos:

```bash
animalpose-cli calibrate \
    --view camA=frames/camA --view camB=frames/camB --view camC=frames/camC \
    --board-squares 10x7 --square-size 22 --marker-size 16.5 \
    --output configs/cameras.yaml --report calibration_report.csv
```

2. Triangulate synchronized 2D tables:

```bash
animalpose-cli pose3d --config configs/analysis.yaml --association epipolar --check-sync
```

3. Compute joint angles (requires `angles.joints` configured in `configs/analysis.yaml`):

```bash
animalpose-cli angles --config configs/analysis.yaml
```

4. Render 2D, 3D, and combined inspection videos (standalone `render-2d` writes to `analysis/pose2d/<state>/videos/`):

```bash
animalpose-cli render-2d --config configs/analysis.yaml
animalpose-cli render-3d --config configs/analysis.yaml --clips hand_0 --plot analysis/pose3d/trajectory.png
animalpose-cli render-combined --config configs/analysis.yaml
```

When passing `--plot` to `render-3d` on a multi-clip project, specify `--clips <clip>` so consecutive clips do not overwrite the same PNG.

To run the full offline chain in sequence:

```bash
animalpose-cli pipeline --config configs/analysis.yaml
animalpose-cli pipeline --config configs/analysis.yaml --no-vis
```

See [Multi-camera 3D](../Overviewof3D.md) and [Multi-camera tracking](multi-camera-tracking.md) for calibration checks, association modes, and provenance paths.

## Phase 5: Review errors and refine the model

1. **Inspect aggregate metrics**: review `engine/val/metrics.json` (`AP`, `PCK`, `EPE`, and percentiles `EPE-p50` through `EPE-p99`). A large gap between `EPE-p50` and `EPE-p99` indicates occasional localization jumps or swaps rather than uniform error.
2. **Inspect visual predictions**: run `predict --split val` and examine rendered overlays in `engine/predict/images/` (or rendered videos from `render-2d` / `render-combined`) to spot occluded poses, crowded scenes, or labeling inconsistencies.
3. **Add and correct labels**: extract representative failure frames, fix boxes and keypoints in `animalpose-annotator`, and rebuild the split while keeping a fixed validation/test split for fair comparison.
4. **Fine-tune or retrain**: pass `--pretrained engine/train/weights/best.pt` together with `--output-dir engine/train_v2` (or `--no-overwrite`) so the previous run's `best.pt` and `results.png` are preserved, then compare `metrics.json` across runs.

## Phase 6: Export and run live inference

### Export

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt \
    --format onnx --bits FP32 --dynamic --opset 17
```

Outputs are written to `engine/export/` as `<stem>.<format>` with a sidecar `.json` (or `<stem>_<format>_model/metadata.json`). See [Deployment formats](../recipes/DeploymentFormats.md) for all 15 export targets, precision options (`FP32`, `FP16`, `INT8`), and calibration datasets.

### Live inference

`animalpose-cli infer` reads no project configuration. It requires only the exported artifact, its sidecar metadata, and an optional standalone YAML generated with `animalpose-cli infer --write-template infer.yaml`:

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source video.mp4 --tracker bytetrack --trail-length 30 \
    --output out.mp4 --records out.jsonl
```

For top-down SimCC exports, pass an ONNX detector with `--detector-weights` (see [Top-down AnimalViTPose quick guide](../quick-start/topdown_quick_guide.md) and [Live inference](../live/index.md)). At exit, `infer` prints per-stage timing averages (`preprocess`, `inference`, `postprocess`, and `detector` for two-stage runs) and writes the buffered JSONL records file.
