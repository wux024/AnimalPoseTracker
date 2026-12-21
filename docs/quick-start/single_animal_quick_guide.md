# Single-animal quick guide

Shortest path from a dataset or video folder to a trained single-stage (`AnimalRTPose`) model. All commands assume [installation](../installation.md) is complete. See the [User guide](../main-workflows/user-guide.md) for full details.

## Activate the environment

```bash
conda activate animalposetracker
animalpose-cli --version
```

## Path A: Benchmark or pre-split image dataset

Use this path when you already have split images and labels (YOLO-Pose TXT or COCO JSON). Packaged descriptors such as `trimouse` supply the keypoint schema and split names only; place the images and annotations in `datasets/` before training.

### 1. Create the project

```bash
animalpose-cli create --dataset trimouse --workspace projects --name demo --worker me \
    --model AnimalRTPose --scale N --date demo
cd projects/demo-me-AnimalRTPose-N-demo
```

The generated folder name follows `name-worker-model-scale-date`.

### 2. Review configuration

Adjust training parameters in `configs/engine.yaml` if needed:

```yaml
train:
  training:
    epochs: 100
    batch_size: 8
    image_size: 640
```

`configs/dataset.yaml` holds `names`, `kpt_shape`, `skeleton`, `flip_idx`, `kpt_oks_sigmas`, and split paths.

### 3. Validate YAML configuration

```bash
animalpose-cli load .
```

`load` validates `project.yaml` and `configs/{dataset,model,engine}.yaml` and prints project paths, class count, `kpt_shape`, and non-default settings. It does not inspect image or label files. For YOLO datasets, use **Check Datasets** in `animalposetracker` to verify image/label pairing.

### 4. Train

On CLI `train`, `AnimalRTPose` expects a local pretrained checkpoint at `pretrained/animalrtpose-n.pt` (or an explicit `--pretrained /path/to/weights.pt`). Pass `--no-pretrained` to train from scratch:

```bash
animalpose-cli train --config configs/engine.yaml \
    --epochs 100 --batch-size 8 --device 0 --no-pretrained
```

Progress is logged to `engine/train/training.jsonl`, and `engine/train/training.csv` plus `engine/train/results.png` are written when training finishes. Early stopping exits cleanly with code `0`.

### 5. Evaluate

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt
```

`engine/val/metrics.json` records aggregate metrics (`YOLO/AP`, `AP50`, `AP75`, `P`, `R` by default, or `COCO/AP`/`AR` when `best_metric: COCO/AP`, plus `PCK`, `AUC`, `EPE`, `RMSE`, and EPE percentiles `p50` to `p99`).

### 6. Predict on images or a split

```bash
animalpose-cli predict --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --split test --conf 0.25
```

Outputs are `engine/predict/coco.json` and rendered images under `engine/predict/images/`.

### 7. Export and run live inference (optional)

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx --opset 17
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source path/to/video.mp4 --output out.mp4 --records out.jsonl
```

## Path B: Custom video project (`--analysis`)

Public-benchmark projects (`--dataset trimouse`) have `analysis: false` and cannot run `pose2d`, `filter-2d`, or `render-2d`. For video analysis, create a custom project with `--analysis`:

```bash
animalpose-cli create --keypoints 12 --classes 1 --class-names mouse \
    --workspace projects --name video-demo --worker me \
    --model AnimalRTPose --scale N --date demo --analysis
cd projects/video-demo-me-AnimalRTPose-N-demo
```

1. **Extract frames**: place videos in `sources/videos/`, launch `animalposetracker`, and extract frames on the **Extract and Label Frames** tab (`auto` clustering/uniform, `manual`, or `all`) into `sources/extracted/`.
2. **Label and split**: run `animalpose-annotator` to draw boxes, keypoints, and skeleton links, then export labels or build `datasets/` splits via **Start Create Datasets**.
3. **Train and evaluate**: run Steps 4 and 5 from Path A.
4. **Predict 2D keypoints on project videos**:

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt --conf 0.25
```

Outputs are written to `analysis/pose2d/unfiltered/<video_stem>.csv`.

5. **Filter 2D tables**:

```bash
animalpose-cli filter-2d --config configs/analysis.yaml --method median --window 7
```

This writes `analysis/pose2d/filtered/<video_stem>.csv` while leaving the unfiltered table unchanged.

6. **Render overlay videos**:

```bash
# Directly after pose2d (writes to analysis/pose2d/videos/):
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt --render-2d \
    --show-skeletons --show-keypoints --line-width 3

# Or replay existing CSV tables (writes to analysis/pose2d/<state>/videos/):
animalpose-cli render-2d --config configs/analysis.yaml
```

For multi-camera calibration and 3D reconstruction, continue to [Multi-camera 3D](../Overviewof3D.md). For iterative refinement, see Phase 5 of the [User guide](../main-workflows/user-guide.md).
