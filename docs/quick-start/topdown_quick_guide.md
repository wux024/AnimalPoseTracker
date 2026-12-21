# Top-down AnimalViTPose quick guide

`AnimalViTPose` crops each detected instance from a bounding box before predicting keypoints with a Vision Transformer and SimCC head. This guide covers the differences from the single-stage workflow; shared steps are in the [User guide](../main-workflows/user-guide.md).

## Comparison with AnimalRTPose

| | AnimalRTPose | AnimalViTPose |
|---|---|---|
| Stages | One | Two (box, then crop) |
| External detector | None | Required for `pose2d` (videos) and `infer` (live streams) |
| Boxes during train / val / `predict --split` | Predicted internally | Read from split annotations (COCO JSON for `predict --split`) |
| Scales | `N` / `S` / `M` / `L` / `X` | `S` / `B` / `L` / `H` (Small / Base / Large / Huge) |
| Input | Full frame | Padded crop per instance |
| Primary strength | Real-time single-pass inference | High localization accuracy when boxes are reliable |

## Workflow

### 1. Create the project

```bash
animalpose-cli create --dataset trimouse --workspace projects --name vit --worker me \
    --model AnimalViTPose --scale B --date demo
cd projects/vit-me-AnimalViTPose-B-demo
```

The model family is fixed in `project.yaml`, and `configs/engine.yaml` is initialized from the `AnimalViTPose` profile in `animalposetracker/cfg/defaults/engine.yaml`. Place the dataset images and COCO annotations inside `datasets/` (or update `path` in `configs/dataset.yaml`) before training.

### 2. Inspect configuration and crop settings

```bash
animalpose-cli load .
```

`load` checks `project.yaml` and `configs/{dataset,model,engine}.yaml` and prints project paths, class count, and `kpt_shape`. Images without bounding boxes are skipped by the top-down dataset loader during training.

Key top-down parameters:

| Setting | Meaning | File |
|---|---|---|
| `preprocessing.bbox_padding` | Padding factor around each box before resizing (default `1.25`) | `configs/model.yaml` |
| `image_size` | Square crop size (`256` default) | `configs/engine.yaml` (`train.training`) |
| `simcc.split_ratio` | SimCC coordinate binning factor (default `2.0`) | `configs/model.yaml` |

### 3. Train

```bash
animalpose-cli train --config configs/engine.yaml --epochs 100 --batch-size 16 --device 0
```

`AnimalViTPose` defaults to `AdamW` and automatically downloads the MAE ViT backbone weights on first run (if `train.run.pretrained: true` and no local file is set).

### 4. Evaluate

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt
```

Flip test-time augmentation is off by default so reported metrics match single-pass SimCC decoding. Set `metrics.flip_tta: true` in `configs/engine.yaml` to enable flip TTA during validation.

### 5. Predict

For a COCO-annotated dataset split:

```bash
animalpose-cli predict --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --split test
```

`predict` reads boxes from the split's COCO annotations, runs the model on each crop, maps keypoints back to image coordinates, and writes `engine/predict/coco.json` plus rendered images in `engine/predict/images/`.

For project videos in an `--analysis` project, pass an Ultralytics YOLO detector checkpoint:

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt --detector-weights detector.pt
```

### 6. Compare with AnimalRTPose

Train both families on the same dataset descriptor and split, then compare `engine/val/metrics.json`. Both use the same split, OKS sigmas, and metric definitions. Note that `AnimalViTPose` receives ground-truth boxes during evaluation, whereas `AnimalRTPose` predicts its own boxes.

### 7. Export and run live inference

First export the pose checkpoint:

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx --dynamic --opset 17
```

The sidecar JSON records the `SimCCHead` contract (`pixel_mean`, `pixel_std`, `bbox_padding`, `simcc_split_ratio`).

Then run `infer` with an **ONNX** detector emitting `(1, N, 6)` NMS-free boxes (such as RT-DETR, YOLOv10, or YOLO26 exported with `nms=False`):

```bash
# RT-DETR style (default: cxcywh, normalized, stretch)
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --detector-weights rtdetr.onnx --source video.mp4

# YOLO NMS-free style (xyxy, pixels, letterbox)
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --detector-weights yolo26n.onnx --source video.mp4 \
    --detector-box-format xyxy --detector-coord-mode pixels \
    --detector-preprocess-mode letterbox
```

Omitting `--detector-weights` with a SimCC artifact fails at startup with an explicit error.
