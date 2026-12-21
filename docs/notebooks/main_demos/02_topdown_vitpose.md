# Top-down AnimalViTPose

Run the two-stage top-down family (`AnimalViTPose`) using bounding-box crops and a SimCC head.

Unlike `AnimalRTPose`, which processes full frames in one pass, `AnimalViTPose` crops each instance from its bounding box before running a Vision Transformer (`ViT`) and decoding 1D coordinate distributions (`SimCCHead`).

## Steps

### 1. Create the project

```bash
animalpose-cli create --dataset trimouse --workspace projects \
    --name vit --worker me --model AnimalViTPose --scale S --date demo
cd projects/vit-me-AnimalViTPose-S-demo
```

Available scales are `S` (Small), `B` (Base), `L` (Large), and `H` (Huge). Place the Tri-Mouse images and COCO annotations inside `datasets/` before training.

### 2. Review top-down settings

| Parameter | Default | File |
|---|---|---|
| `preprocessing.bbox_padding` | `1.25` | `configs/model.yaml` |
| `simcc.split_ratio` | `2.0` | `configs/model.yaml` |
| `train.training.image_size` | `256` | `configs/engine.yaml` |
| `train.training.optimizer` | `AdamW` | `configs/engine.yaml` |

Note that `train.py` reads the SimCC split ratio from the `SimCCHead` constructor entry in `configs/model.yaml` (synced with `simcc.split_ratio` by default).

### 3. Train

```bash
animalpose-cli train --config configs/engine.yaml --epochs 50 --batch-size 16 --device 0
```

`AnimalViTPose` downloads its MAE ViT backbone weights automatically when `train.run.pretrained: true` and no local weights path is specified. Images without bounding boxes are skipped during training.

### 4. Validate and flip TTA

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt
```

Flip test-time augmentation is disabled by default so validation matches single-pass SimCC decoding. To enable it during validation, set `metrics.flip_tta: true` in `configs/engine.yaml`.

### 5. Predict on a split

```bash
animalpose-cli predict --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --split test
```

`predict --split` reads instance bounding boxes from COCO JSON split annotations. For unannotated videos (`pose2d`) or live streams (`infer`), supply a detector explicitly with `--detector-weights`.

### 6. Export and run live inference

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx --bits FP32 --opset 17

animalpose-cli infer --poser-weights engine/export/best.onnx \
    --detector-weights yolo26n.onnx --source path/to/video.mp4 \
    --detector-box-format xyxy --detector-coord-mode pixels \
    --detector-preprocess-mode letterbox
```

See [Top-down quick guide](../../quick-start/topdown_quick_guide.md) and [Live stream inference](../extra/02_live_stream.md) for RT-DETR and YOLO detector settings.
