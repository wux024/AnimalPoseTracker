# Quickstart CLI

End-to-end single-stage `AnimalRTPose` walkthrough using the packaged `trimouse` descriptor (12 keypoints, 3 classes: `mus1`, `mus2`, `mus3`).

`trimouse` defines the keypoint layout and split folders only. Supply the images and YOLO/COCO labels via `--dataset-root` or copy them into `datasets/` before running `train`.

## Steps

### 1. Create the project

```bash
animalpose-cli create --dataset trimouse --workspace projects \
    --name quick --worker me --model AnimalRTPose --scale N --date demo
cd projects/quick-me-AnimalRTPose-N-demo
```

This creates `project.yaml`, `configs/{dataset,model,engine}.yaml`, and empty `datasets/` split folders.

### 2. Validate YAML files

```bash
animalpose-cli load .
```

`load` checks `project.yaml` and `configs/{dataset,model,engine}.yaml`, reporting paths, class count, `kpt_shape`, and non-default overrides. It does not scan image or label files.

### 3. Train

On CLI `train`, `AnimalRTPose` looks for a local checkpoint at `pretrained/animalrtpose-n.pt` (or an explicit `--pretrained <path>`). Pass `--no-pretrained` to train from scratch:

```bash
animalpose-cli train --config configs/engine.yaml \
    --epochs 50 --batch-size 8 --image-size 640 --device 0 --no-pretrained
```

Checkpoints are written to `engine/train/weights/{best,last}.pt`. Early stopping exits cleanly with code `0`.

### 4. Validate

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt
```

Results are saved to `engine/val/metrics.json`. Because `trimouse.yaml` does not define custom per-keypoint sigmas, `create` populates `configs/dataset.yaml` with uniform `1/12` `kpt_oks_sigmas` (edit them if you need custom tolerances).

### 5. Predict on the test split

```bash
animalpose-cli predict --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --split test --conf 0.25
```

Inspect `engine/predict/coco.json` and rendered images in `engine/predict/images/`.

### 6. Export to ONNX

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx --bits FP32 --opset 17
```

Outputs `engine/export/best.onnx` and `engine/export/best.onnx.json`.

Related: [Top-down AnimalViTPose](02_topdown_vitpose.md) and [Export format matrix](../extra/01_export_matrix.md).
