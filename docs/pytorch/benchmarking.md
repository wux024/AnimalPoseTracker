# Benchmarking and evaluation

Accuracy and inference latency are separate measurements. This page documents evaluation metrics and comparability rules; hardware latency tables are in [Performance benchmarks](../benchmark.md).

## Accuracy metrics

`animalpose-cli val` evaluates a checkpoint on the configured validation split and writes `engine/val/metrics.json` containing `{weights, split, metrics}` with flat aggregate floats (no per-keypoint breakdown):

- **Default (`best_metric: YOLO/AP`)**: `YOLO/AP`, `YOLO/AP50`, `YOLO/AP75`, `YOLO/P`, `YOLO/R`.
- **With `best_metric: COCO/AP`**: `COCO/AP`, `COCO/AP50`, `COCO/AP75`, `COCO/AR`.
- **Keypoint localization**: `PCK`, `AUC`, `EPE`, `RMSE`, and error percentiles `EPE-p50`, `EPE-p75`, `EPE-p90`, `EPE-p95`, `EPE-p99`.
- **Counts and stage timings**: `images`, `instances`, `speed/preprocess_ms`, `speed/inference_ms`, `speed/postprocess_ms` (plus `speed/loss_ms` for `AnimalRTPose`).

## OKS sigmas and area mode

Object Keypoint Similarity (OKS) uses two settings that directly affect AP:

1. **`kpt_oks_sigmas` (in `configs/dataset.yaml`)**: per-keypoint scale tolerances. If omitted:
   - For `kpt_shape: [17, 3]`, the loader silently uses the 17 COCO person sigmas.
   - For any other keypoint count, it logs a warning and falls back to uniform `1 / K`.
2. **`metrics.oks_area_mode` (in `configs/engine.yaml`)**:
   - `bbox` (default): uses `0.53 * bbox_w * bbox_h` (matching the YOLO evaluation convention).
   - `annotation`: uses each instance's ground-truth `area` field (matching COCO evaluation).

Do not compare AP scores computed with different `oks_area_mode` values, splits, or `kpt_oks_sigmas`.

## Running a validation pass

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --output-dir engine/val-eval
```

For `AnimalViTPose`, flip test-time augmentation is off by default. Set `metrics.flip_tta: true` in `configs/engine.yaml` if you want flip TTA during validation, and record that setting alongside reported scores.

## Reference tables

Published accuracy and latency tables in the README summarize the AnimalRTPose (Wu et al., 2025) and AnimalViTPose (Wu et al., 2026) papers plus cross-platform runtime measurements on a 640 x 480 mouse video. Always cite hardware, runtime engine, precision, and input resolution when reporting latency.
