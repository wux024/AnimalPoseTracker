# Public benchmark

Train and evaluate on a packaged public dataset descriptor (`ap10k`) with reproducible evaluation settings.

Three settings determine whether reported AP values are comparable across runs:

- **Dataset split**: official train/val/test partitions.
- **OKS sigmas (`kpt_oks_sigmas`)**: per-keypoint tolerance constants.
- **Evaluator and metric key**: `YOLO/AP` (`oks_area_mode: bbox`, default) vs. `COCO/AP` (`oks_area_mode: annotation`).

Changing any of the three alters the reported score even for the exact same weights.

## Steps

### 1. Create the project

`animalposetracker/cfg/datasets/` contains 27 registered descriptors (`ap10k`, `animalpose`, `apt36k`, `horse10`, `trimouse`, and others). Each file includes the dataset source URL, keypoint layout, skeleton, and license note where explicit. `create` does not download images.

```bash
animalpose-cli create --dataset ap10k --workspace projects \
    --name ap10k --worker me --model AnimalRTPose --scale S --date bench
cd projects/ap10k-me-AnimalRTPose-S-bench
```

Point `path:` in `configs/dataset.yaml` at your local copy of AP10K (or copy the split directories into `datasets/`).

### 2. Verify `kpt_oks_sigmas`

`ap10k.yaml` includes official per-keypoint `kpt_oks_sigmas`, which `create` copies into `configs/dataset.yaml`. For custom 17-keypoint (`[17, 3]`) datasets where `kpt_oks_sigmas` is omitted, the loader silently falls back to COCO person sigmas; other keypoint counts log a warning and use uniform `1/K`.

### 3. Train

Use `640` for `AnimalRTPose` or `256` for `AnimalViTPose`:

```bash
animalpose-cli train --config configs/engine.yaml \
    --epochs 300 --batch-size 16 --image-size 640 --device 0 --no-pretrained
```

(Or place `pretrained/animalrtpose-s.pt` locally and omit `--no-pretrained`.)

### 4. Evaluate into a dedicated output folder

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --output-dir engine/val-bench
```

`engine/val-bench/metrics.json` records aggregate scalar metrics:

- Default (`best_metric: YOLO/AP`): `YOLO/AP`, `YOLO/AP50`, `YOLO/AP75`, `YOLO/P`, `YOLO/R`.
- With `best_metric: COCO/AP`: `COCO/AP`, `COCO/AP50`, `COCO/AP75`, `COCO/AR`.
- Keypoint errors: `PCK`, `AUC`, `EPE`, `RMSE`, and percentiles `EPE-p50` to `EPE-p99`.

No per-keypoint AP breakdown is written to `metrics.json`.

### 5. Compare with published tables

Compare runs only when input resolution, split, `kpt_oks_sigmas`, and `oks_area_mode` match. Treat the AnimalPose and AP10K numbers in the README as published reference values from the original papers.

See [Benchmarking and evaluation](../../pytorch/benchmarking.md) and [Pretrained weights and benchmarks](../../ModelZoo.md) for metric definitions and dataset descriptors.
