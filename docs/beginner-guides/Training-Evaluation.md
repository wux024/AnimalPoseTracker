# Training and evaluation

## Training Configure

The **Training Configure** tab renders parameter trees from the same schema (`animalposetracker/config/schema.py`) as the CLI and writes changes back to `configs/engine.yaml`.

Key fields:

- `epochs`: total training epochs.
- `batch_size`: global batch size across all selected devices (must be divisible by the number of GPUs).
- `image_size`: square input resolution (`640` default for `AnimalRTPose`; configured crop size for `AnimalViTPose`).
- `device`: `auto`, `cpu`, `0`, or `0,1` for multi-GPU DDP.
- `optimizer`: `auto` (for `AnimalRTPose`, `MuSGD` above 10,000 iterations and `AdamW` otherwise) or an explicit optimizer name.
- `pretrained`: when enabled, `animalposetracker` automatically downloads `AnimalRTPose` or `AnimalViTPose` pretrained checkpoints into `pretrained/` if missing.
- `model` and `data`: derived automatically from the project layout and displayed read-only.

Click **Save training Parameters** after editing values, then click **Start Training**.

![Training Configure tab](../assets/screenshots/training.png)

While training runs, the GUI polls `engine/train/training.jsonl` and updates the status bar. Outputs are saved under `engine/train/` (`weights/best.pt`, `weights/last.pt`, `training.jsonl`, `training.csv`, and `results.png`).

Early stopping ends training cleanly with exit code `0` once `early_stopping_patience` epochs pass without improvement on `best_metric`.

## Evaluate Model

Open **Evaluate Model**, select a checkpoint (typically `engine/train/weights/best.pt`), review evaluation settings, and click **Start Evaluation**.

Results are written to `engine/val/metrics.json` as aggregate scalar metrics:

- Default (`best_metric: YOLO/AP`): `YOLO/AP`, `YOLO/AP50`, `YOLO/AP75`, `YOLO/P`, `YOLO/R`.
- With `best_metric: COCO/AP`: `COCO/AP`, `COCO/AP50`, `COCO/AP75`, `COCO/AR`.
- Keypoint metrics: `PCK`, `AUC`, `EPE`, `RMSE`, and percentiles `EPE-p50` through `EPE-p99`.
- Dataset counts and timing: `images`, `instances`, `speed/preprocess_ms`, `speed/inference_ms`, `speed/postprocess_ms` (plus `speed/loss_ms` for `AnimalRTPose`).

![Evaluate Model configuration tab](../assets/screenshots/evaluate.png)

Note: `metrics.json` reports aggregate metrics across the split only (no per-keypoint breakdown). To inspect individual failure frames, run prediction on the validation split and review `engine/predict/images/`.
