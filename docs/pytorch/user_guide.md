# Training and evaluation guide

The PyTorch engine trains and evaluates both model families through one CLI command (`animalpose-cli train` / `animalpose-cli val`) and one Python API (`AnimalPoseTrackerProject.train()` / `.evaluate()`).

## Launching training

From the CLI:

```bash
animalpose-cli train --config configs/engine.yaml \
    --epochs 100 --batch-size 16 --image-size 640 --device 0
```

From Python (runs asynchronously in a subprocess; wait with `project.process.wait()`):

```python
from animalposetracker.project.api import AnimalPoseTrackerProject

project = AnimalPoseTrackerProject()
project.load_project_config("projects/demo-me-AnimalRTPose-N-demo/project.yaml")
project.train()
project.process.wait()
```

## Training behavior

### Optimizer and learning rate

- **AnimalRTPose** (`--optimizer auto`): selects `MuSGD` when total iterations exceed 10,000, and `AdamW` (with learning rate set to `round(0.002 * 5 / (4 + nc), 6)`) when total iterations are 10,000 or fewer. Explicit `--optimizer` values override this rule.
- **AnimalViTPose**: defaults to `AdamW` with layer-wise learning-rate decay (`layer_decay_rate_by_scale`: `small=0.8`, `base=0.75`, `large=0.8`, `huge=0.85`).
- `nominal_batch_size` (`64` default for AnimalRTPose) scales gradient accumulation steps and weight decay (not learning rate).

### EMA and mixed precision (AMP)

- **EMA**: enabled by default for `AnimalRTPose` (`ema: true`) and disabled by default for `AnimalViTPose` (`ema: false`). When enabled, validation evaluates `ema.model` only (raw and EMA weights are not both scored), and `best.pt` saves the checkpoint with the best validation score across epochs.
- **AMP**: `--amp true` probes `fp16`, `bf16`, and `fp32` using a synthetic forward pass at startup and picks the first precision producing finite outputs. If it falls back to `fp32`, batch size is adjusted and gradient accumulation increases accordingly.

### Pretrained weights and freezing

- **AnimalViTPose**: CLI `train` and GUI/`project.train()` automatically download the MAE ViT backbone weights on first use when `train.run.pretrained: true` and no explicit path is provided.
- **AnimalRTPose**: CLI `train` expects `<project>/pretrained/animalrtpose-<scale>.pt` locally (or an explicit `--pretrained <path>`, or `--no-pretrained` to train from scratch). GUI and `project.train()` automatically download missing checkpoints into `pretrained/`.
- `--freeze N`: freezes the first `N` graph layers (`5` to `10` for `AnimalRTPose`; `1` for `AnimalViTPose`, which has 2 graph layers).

### Resuming and early stopping

- `--resume engine/train/weights/last.pt` restores model weights, optimizer state, scheduler state, EMA, and RNG state to continue training.
- Early stopping monitors `train.schedule.best_metric` for `early_stopping_patience` epochs without improvement and exits cleanly with code `0`.

### Batch probing and multi-GPU DDP

- `--batch-size auto` (CUDA required) probes powers of two from `512` down to `8`, selecting the largest batch fitting within 60% of GPU memory (capped at dataset size).
- `--device 0,1` launches one DDP process per selected GPU via `torch.distributed`. `batch_size` is the **global** batch size and must be divisible by the number of GPUs.

## Outputs

Training writes to `engine/train/`:

| File | Contents |
|---|---|
| `weights/best.pt` | Checkpoint with the highest `best_metric` score |
| `weights/last.pt` | Checkpoint from the most recent epoch |
| `training.jsonl` | Structured event log (`started`, `optimizer`, `batch`, `validation`, `epoch_end`, `finished`; `train_profile/epoch_ms` is emitted only with `--profile`) |
| `training.csv` | Per-epoch summary table |
| `results.png` | Loss and validation metric curves |

Validation writes `engine/val/metrics.json` containing `{weights, split, metrics}` with flat aggregate floats (no per-keypoint breakdown):

- Default (`best_metric: YOLO/AP`): `YOLO/AP`, `YOLO/AP50`, `YOLO/AP75`, `YOLO/P`, `YOLO/R`.
- With `best_metric: COCO/AP`: `COCO/AP`, `COCO/AP50`, `COCO/AP75`, `COCO/AR`.
- Keypoint metrics: `PCK`, `AUC`, `EPE`, `RMSE`, and percentiles `EPE-p50` through `EPE-p99`.
- Counts and timing: `images`, `instances`, `speed/preprocess_ms`, `speed/inference_ms`, `speed/postprocess_ms` (and `speed/loss_ms` for `AnimalRTPose`).

## Configuration persistence

Command-line overrides for registered `train`, `metrics`, and `export` keys are persisted in `configs/engine.yaml`. Run-level flags (`--project`, `--name`, `--no-overwrite`, `--device`) apply only to the current run and are never saved.

For AnimalViTPose validation options (`oks_nms_threshold`, `keypoint_score_threshold`, `flip_tta`), edit the `metrics` section in `configs/engine.yaml`.
