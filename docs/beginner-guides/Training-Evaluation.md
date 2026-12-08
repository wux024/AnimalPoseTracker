# Training and evaluation

The **Training Configure** and **Evaluate Model** tabs are the desktop equivalents of `animalpose-cli train` and
`animalpose-cli val`.

## The training form

| Field | Meaning |
|---|---|
| `model` / `data` | derived from the project layout; shown read-only |
| `epochs` | upper bound — early stopping can end the run sooner |
| `batch_size` | per-device batch; lower it when the GPU runs out of memory |
| `image_size` | square input; smaller is faster and less accurate |
| `device` | `auto`, `0`, `0,1` for multi-GPU, or `cpu` |
| `num_workers` | dataloader processes |
| `early_stopping_patience` | epochs without validation improvement before stopping (`0` disables) |

The tree also exposes optimizer, learning rate, warmup, `amp`, loss weights, `cache`, and `pretrained` (click **Edit training parameters** to unlock editing, then **Save Training Parameters**). Advanced keys such as `freeze` (freezing the first N layers or explicit layer indices) live in
`configs/engine.yaml`. Every workflow tab saves its edited values to `configs/engine.yaml` (and `configs/analysis.yaml` where applicable) so the window and the run never disagree.

![Training configuration](../assets/screenshots/training.png)

## Curves and logs

While training runs (**Start Train** / **End Train** / **Resume Train**), the window streams progress from `training.jsonl` into the status bar. The
same numbers are written to:

- `engine/train/training.jsonl` and `engine/train/training.csv` — one record per epoch, machine-readable;
- `engine/train/results.png` — the curves, written at the end of the run;
- `engine/train/weights/best.pt` and `last.pt`.

Early stopping is a normal completion: the process exits 0 and `best.pt` is final. A run that
stops early is not a failed run.

## Validation metrics

The **Evaluate Model** tab loads a checkpoint and reports on the validation split:

| Metric | Reading |
|---|---|
| AP / AR | keypoint average precision and recall over OKS thresholds |
| PCK | correct keypoints within a fraction of the instance scale |
| AUC | area under the PCK curve |
| EPE | end-point error in pixels |

The per-keypoint breakdown is the useful part: one landmark with a much lower AP is where the
labels or the crop need attention.

![Evaluation results](../assets/screenshots/evaluate.png)

## What to do with a weak metric

1. Look at the per-keypoint AP — a single bad landmark is usually a labeling problem.
2. Render predictions for a few frames and watch where the skeleton slides off.
3. Relabel those frames, then retrain with `--pretrained engine/train/weights/best.pt` and `--freeze N` to freeze the early layers.

The full loop is Phase 5 of the [User guide](../main-workflows/user-guide.md).
