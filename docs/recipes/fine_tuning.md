# Fine-tuning a pretrained checkpoint

Fine-tuning is the normal way to start a project: the model already knows what an animal looks
like, and your labels only have to teach it the landmarks.

## Start from pretrained

```bash
animalpose-cli train --config configs/engine.yaml \
    --pretrained pretrained/best.pt --epochs 60 --freeze 10
```

Three things differ from a from-scratch run:

| Setting | From scratch | Fine-tune |
|---|---|---|
| `--pretrained` | `--no-pretrained` (or `pretrained: false` in the config) | a checkpoint path |
| `--freeze` | omitted / `null` | `5`–`10` (layer count or comma-separated layer indices) |
| `--learning-rate` | profile default | roughly a tenth of it |

The learning rate matters most: a full-rate schedule on a pretrained backbone destroys what it
learned in the first epoch.

## Freeze layers

`--freeze N` freezes the first `N` graph layers (or explicit indices such as `--freeze 0,1,2`) for the entire training run. What it
buys:

- the head adapts to your keypoint layout without disturbing early backbone features;
- a small dataset trains without overfitting the backbone;
- a short run finishes sooner.

What it costs: if your species looks nothing like the pretraining data, frozen backbone layers cap
accuracy — freeze fewer layers, start a second fine-tuning pass from `best.pt` without `--freeze`, or train from scratch.

## Small-data settings

| Symptom | Setting |
|---|---|
| overfitting after a few epochs | more augmentation, lower learning rate, freeze more early layers |
| validation loss flat | raise the learning rate, freeze fewer layers (or run a second unfrozen stage) |
| good train, bad val | split leakage: verify that `val` frames come from different videos |

A few hundred labeled frames per behavior is a realistic starting point; the point of
fine-tuning is that you do not need thousands.

## Compare before and after

```bash
animalpose-cli val --config configs/engine.yaml --weights before.pt --output-dir engine/val-before
animalpose-cli val --config configs/engine.yaml --weights engine/train/weights/best.pt \
    --output-dir engine/val-after
```

Same split, same sigmas, same decoder — so the difference is the fine-tuning, not the setup. If
the number did not move, the labels did not teach anything new: look at the per-keypoint
breakdown before adding more epochs.

## Export

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx --dynamic --opset 17
```

A fine-tuned checkpoint exports exactly like a from-scratch one; the sidecar records the
preprocessing and the class/keypoint contract either way.
