# Fine-tuning

Adapt a trained checkpoint or pretrained weights to a new dataset, viewpoint, or species without training from scratch.

## Fine-tuning from a checkpoint

For `AnimalRTPose`:

```bash
animalpose-cli train --config configs/engine.yaml \
    --pretrained pretrained/best.pt --freeze 10 --epochs 60 --learning-rate 0.001
```

For `AnimalViTPose` (which has only 2 graph layers: `0=ViT`, `1=SimCCHead`), pass `--freeze 1` to freeze the ViT backbone while training the head:

```bash
animalpose-cli train --config configs/engine.yaml \
    --pretrained pretrained/best.pt --freeze 1 --epochs 60 --learning-rate 0.0005
```

Passing `--freeze 10` on `AnimalViTPose` raises a `ValueError` because the model has 2 layers.

To train from scratch, pass `--no-pretrained` (or set `train.run.pretrained: false` in `configs/engine.yaml`).

## Choosing `--freeze`

- **`--freeze 5` to `10` (`AnimalRTPose`)** / **`--freeze 1` (`AnimalViTPose`)**: freezes early backbone layers to reduce overfitting on small datasets (fewer than ~200 images).
- **No `--freeze` (full fine-tuning)**: trains all parameters; preferred when the new species, lighting, or camera geometry differs substantially from the source checkpoint.

## Comparing runs

Keep the validation split, `kpt_oks_sigmas`, and `metrics.oks_area_mode` fixed. Save each fine-tuning run to its own directory with `--output-dir engine/train_ft` (or `--no-overwrite`), then compare `metrics.json` and inspect visual overlays in `engine/predict/images/` along with `EPE-p50` to `EPE-p99` percentiles before adding more epochs.
