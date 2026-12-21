# model.yaml breakdown

Reference for keys inside `configs/model.yaml`.

## Shared top-level keys

- `nc`: class count (`1` for class-agnostic `AnimalViTPose`).
- `kpt_shape`: `[K, D]`, keypoint count and channel count (`2` or `3`).
- `backbone`: ordered list of `[from, repeats, module, args]` layer rows.
- `head`: ordered list of layer rows ending in `YOLOPoseHead` or `SimCCHead`.

## AnimalRTPose keys

- `scales`: compound scaling constants `[depth, width, max_channels]` for `n`, `s`, `m`, `l`, and `x`.
- `pretrained_urls`: full pose checkpoint URLs per scale.

## AnimalViTPose keys

- `model_variants`: per-variant dimensions (`embed_dims`, `num_layers`, `num_heads`, `feedforward_channels`, `drop_path_rate`) and MAE backbone `pretrained_url` for `small`, `base`, `large`, and `huge`.
- `simcc`: `split_ratio` (default `2.0`).
- `preprocessing`: `pixel_mean`, `pixel_std`, and `bbox_padding` (default `1.25`).
- Input resolution and feature-map grid (`image_size // patch_size`) in `SimCCHead` are derived from `image_size` at build time.

## Editing safely

- Adjust `scales` or `model_variants` before editing graph rows.
- Validate edits without PyTorch using `python -m animalposetracker.engine.nn configs/model.yaml -s n`.
- Positional arguments are order-sensitive; reordering rows changes the constructed architecture.
