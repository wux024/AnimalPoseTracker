# model.yaml breakdown

## Top-level keys

- `nc` — class count the head is built with
- `kpt_shape` — `[K, D]`, keypoints and channels
- `scales` — compound scaling per named size (`AnimalRTPose`)
- `pretrained_urls` — one checkpoint URL per scale (`AnimalRTPose`)

## AnimalRTPose keys

- `backbone` — CSPNeXt stack, stride per stage
- `head` — three-level pose head with upsampling, concatenation, and `YOLOPoseHead`
- `pretrained_urls` — full pose checkpoints, not backbone-only

## AnimalViTPose keys

- `backbone` — one positional `ViT` row
- `head` — `SimCCHead`, with the input grid and binning ratio derived from `image_size`
- `model_variants` — per-variant shape (`small`, `base`, `large`, `huge`) and MAE pretraining URL
- `simcc` — SimCC `split_ratio` (default `2.0`)
- `preprocessing` — `pixel_mean`, `pixel_std`, and `bbox_padding` (default `1.25`)

## Editing safely

- change a scale block before changing the graph
- run `create` on a scratch project to validate the file without training
- a reordered positional row is a different model, not an error
