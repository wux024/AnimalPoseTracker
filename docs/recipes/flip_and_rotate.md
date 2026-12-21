# Augmentation and flip tables

Horizontal flip augmentation mirrors image pixels and coordinates. Without a correct `flip_idx` mapping left and right landmarks, flipped targets swap landmark identities.

## Defining `flip_idx`

In `configs/dataset.yaml`, `flip_idx` is a permutation of `0..K-1`. For example, if keypoint `0` is the nose, `1` is the left ear, and `2` is the right ear:

```yaml
flip_idx: [0, 2, 1]
```

Midline points map to themselves; left/right pairs point to each other. If `flip_idx` is omitted, horizontal (and vertical) flips are disabled with a warning.

## Augmentations by model family

Settings are under `train.augmentation` in `configs/engine.yaml`:

- **AnimalRTPose** (one-stage): supports `mosaic`, `mixup`, random perspective/affine transforms (`degrees`, `translate`, `scale`, `shear`, `perspective`), HSV color jitter (`hsv_h`, `hsv_s`, `hsv_v`), `bgr`, `fliplr`, and `flipud`. Mosaic and mixup are disabled for the final `close_mosaic` epochs. Note that HSV color jitter runs before flip transforms in `data/augment.py`, and mosaic/mixup adjust instance positions and clip out-of-frame boxes/keypoints.
- **AnimalViTPose** (top-down): supports `horizontal_flip_probability`, half-body cropping (`half_body_probability`, `half_body_upper_probability`, `half_body_scale_factor`), and random bounding-box perturbation (`bbox_shift_probability`, `bbox_shift_factor`, `bbox_scale_factor`, `bbox_rotation_probability`, `bbox_rotation_factor`). Mosaic, mixup, and HSV color jitter do not apply to `AnimalViTPose`.

Note that validation flip test-time augmentation (`metrics.flip_tta`) for `AnimalViTPose` also relies on `flip_idx`.
