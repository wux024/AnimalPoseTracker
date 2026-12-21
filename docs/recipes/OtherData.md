# Bringing your own dataset

A dataset is described by a YAML file (`configs/dataset.yaml` inside a project, or a descriptor passed to `create --dataset path/to/data.yaml`). Both YOLO-Pose TXT and COCO Keypoints JSON formats are supported.

## Required and optional fields

| Field | Required | Notes |
|---|---|---|
| `path` | Optional | Dataset root directory (defaults to the YAML file's parent directory if omitted) |
| `train` | Yes | Training split folder or JSON path relative to `path` |
| `val` | Optional | Validation split (omitting it disables validation) |
| `test` | Optional | Test split |
| `names` | Yes | Class index mapping (`{0: mouse}` or list) |
| `kpt_shape` | Yes | `[K, D]`, keypoint count and channel count (`2` or `3`) |
| `keypoint_names` | Recommended | Ordered list of `K` landmark names |
| `skeleton` | Recommended | List of `[i, j]` index pairs |
| `flip_idx` | Optional | Permutation of `0..K-1` for horizontal flips |
| `kpt_oks_sigmas` | Optional | Per-keypoint OKS tolerance constants |

## Supported directory layouts

### YOLO-Pose TXT

```text
datasets/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

For one-stage `AnimalRTPose`, images without a matching `.txt` label file are accepted as negative/background samples with empty targets. For top-down `AnimalViTPose`, images without annotated bounding boxes are skipped (and an empty top-down split raises an error).

### COCO Keypoints JSON

```text
datasets/
├── images/
│   ├── train/
│   └── val/
└── annotations/
    ├── train.json
    └── val.json
```

Top-down `predict --split` expects COCO JSON split annotations containing instance bounding boxes.

## Keypoint defaults

- **`flip_idx`**: if omitted, horizontal flip augmentation (`fliplr` / `horizontal_flip_probability`) and vertical flips are disabled with a warning.
- **`kpt_oks_sigmas`**: if omitted for `kpt_shape: [17, 3]`, the loader silently uses the 17 COCO person sigmas. For any other keypoint count, it logs a warning and falls back to uniform `1 / K`.

## Creating a project from your data

1. **Inline CLI flags**: `animalpose-cli create --keypoints 12 --classes 1 --class-names mouse --dataset-root /path/to/datasets ...`
2. **Custom YAML descriptor**: `animalpose-cli create --dataset /path/to/custom.yaml ...`
3. **Packaged benchmark descriptor**: `animalpose-cli create --dataset trimouse ...` (copy images into `datasets/` or update `path:` afterwards).
