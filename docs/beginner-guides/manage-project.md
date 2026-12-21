# Managing a project

## Project configuration files

Every project directory holds:

- `project.yaml`: name, worker, model family, scale, date, `sources`, `analysis`, and `public_dataset`.
- `configs/dataset.yaml`: `names`, `kpt_shape`, `keypoint_names`, `skeleton`, `flip_idx`, `kpt_oks_sigmas`, `path`, and split folders.
- `configs/model.yaml`: model graph, scaling parameters, and preprocessing defaults.
- `configs/engine.yaml`: `common.device`, `train`, `metrics`, and `export`.
- `configs/analysis.yaml` (analysis projects): `common.filtered_2d`, `common.filtered_3d`, `pose2d`, `pose3d`, `calibrate`, `render`, `filter_2d`, `filter_3d`, `angles`, and `pipeline`.
- `configs/cameras.yaml` (analysis projects): camera calibration written by `calibrate`.

On the **Manage Configure** tab, browse and open any of these YAML files (`project`, `dataset`, `model`, `engine`, `analysis`, or `cameras`) to edit values in the tree view, then click **Save**. Saving `engine.yaml` or `analysis.yaml` updates only that file and reloads the merged in-memory runtime view.

## Extracting frames (analysis projects)

On **Extract and Label Frames**, select videos from `sources/videos/` and choose an extraction method:

- **auto**: samples representative frames using `adaptive_kmeans`, `hierarchical`, `dbscan`, `kmeans`, or `uniform`.
- **manual**: lets you pick specific frames interactively.
- **all**: exports every frame from the selected videos.

Click **Start Extract** to write images into `sources/extracted/`.

## Building dataset splits

After labeling frames in `animalpose-annotator`:

1. Set the train / val / test split ratios (default `0.8 / 0.1 / 0.1`).
2. **Save YOLO Format** is enabled by default; optionally check **Save COCO Format** to also write `datasets/annotations/{train,val,test}.json`.
3. Click **Start Create Datasets** to populate `datasets/images/<split>/`, `datasets/labels/<split>/`, and (if enabled) `datasets/annotations/`.
4. Click **Check Datasets** to verify YOLO `.txt` label files against split images.

Handling of images without labels differs by model family:

- **AnimalRTPose** (one-stage): keeps unlabeled images as negative/background samples with empty targets.
- **AnimalViTPose** (top-down): skips images with no bounding boxes during training.

For a complete list of configuration keys, see [Configuration reference](../pytorch/pytorch_config.md).
