# Managing a project

The **Manage Configure** and **Extract and Label Frames** tabs cover everything between creating a project and training on it: the
files, the frames, the splits, and the configuration.

## Project files

| File | What it holds |
|---|---|
| `project.yaml` | identity: name, worker, model, scale, date, flags (`analysis`, `public_dataset`) |
| `configs/dataset.yaml` | keypoints, classes, skeleton, OKS sigmas, split folders |
| `configs/model.yaml` | backbone, head, scale, preprocessing |
| `configs/engine.yaml` | engine parameters (`common`, `train`, `metrics`, `export`) |
| `configs/analysis.yaml` | offline analysis parameters (`pose2d`, `calibrate`, `pose3d`, `filter_*`, `angles`, `render`, `pipeline`; analysis projects only) |
| `configs/cameras.yaml` | multi-camera calibration, analysis projects only |

On **Manage Configure**, browse and load any of the project YAML files to inspect or edit values in the tree, then click **Save**; editing a file outside the window works as well when reloaded.

## Sources and frame extraction

In an analysis project, **Extract and Label Frames** extracts keyframes from videos or image folders added under `sources/`:

- **auto** — pick an algorithm (`kmeans`, `uniform`, or `None`), a cluster step, and a sample interval: `kmeans` clusters frames by appearance and keeps one
  representative per cluster so a long static recording does not flood the dataset with
  near-duplicates; `uniform` samples evenly spaced frames instead; **all** extracts frames across the selected interval without clustering.
- **manual** — prompts you to open `Start Label Frames` to curate frames directly.

The extraction backend (`animalposetracker.utils.extract_frame.KeyframeExtractor`) also offers `adaptive_kmeans`, `hierarchical`, and `dbscan`
when called from Python.

Extracted frames land in `sources/extracted/` with the source name in the filename, so each frame
can be traced back to the video it came from.

## Dataset splits

Once frames in `sources/extracted/` are labeled, **Start Create Datasets** converts the annotations (`Save YOLO Format` is always enabled; check `Save COCO Format` to generate COCO JSONs as well), prompts for `train` / `val` / `test` split ratios (default `0.8` / `0.1` / `0.1`), and populates `datasets/images/{train,val,test}`, `datasets/labels/{train,val,test}`, and optional `datasets/annotations/{train,val,test}.json`. **Check Datasets** verifies that every split image has a non-empty label file.

| Split | Used for |
|---|---|
| `train` | training epochs |
| `val` | per-epoch validation metric and early stopping |
| `test` | final evaluation, and `predict --split test` |

A frame without a label is skipped during training rather than treated as background. If image and label counts
disagree, fix the labels before starting a run.

## Editing configuration

Each workflow tab (**Training Configure**, **Evaluate Model**, **Inference Source**, **Export Model**) exposes its registered parameters directly in an editable tree (click **Edit … parameters**, adjust values, and click **Save … Parameters**). Anything marked advanced or hidden can also be edited directly in `configs/engine.yaml` or `configs/analysis.yaml`.

The full key list, with types and defaults, is the
[configuration reference](../pytorch/pytorch_config.md) — generated from the schema, so it
cannot drift from what the code accepts.
