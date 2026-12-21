# Get started with AnimalPoseTracker

This guide summarizes what you need, the two supported model families, and the workflow from project creation to deployment and 3D analysis. It assumes no specific species, viewpoint, or camera count.

```{hint}
If you are new to pose estimation, read *What AnimalPoseTracker supports* below first, then follow the [User guide](main-workflows/user-guide.md) from Phase 1. For a shorter path to a trained model, see the [single-animal quick guide](quick-start/single_animal_quick_guide.md).
```

## Introduction

**AnimalPoseTracker** manages multiple markerless pose estimation projects. Each project directory is identified by name, worker, model, scale, and creation date, and stores four core configuration files (`project.yaml`, `configs/dataset.yaml`, `configs/model.yaml`, and `configs/engine.yaml`). Analysis projects created with `--analysis` also include `configs/analysis.yaml`, `configs/cameras.yaml`, `sources/`, and `analysis/`.

Both model families produce the same downstream table format (`analysis/pose2d/<state>/<clip>_<cam>.csv`) and work with the same tracking and 3D reconstruction stages.

## Installing AnimalPoseTracker

See [Installing AnimalPoseTracker](installation.md) for environment setup, optional extras, and the deployment engine matrix. Continue here once `animalpose-cli --version` succeeds.

## What AnimalPoseTracker supports

Defaults in each model profile are pre-populated at project creation, so you only need to override the settings you want to change.

### Model families

Choose the model family when creating a project:

- **AnimalRTPose**: single-stage model (scales `N`, `S`, `M`, `L`, `X`) that predicts bounding boxes and keypoints in one forward pass without a separate detector. Recommended default for single-animal and small-group recordings.
- **AnimalViTPose**: top-down Vision Transformer with a SimCC head (scales `S`, `B`, `L`, `H`). Each instance is cropped from a bounding box (from split annotations during training, validation, and split prediction, or from an external detector during video analysis and live inference), and predicted keypoints are mapped back to image coordinates.

There is no separate multi-animal project mode, no species-specific model zoo, and no bundled detector. Pretrained checkpoints are family-level backbones or pose models (see [Pretrained weights and benchmarks](ModelZoo.md)).

```{tip}
Start with AnimalRTPose on a small labeled dataset before tuning top-down detector and crop settings.
```

### Learning resources

- [User guide](main-workflows/user-guide.md): the complete workflow organized into six phases.
- [Single-animal quick guide](quick-start/single_animal_quick_guide.md): step-by-step walkthrough from project creation through evaluation, prediction, and video analysis.
- [Multi-camera 3D](Overviewof3D.md): ChArUco calibration, instance association, triangulation, and rendering.
- [Pose analysis workflow](recipes/post.md): Python API for temporal filtering and triangulation.
- [Configuration reference](pytorch/pytorch_config.md): full key registry generated from `animalposetracker/config/schema.py`.

### Prerequisites

- **Videos or images spanning the target behaviors**: short diverse clips across individuals and backgrounds generalize better than a single long clip.
- **Compute**: training works on CPU for smoke tests, though a CUDA GPU is recommended for full runs. Inference on exported artifacts runs on CPU, GPU, or NPU depending on the backend.
- **Annotations**: either format is supported directly for one-stage training and validation:
  - YOLO-Pose TXT (one file per image);
  - COCO Keypoints JSON (one file per split). Note that top-down `predict --split` reads instance boxes from COCO JSON split annotations.

### What is not required

- No fixed camera model or video format: color, monochrome, phone video, and lab cameras are supported.
- No fixed operating system: CLI and Python APIs run on Linux, Windows, and macOS; the desktop GUIs require the `gui` extra.
- No detector for one-stage AnimalRTPose, or for AnimalViTPose during training, validation, and COCO split prediction. A detector is required only when running AnimalViTPose on unannotated videos (`pose2d`) or live streams (`infer`).

## Workflow overview

The workflow spans eight stages (documented across six phases in the [User guide](main-workflows/user-guide.md)). Stages 1 to 7 run via CLI or desktop GUIs; stage 8 requires a calibrated multi-camera rig.

| Step | Stage | Command |
|---|---|---|
| 1 | Create or validate a project | `animalpose-cli create` / `load` |
| 2 | Label boxes, classes, keypoints, and skeleton | `animalpose-annotator` |
| 3 | Train | `animalpose-cli train` |
| 4 | Evaluate on the validation split | `animalpose-cli val` |
| 5 | Predict on images/splits (`predict`) or project videos (`pose2d`) | `animalpose-cli predict` / `pose2d` |
| 6 | Export to a deployment format | `animalpose-cli export` |
| 7 | Run live inference on an exported artifact | `animalpose-cli infer` |
| 8 | Calibrate, filter, triangulate, compute joint angles, and render 3D | `calibrate` / `filter-2d` / `pose3d` / `filter-3d` / `angles` / `render-*` / `pipeline` |

## Choosing a model family

- **Single animal or separated animals, real-time speed, no detector**: use `AnimalRTPose` (the default in `create`). Scale `N` is fastest; `X` is most accurate.
- **Overlapping instances with reliable bounding boxes**: use `AnimalViTPose` (`--model AnimalViTPose`), which crops each instance before keypoint localization.
- **Comparing both**: create two projects referencing the same dataset descriptor and run `train` and `val`. Metrics in `metrics.json` use the same split, OKS sigmas, and evaluation code.

```{important}
The model family is stored in `project.yaml` at creation time and selects the corresponding profile from `animalposetracker/cfg/defaults/engine.yaml` when writing `configs/engine.yaml`. To switch model families, create a new project.
```

### Top-down box sources

`AnimalViTPose` obtains instance boxes from an explicit source at each stage:

- Training, validation, and `predict --split`: split annotations.
- Project videos (`pose2d`): `--detector-weights` (or a Python box provider).
- Live inference (`infer`): `--detector-weights` (an ONNX detector outputting `(1, N, 6)` boxes).

`val`, `predict`, and `pose2d` never load a detector implicitly.

## Ways to run AnimalPoseTracker

All interfaces read and write the same project files:

- **Quick guide**: [Single-animal quick guide](quick-start/single_animal_quick_guide.md) walks through a project from creation to prediction.
- **Desktop GUIs**: [Project workspace GUI](gui/PROJECT_GUI.md) covers project management, frame extraction, training, evaluation, prediction, export, and the **Pose Analysis Pipeline** tab. `animalpose-annotator` handles labeling, and `animalpose-inferencer` runs exported artifacts on cameras or video files (CLI `infer` also accepts stream URLs).
- **Command line**: the primary path used across the user guide.

```{warning}
On Windows, opening a camera in the inferencer may trigger a firewall prompt on first launch. The desktop applications do not accept inbound network connections.
```

Example terminal sequence (place images/labels in `datasets/` before running `train`, and supply a local pretrained checkpoint under `pretrained/` or pass `--no-pretrained` for AnimalRTPose):

```bash
animalpose-cli --help
animalpose-cli create --dataset trimouse --workspace projects --name demo --worker me \
    --model AnimalRTPose --scale N --date demo
animalpose-cli train --config projects/demo-me-AnimalRTPose-N-demo/configs/engine.yaml --no-pretrained
```

Command-line overrides on `train`, `val`, `export`, and analysis commands are persisted in `configs/engine.yaml` (or `configs/analysis.yaml`). Run-level options (`--project`, `--name`, `--no-overwrite`, `--device`) apply only to the current run and are never saved.

## Useful links

- [Installing AnimalPoseTracker](installation.md): environment setup, full extras table, and runtime engines.
- [User guide](main-workflows/user-guide.md): detailed six-phase workflow.
- [Multi-camera 3D](Overviewof3D.md): calibration, triangulation, and rendering.
- [Deployment formats](recipes/DeploymentFormats.md): export targets and quantization details.
- [Citation](citation.md): publications and BibTeX entries.
