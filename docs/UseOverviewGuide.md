# 🥳 Get started with AnimalPoseTracker: our key recommendations

Below we outline what you need to get started, the two model families the toolbox carries,
and the full workflow from an empty folder to a deployed model. It assumes nothing about
your species, viewpoint or camera count.

```{note}
The documentation is being expanded. The user guide, the reference pages and the demo
walkthroughs are complete; the notebooks section will gain executable examples later.
```

```{hint}
💡📚 If you are new to pose estimation, read *What we support* below first, then follow the
[User guide](main-workflows/user-guide.md) from Phase 1. The [single-animal quick guide](quick-start/single_animal_quick_guide.md) is the
shortest path to a trained model.
```

## Introduction

**AnimalPoseTracker** is a toolbox for markerless pose estimation of animals performing
various behaviors. It manages multiple projects; each project is identified by a name, a
worker, and the creation date, and lives in a directory that holds four core configuration
files (`project.yaml`, `configs/dataset.yaml`, `configs/model.yaml`, and `configs/engine.yaml`, plus `configs/analysis.yaml` and `configs/cameras.yaml` in analysis projects) alongside everything the stages write.

A project does not lock the downstream pipeline to a particular model. The same 2D keypoint tables (`analysis/pose2d/<state>/<clip>_<cam>.csv`), the same
tracking records, and the same 3D stage serve both model families, so switching the model
changes the model family at project creation rather than the downstream workflow.

## Installing AnimalPoseTracker

We do not cover installation in depth on this page. The commands, the extras and the engine
matrix are in [Installing AnimalPoseTracker](installation.md); come back here once
`animalpose-cli --version` answers.

## What we support

We are primarily a package that trains and serves pose models. There are many knobs, but the
defaults are chosen to work before they are tuned — pass only what you need to `create` and
the rest stays at the model profile's values.

### Main modes of AnimalPoseTracker

There are **two model families**, and the choice between them is the first decision a
project makes:

- **AnimalRTPose** — one stage (bottom-up in the papers). Boxes and keypoints come out of a
  single forward pass, so it needs no detector and no instance crop. Scales N / S / M / L / X.
  This is the default, and the right starting point for most single-animal and small-group
  recordings.
- **AnimalViTPose** — top-down. A box is supplied (from your labels on dataset splits, or from a detector in
  video analysis and live inference), the instance is cropped and resized, a ViT with a SimCC head predicts the
  keypoints inside the crop, and the points are mapped back to the source image. Scales:
  Small / Base / Large / Huge (`S` / `B` / `L` / `H`). This is the accuracy path when boxes are available.

To note: there is no separate multi-animal project mode, no task-specific model collection, and no detector
shipped with the package. The packaged weights are family-level pretrained checkpoints (see
[Pretrained weights and benchmarks](ModelZoo.md)), not models trained for a particular species.
The one-stage family predicts instances directly; the top-down family needs boxes, which
training, validation, and split prediction read from the split's annotations, while `pose2d` and live inference obtain them from
`--detector-weights`.

```{tip}
Start with AnimalRTPose on a packaged dataset, even if your goal is the top-down family. One
short run through the workflow makes the later decisions — boxes, crops, evaluation — much
easier to reason about.
```

### Additional learning resources

- [User guide](main-workflows/user-guide.md) — the workflow in six phases, one section per
  step.
- [Usage demo](quick-start/single_animal_quick_guide.md) — a full run on a built-in dataset: create, train, validate, predict,
  and export.
- [Multi-camera 3D](Overviewof3D.md) — calibration, association, triangulation, and rendering.
- [Pose analysis workflows](recipes/post.md) — the Python API for tracking, filtering, and
  triangulation.
- [Configuration reference](pytorch/pytorch_config.md) — every registered key, generated
  from the schema.

### What you need to get started

- **A set of videos or images that span the behaviors you want to track.** Ten short clips
  across backgrounds and individuals beat one long clip of one animal: the model can only
  learn what the labels show it.
- **Ideally, a computer with a GPU.** Training runs on the CPU, but a CUDA device is what
  makes a full run practical. Inference on an exported artifact runs anywhere.
- **Labels.** Either format works, and both are read directly:
  - YOLO-Pose TXT, one file per image;
  - COCO Keypoints JSON, one file per split.

### What you DON'T need to get started

- No specific camera or video format. Color, monochrome, phone footage, and lab cameras are
  all fine — if you can see what you want to measure, the toolbox can be trained on it.
- No specific computer. The package runs on Linux, Windows, and macOS; the desktop
  applications need the `gui` extra, while the CLI does not.
- No detector, unless you run the top-down family on unannotated videos (`pose2d`) or in live inference (`infer`). For training, validation, and
  dataset-split prediction (`predict --split`), boxes come from the annotations you already have.

## Workflow overview

Every project follows the same eight steps. Steps 1–7 run from the command line or the
desktop applications; step 8 needs a calibrated camera rig.

| Step | What happens | Command |
|---|---|---|
| 1 | Create the project and its configuration files (`load` validates an existing project) | `animalpose-cli create` / `load` |
| 2 | Label boxes, classes, keypoints, and skeleton | `animalpose-annotator` |
| 3 | Train | `animalpose-cli train` |
| 4 | Validate on the validation split | `animalpose-cli val` |
| 5 | Predict on images/splits (`predict`) or project videos (`pose2d`) | `animalpose-cli predict` / `pose2d` |
| 6 | Export to a deployment format | `animalpose-cli export` |
| 7 | Run an exported artifact live | `animalpose-cli infer` |
| 8 | Calibrate, filter, triangulate, compute angles, and render 3D | `calibrate` / `filter-2d` / `pose3d` / `filter-3d` / `angles` / `render-*` / `pipeline` |

You can have as many projects on one machine as you wish. Each stage resumes from the
project directory, so a run can be stopped and continued without re-deriving anything.

## Usage advice & project types

### First project: which model family?

*Which situation is yours?*

- **One animal (or a few well-separated ones), real-time matters, no detector available:**
  use AnimalRTPose. `create` defaults to it; `--scale N` is the fastest, `--scale X` the most
  accurate.
- **Instances overlap, or you already have reliable boxes:** use AnimalViTPose. It crops each
  instance from its box, so overlapping animals stop competing for the same pixels. Pass
  `--model AnimalViTPose`.
- **You want to compare both:** create two projects on the same dataset descriptor and run
  the same `train` / `val`. `metrics.json` is directly comparable because the split, the OKS
  sigmas and the metric definitions are the same; the decoders differ (one-stage head vs
  SimCC), which is part of what you are comparing.

```{important}
The model family is fixed per project: it is written into `project.yaml` at `create` time
and selects the matching profile from `cfg/defaults/engine.yaml` when generating `configs/engine.yaml`. Changing it requires creating a new project,
not editing a runtime configuration key.
```

### Getting started with the top-down family

The top-down family needs boxes at every stage:

- training, validation, and dataset-split prediction (`predict --split`) read them from the split annotations;
- project video prediction (`pose2d`) takes them from `--detector-weights` (or a custom box provider in Python);
- live inference (`infer`) takes them from `--detector-weights`, or from an artifact whose output
  schema already carries detections.

`animalpose-cli val`, `predict`, and `pose2d` never load a detector implicitly — the box
always comes from the labels or from an explicit detector argument. That is deliberate: it
keeps evaluation honest and deployment explicit.

## How to run AnimalPoseTracker

There are several ways to use it. Pick the one that fits your experience, and switch
whenever you like — they read and write the same files.

- **Option 1**: the [single-animal quick guide](quick-start/single_animal_quick_guide.md) — a full run on a built-in dataset.
- **Option 2**: the [desktop applications](gui/PROJECT_GUI.md) — the workspace, the
  annotator and the inferencer.
- **Option 3**: the command line — the most direct route to every stage, and the one the
  user guide follows.

### Option 1: the usage demo

One run end to end on the Tri-Mouse profile: `create`, `train`, `val`, `predict`, `export`,
then `infer` on the artifact. It writes every file the later stages expect, so it doubles as
a reference for what a project should look like.

### Option 2: using the desktop applications

```{warning}
On Windows, the first launch may ask for firewall access when a camera is opened in the
inferencer. Allow it on private networks; the applications never listen for inbound
connections.
```

The workspace covers project management, frame extraction, training, evaluation, prediction,
export, and the **Pose Analysis Pipeline** tab. The annotator draws boxes, classes, keypoints, and the skeleton. The
inferencer window runs an exported artifact on a camera or video file (`animalpose-cli infer` also accepts stream URLs).

### Option 3: using the terminal

```bash
animalpose-cli --help
animalpose-cli create --dataset trimouse --workspace projects --name demo --worker me \
    --model AnimalRTPose --scale N --date demo
animalpose-cli train --config projects/demo-me-AnimalRTPose-N-demo/configs/engine.yaml
```

Every command takes `--help`. Command-line values override `configs/engine.yaml` and are
recorded there, so the next run starts from what this one used; run-level keys (`--project`,
`--name`, `--no-overwrite`, `--device`) are never written back.

## Useful links

- [Installing AnimalPoseTracker](installation.md) — environment, extras, engines.
- [User guide](main-workflows/user-guide.md) — the workflow in six phases.
- [Multi-camera 3D](Overviewof3D.md) — the 3D stage.
- [Deployment formats](recipes/DeploymentFormats.md) — the export matrix.
- [Citation](citation.md) — what to cite for each part.
