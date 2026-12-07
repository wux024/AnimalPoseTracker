# Setting up a new project

The first ten minutes: install, launch, and create a project you can train on.

## Installation

Follow [Installing AnimalPoseTracker](../installation.md) with the `gui` extra. The window
will not start without PySide6:

```bash
pip install -v -e ".[training,gui]"
```

## Launching the workspace

```bash
conda activate animalposetracker
animalposetracker
```

The workspace opens on the welcome page, with shortcuts to create or load a project (`File → Open Recent` also keeps your last five projects).

## Creating or loading a project

Three welcome-page actions cover the common starting points:

- **Create Analysis Project** — start a custom project (`analysis: true`) with video/image source management, frame extraction, and the **Pose Analysis Pipeline** tab.
- **Create Model-Only Project** — start a project (`analysis: false`) from one of the 27 packaged benchmarks or a custom dataset (`Tools → Enable pose analysis for this project` can unlock the analysis tabs later for custom projects).
- **Load Project** — open an existing project's `project.yaml` (or `configs/engine.yaml` / `configs/analysis.yaml`); everything the stages wrote is already
  there.

A project directory is self-describing: `project.yaml` names it, and `configs/` describes it. Closing and reopening the window loses no project state.

## New project step-by-step

1. **Define the dataset or keypoints.** In **Create Model-Only Project**, choose a packaged benchmark (Tri-Mouse, AP10K, AnimalPose, …) or `Custom (edit dataset.yaml after creation)`. In **Create Analysis Project**, set keypoint and class counts, names, visibility, and optional source videos or image folders (from the CLI, `--dataset <name|path>` or `--keypoints 12 --classes 2 --class-names pup,mus` covers the same options).
2. **Pick the model family.** `AnimalRTPose` for one-stage, `AnimalViTPose` for top-down. This is
   written into `project.yaml` and cannot be changed later.
3. **Pick the scale.** `N`/`S`/`M`/`L`/`X` for the one-stage family, `S`/`B`/`L`/`H` (Small/Base/Large/Huge) for the
   top-down family. Start small; scale up when the metrics justify it.
4. **Name it.** Set the project and worker names; the directory becomes `name-worker-model-scale-date`.
5. **Choose where it lives.** A workspace folder that already holds other projects works cleanly.

The form only writes what you fill in; everything else keeps the model profile's defaults.

## Next steps

- [Managing a project](manage-project.md) — frames, splits, configuration.
- [Labeling poses](labeling.md) — the annotator.
- [Training and evaluation](Training-Evaluation.md) — the training form.
