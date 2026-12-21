# Setting up a new project

Install AnimalPoseTracker with the `gui` and `training` extras (`pip install -e ".[training,gui]"`, see [Installing AnimalPoseTracker](../installation.md)), then launch the desktop workspace:

```bash
conda activate animalposetracker
animalposetracker
```

## Welcome screen actions

- **Create Analysis Project**: sets up a custom video or multi-camera project (`analysis: true`), including `configs/analysis.yaml`, `configs/cameras.yaml`, `sources/`, and `analysis/`.
- **Create Model-Only Project**: sets up a project for a pre-split dataset or one of the 27 packaged public benchmark descriptors (`analysis: false`). Choose `Custom (edit dataset.yaml after creation)` to configure a new custom dataset without video analysis.
- **Load Project**: opens an existing project from `project.yaml`, `configs/engine.yaml`, or `configs/analysis.yaml`.
- **File → Open Recent**: lists the five most recently opened projects.

## Project creation fields

| Field | Options |
|---|---|
| Project name / Worker | Identifiers combined into the folder name `name-worker-model-scale-date` |
| Date | Auto-filled with today's date (`YYYYMMDD`) in the GUI |
| Model family | `AnimalRTPose` (one-stage) or `AnimalViTPose` (top-down SimCC) |
| Model scale | `N`/`S`/`M`/`L`/`X` for `AnimalRTPose`; `S`/`B`/`L`/`H` for `AnimalViTPose` |
| Workspace | Parent directory where the project folder is created |

After creation, `project.yaml` stores project identity and flags, while `configs/` holds `dataset.yaml`, `model.yaml`, `engine.yaml`, and (for analysis projects) `analysis.yaml` and `cameras.yaml`.

To enable video and 3D analysis on an existing custom model-only project later, select **Tools → Enable pose analysis for this project** (not available for packaged public benchmarks).
