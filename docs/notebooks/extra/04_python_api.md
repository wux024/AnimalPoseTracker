# Driving the pipeline from Python

The command line is a thin shell over functions you can call directly. Every subcommand
takes its flags as a list, so anything that works in the terminal works here.

## Opening a project

```python
from animalposetracker.project.api import AnimalPoseTrackerProject

project = AnimalPoseTrackerProject()
project.load_project_config("projects/demo-user-AnimalRTPose-N-20261203/project.yaml")
project.print_project_info()
```

`load_project_config` reads `project.yaml` and its `configs/` companions (`dataset.yaml`, `model.yaml`, `engine.yaml`, and `analysis.yaml` when present); the object
then carries the dataset description, the model family, and the runtime settings.

## Creating one

```python
project = AnimalPoseTrackerProject()
project.local_path = "projects"
project.create_model_only_project()   # or project.create_analysis_project()
project.enable_analysis()             # upgrades a custom model-only project in place
```

`create_model_only_project` writes `project.yaml` and `configs/{dataset,model,engine}.yaml`;
`enable_analysis` (or calling `create_analysis_project` directly) adds `configs/analysis.yaml`, an empty `configs/cameras.yaml`, `sources/`, and `analysis/`.

## Training and validating

```python
project.train()
project.process.wait()        # launches a subprocess; writes engine/train/

project.evaluate()
project.process.wait()        # writes engine/val/metrics.json

project.resume("engine/train/weights/last.pt")
project.process.wait()
```

These launch the same worker commands the CLI drives, so the console output and the files
under `engine/` are identical.

## Predicting on images or splits

```python
output = project.predict(source="datasets/images/test")   # or split="test"
project.process.wait()
```

Returns `engine/predict`, holding `coco.json` and rendered drawings in `images/`. For project videos (`analysis/pose2d/`), call the `pose2d` stage below.

## Any stage, directly

Each subcommand is a function that takes its flags as a list:

```python
from animalposetracker.analysis.commands.pose2d import run as pose2d
from animalposetracker.analysis.commands.filter import run as filters
from animalposetracker.analysis.commands.pose3d import run as pose3d
from animalposetracker.analysis.pose3d.angles_cli import run as angles
from animalposetracker.analysis.commands.render import run as render

pose2d(["--config", "configs/analysis.yaml", "--clips", "hand_0", "--render-2d"])
filters("2d", ["--config", "configs/analysis.yaml", "--method", "savgol", "--window", "5"])
pose3d(["--config", "configs/analysis.yaml", "--render-3d"])   # smoothed input follows common.filtered_2d
angles(["--config", "configs/analysis.yaml"])
render("3d", ["--config", "configs/analysis.yaml", "--clips", "hand_0"])
```

## Triangulating in memory

For a one-off check that does not need the project layout:

```python
from animalposetracker.analysis.pose3d.bridge import triangulate_multiview_predictions

result = triangulate_multiview_predictions(
    predictions_by_camera={"left": left_records, "right": right_records},
    cameras={"left": left_calibration, "right": right_calibration},
)
```

This is the bridge helper wrapped by `project.triangulate(...)`; it takes already-loaded records and
calibrations rather than paths.
