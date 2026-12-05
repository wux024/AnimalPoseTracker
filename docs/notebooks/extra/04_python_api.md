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

`load_project_config` reads `project.yaml` and its three `configs/` companions; the object
then carries the dataset description, the model family and the runtime settings.

## Creating one

```python
project = AnimalPoseTrackerProject()
project.local_path = "projects/demo"
project.create_analysis_project()
project.enable_analysis()
```

`create_analysis_project` writes `configs/dataset.yaml` and `configs/engine.yaml`;
`enable_analysis` adds the multi-camera configuration and an empty `configs/cameras.yaml`.

## Training and validating

```python
project.train()       # blocks; writes build/train/
project.evaluate()    # writes build/val/metrics.json
project.resume("build/train/weights/last.pt")
```

These shell out to the same engine the CLI drives, so the console output and the files
under `build/` and `analysis/` are identical.

## Predicting

```python
output = project.predict(inference_source="sources/videos")
```

Returns `analysis/pose2d`, holding one table per clip and camera (`analysis/pose2d/unfiltered/hand_0_camA.csv`).
Tracking and smoothing are no longer part of prediction; call the stages below when you
need them.

## Any stage, directly

Each subcommand is a function that takes its flags as a list:

```python
from animalposetracker.analysis.commands.pose2d import run as pose2d
from animalposetracker.analysis.commands.filter import run as filters
from animalposetracker.analysis.commands.pose3d import run as pose3d
from animalposetracker.analysis.pose3d.angles_cli import run as angles
from animalposetracker.analysis.commands.render import run as render

pose2d(["--config", "configs/engine.yaml", "--clips", "hand_0", "--render-2d"])
filters("2d", ["--config", "configs/engine.yaml", "--method", "savgol", "--window", "5"])
pose3d(["--config", "configs/engine.yaml", "--render-3d"])   # smoothed input follows common.filtered_2d
angles(["--config", "configs/engine.yaml"])
render("3d", ["--config", "configs/engine.yaml", "--clips", "hand_0"])
```

## Triangulating in memory

For a one-off check that does not need the project layout:

```python
from animalposetracker.inference.workflows import triangulate_multiview_predictions

result = triangulate_multiview_predictions(
    predictions_by_camera={"left": left_records, "right": right_records},
    cameras={"left": left_calibration, "right": right_calibration},
)
```

This is the function the `pose3d` command wraps; it takes already-loaded records and
calibrations rather than paths.
