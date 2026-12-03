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
project.create_new_project()
project.enable_pose3d()
```

`create_new_project` writes `configs/dataset.yaml` and `configs/runtime.yaml`;
`enable_pose3d` adds the multi-camera configuration and an empty `configs/cameras.yaml`.

## Training and validating

```python
project.train()       # blocks; writes results/train/
project.evaluate()    # writes results/val/metrics.json
project.resume("results/train/weights/last.pt")
```

These shell out to the same engine the CLI drives, so the console output and the files
under `results/` are identical.

## Predicting

```python
output = project.predict(inference_source="sources/videos")
```

Returns `results/pose2d`, holding one table per clip and camera (`hand_0_camA-2d-unfiltered.csv`).
Tracking and smoothing are no longer part of prediction; call the stages below when you
need them.

## Any stage, directly

Each subcommand is a function that takes its flags as a list:

```python
from animalposetracker.prediction.cli import run as pose2d
from animalposetracker.postprocessing.filter_cli import run as filters
from animalposetracker.pose3d.cli import run as pose3d
from animalposetracker.pose3d.angles_cli import run as angles
from animalposetracker.pose3d.render_cli import run as render

pose2d(["--config", "configs/runtime.yaml", "--clips", "hand_0", "--render-2d"])
filters("2d", ["--config", "configs/runtime.yaml", "--method", "savgol", "--window", "5"])
pose3d(["--config", "configs/runtime.yaml", "--filtered", "--render-3d"])
angles(["--config", "configs/runtime.yaml"])
render("3d", ["--config", "configs/runtime.yaml", "--clips", "hand_0"])
```

## Triangulating in memory

For a one-off check that does not need the project layout:

```python
from animalposetracker.postprocessing.workflows import triangulate_multiview_predictions

result = triangulate_multiview_predictions(
    predictions_by_camera={"left": left_records, "right": right_records},
    cameras={"left": left_calibration, "right": right_calibration},
)
```

This is the function the `pose3d` command wraps; it takes already-loaded records and
calibrations rather than paths.
