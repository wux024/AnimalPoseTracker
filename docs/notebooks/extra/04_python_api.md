# Python API

Call project management and offline analysis functions directly from Python scripts.

## Load an existing project

```python
from animalposetracker.project.api import AnimalPoseTrackerProject

project = AnimalPoseTrackerProject()
project.load_project_config("projects/demo-user-AnimalRTPose-N-20261203/project.yaml")
project.print_project_info()
print(project.local_path)
```

## Create a new project

Pass project metadata and keypoint definitions explicitly:

```python
project = AnimalPoseTrackerProject(
    project_name="mice",
    worker="user",
    model_type="AnimalRTPose",
    model_scale="N",
    keypoints=12,
    classes=1,
    classes_name=["mouse"],
    workspace="projects",
)
project.create_analysis_project()  # or project.create_model_only_project()
```

An existing custom model-only project can enable analysis later via `project.enable_analysis()`.

## Run training, evaluation, and prediction

These methods spawn subprocesses; wait for completion via `project.process.wait()`:

```python
project.train()
project.process.wait()

project.evaluate()
project.process.wait()

project.resume("engine/train/weights/last.pt")  # resolved relative to project_path
project.process.wait()

project.predict(split="test")
project.process.wait()
```

## Run offline analysis commands

Each CLI command module exposes a `run()` function accepting an argument list. Use paths anchored to `project.project_path` if your script runs outside the project folder:

```python
from animalposetracker.analysis.commands import pose2d, filter as filtering, pose3d, render
from animalposetracker.analysis.pose3d import angles_cli

analysis_cfg = str(project.project_path / "configs" / "analysis.yaml")
pose2d.run(["--config", analysis_cfg])
filtering.run("2d", ["--config", analysis_cfg])
pose3d.run(["--config", analysis_cfg])
filtering.run("3d", ["--config", analysis_cfg])
angles_cli.run(["--config", analysis_cfg])
render.run("3d", ["--config", analysis_cfg])
```

## Direct in-memory triangulation

`project.triangulate()` wraps `animalposetracker.analysis.pose3d.bridge.triangulate_multiview_predictions` and operates on JSON record files or frame-record lists (not CSV paths):

```python
from animalposetracker.analysis.pose3d.bridge import triangulate_multiview_predictions

results_3d = triangulate_multiview_predictions(
    predictions_by_camera={
        "camA": cam_a_records,
        "camB": cam_b_records,
    },
    cameras=camera_rig_dict,
)
```

For CSV tables produced by `pose2d`, use `animalposetracker.analysis.pose3d.reconstruct_project`. Full symbol index: [Public API map](../../recipes/HelperFunctions.md).
