# Public API map

Where each capability lives, for people driving the toolbox from Python rather than the CLI.
Every name below exists in the installed package; the signatures are the ones the CLI calls.

## Project API

`animalposetracker.project.api.AnimalPoseTrackerProject` is the entry point:

```python
from animalposetracker.project.api import AnimalPoseTrackerProject

project = AnimalPoseTrackerProject()
project.load_project_config("projects/demo-me-AnimalRTPose-N-demo/project.yaml")
```

| Call | Does |
|---|---|
| `create_model_only_project()` | create a model-only project (`analysis: false`, no `configs/analysis.yaml` or `cameras.yaml`) |
| `create_analysis_project()` | create an analysis project (`analysis: true`, with `sources/`, `analysis/`, `configs/analysis.yaml`, and `configs/cameras.yaml`) |
| `create_from_public_dataset(name)` | create a model-only project from a packaged benchmark descriptor |
| `load_project_config(path)` | read `project.yaml` and its `configs/` companions |
| `train()` | launch a training subprocess configured by `configs/engine.yaml` (wait via `project.process.wait()`) |
| `evaluate()` | launch validation on the configured split, writing `engine/val/metrics.json` |
| `predict(source=None, split=None)` | launch image/split prediction, returning `engine/predict/` |
| `resume(resume_path)` | launch training resumed from `resume_path` (or `engine/train/weights/last.pt` if empty) |
| `export(format=None)` | launch export of the current checkpoint |
| `triangulate(predictions_by_camera, cameras, identity_map=None, source_by_camera=None)` | run multi-view 3D triangulation in memory |
| `enable_analysis()` | add `analysis: true`, `configs/analysis.yaml`, `configs/cameras.yaml`, and `sources/`/`analysis/` to an existing custom project |
| `get_runtime_value(...)` / `set_runtime_value(...)` | read or set one runtime key |
| `request_training_stop()` | ask a running training subprocess to save and stop safely |

`train()`, `evaluate()`, `predict()`, `resume()`, and `export()` spawn worker subprocesses (`project.process`); set durable options in
`configs/engine.yaml` (or use the CLI) before launching.

## Tracking API

`animalposetracker.inference.tracking` and `animalposetracker.inference.workflows`:

| Name | Does |
|---|---|
| `create_tracker(config=None, **overrides)` | build one of the six trackers |
| `ALGORITHMS` | the names `--tracker` accepts (`bytetrack`, `botsort`, `ocsort`, `deepocsort`, `fasttrack`, `tracktrack`) |
| `TrackerConfig` | per-tracker settings (`track_buffer`, `match_thresh`, …) |
| `track_frame_predictions(detections, tracker, frame_index, frame=None, class_names=None)` | run one frame through a tracker (`animalposetracker.inference.workflows`), returning detections with `track_id` |

`create_tracker("bytetrack")` and `create_tracker({"algorithm": "ocsort", "track_buffer": 45})`
both work; keyword overrides win over the mapping.

## Post-processing API

`animalposetracker.postprocessing`:

| Name | Does |
|---|---|
| `decode_pose_outputs(...)` | deployment decoder; validation and inference share `simcc_argmax` for the SimCC argmax step |
| `table_filter.filter_table(input_path, output_path, method="savgol", window=5, polyorder=2)` | temporally smooth a 2D or 3D CSV keypoint table |
| `prediction_table.read_prediction_table(path)` | read a `pose2d` CSV table into per-frame record dicts |

`decode_pose_outputs` is the contract that keeps metrics honest: a number produced by a
separate decoder no longer describes what ships.

## Pose3d API

`animalposetracker.analysis.pose3d`:

| Name | Does |
|---|---|
| `CameraCalibration` / `CameraRig` | one camera, or the whole rig; `CameraCalibration.from_mapping(...)` reads a calibration mapping |
| `load_camera_rig(path)` | read `configs/cameras.yaml` |
| `associate_instances(...)` | match instances across cameras (`index` or `epipolar`) |
| `triangulate_keypoints(...)` | triangulate one frame, one keypoint set |
| `triangulate_groups(groups, cameras, ...)` | batched triangulation called by `pose3d` |
| `triangulate_sequence(...)` | triangulate an entire sequence |
| `reconstruct_project(project_dir, ...)` | scan 2D CSV tables → triangulate → write 3D CSV and report |

## Inference API

`animalposetracker.inference`:

| Name | Does |
|---|---|
| `InferenceEngine(config=..., weights_path=...)` | load an exported artifact and its sidecar |
| `StreamInferencePipeline` | the camera/video loop behind `infer` and `animalpose-inferencer` |
| `DetectorProvider` / `DetectorBox` | protocol and box type for two-stage SimCC inference |
| `detector_adapter.OnnxDetectorAdapter` | adapt an ONNX detector to `DetectorProvider` |
| `session.build_inference_session(...)` | assemble engine, schema, and input/output configs |

The inferencer has no dependency on the training stack: an artifact plus this module runs on a
machine without PyTorch.

## Export API

`animalposetracker.engine.commands.export` and `animalposetracker.engine.export`:

| Name | Does |
|---|---|
| `engine.commands.export.run(argv)` | CLI entry point for exporting a `.pt` checkpoint to any target format |
| `engine.export.export_with_backend(export_format, *, onnx_path, torchscript_path, adapter, dummy, output_path, metadata, values, context)` | low-level backend converter invoked by `export.run` |

Formats load lazily, so the import cost is paid only for the format you use. The format list is
the [deployment matrix](DeploymentFormats.md).
