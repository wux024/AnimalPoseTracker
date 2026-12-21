# Public API map

Primary Python entry points exposed by the installed `animalposetracker` package.

## Project API

`animalposetracker.project.api.AnimalPoseTrackerProject`:

```python
from animalposetracker.project.api import AnimalPoseTrackerProject

project = AnimalPoseTrackerProject()
project.load_project_config("projects/demo-me-AnimalRTPose-N-demo/project.yaml")
```

| Method | Behavior |
|---|---|
| `create_model_only_project()` | Creates a model-only project (`analysis: false`, no `analysis.yaml` or `cameras.yaml`) |
| `create_analysis_project()` | Creates an analysis project (`analysis: true`, with `sources/`, `analysis/`, `configs/analysis.yaml`, and `configs/cameras.yaml`) |
| `create_from_public_dataset(name)` | Creates a model-only project from a packaged benchmark descriptor |
| `load_project_config(path)` | Loads `project.yaml` and companion files in `configs/` |
| `train()` | Spawns a training subprocess using `configs/engine.yaml` (wait with `project.process.wait()`) |
| `evaluate()` | Spawns validation, writing `engine/val/metrics.json` |
| `predict(source=None, split=None)` | Spawns image/split prediction, returning `engine/predict/` |
| `resume(resume_path)` | Spawns resumed training; pass `""` for `engine/train/weights/last.pt` (relative paths resolve against `project_path`) |
| `export(format=None)` | Spawns export writing artifacts to `engine/export/` |
| `triangulate(predictions_by_camera, cameras, identity_map=None, source_by_camera=None)` | Runs multi-view 3D triangulation on JSON record paths or frame-record lists |
| `enable_analysis()` | Enables `analysis: true` and creates `configs/analysis.yaml`, `configs/cameras.yaml`, `sources/`, and `analysis/` |
| `get_runtime_value(path)` / `set_runtime_value(path, value)` | Reads or updates a dotted runtime key |
| `request_training_stop()` | Signals a running training subprocess to save and exit cleanly |

`train()`, `evaluate()`, `predict()`, `resume()`, and `export()` execute asynchronously via `project.process`.

## Tracking API

`animalposetracker.inference.tracking` and `animalposetracker.inference.workflows`:

| Import | Behavior |
|---|---|
| `tracking.create_tracker(config=None, **overrides)` | Constructs one of the six trackers |
| `tracking.ALGORITHMS` | Tuple of valid `--tracker` names |
| `tracking.TrackerConfig` | Configuration dataclass (`track_buffer`, `match_thresh`, etc.) |
| `workflows.track_frame_predictions(detections, tracker, frame_index, frame=None, class_names=None)` | Runs one frame of detection dicts through a tracker and attaches `track_id` |

Both `create_tracker("bytetrack")` and `create_tracker({"algorithm": "ocsort", "track_buffer": 45})` are supported.

## Post-processing API

Submodules under `animalposetracker.postprocessing` (import submodules directly):

| Import | Behavior |
|---|---|
| `animalposetracker.postprocessing.output_decoders.decode_pose_outputs` | NumPy deployment decoder used by torch-free live inference |
| `animalposetracker.postprocessing.simcc_decode.simcc_argmax` | PyTorch SimCC argmax decoder shared by `AnimalViTPose` validation and offline prediction |
| `animalposetracker.postprocessing.table_filter.filter_table` | Temporally smooths a 2D or 3D CSV keypoint table (`method="savgol"`, `window=5`, `polyorder=2`) |
| `animalposetracker.postprocessing.prediction_table.read_prediction_table` | Loads a `pose2d` CSV table into per-frame record dicts |

## Pose3D API

`animalposetracker.analysis.pose3d`:

| Name | Behavior |
|---|---|
| `CameraCalibration` / `CameraRig` | Camera model and rig containers (`CameraCalibration.from_mapping(...)`) |
| `load_camera_rig(path)` | Loads `configs/cameras.yaml` |
| `associate_instances(...)` | Matches detections across views (`index` or `epipolar`) |
| `triangulate_keypoints(...)` | Triangulates one keypoint set for one frame |
| `triangulate_groups(groups, cameras, ...)` | Batched triangulation used by `pose3d` |
| `triangulate_sequence(...)` | Triangulates a full sequence |
| `reconstruct_project(project_dir, ...)` | Scans 2D CSV tables, triangulates, writes 3D CSV and report, and returns `report` |

## Inference API

Torch-free deployment API (import submodules directly for `detector_adapter` and `session`):

| Import | Behavior |
|---|---|
| `animalposetracker.inference.InferenceEngine` | Loads an exported artifact and sidecar metadata |
| `animalposetracker.inference.StreamInferencePipeline` | Stream loop used by `infer` and `animalpose-inferencer` |
| `animalposetracker.inference.DetectorProvider` / `DetectorBox` | Protocol and box type for two-stage SimCC inference |
| `animalposetracker.inference.detector_adapter.OnnxDetectorAdapter` | Adapts an ONNX NMS-free detector to `DetectorProvider` |
| `animalposetracker.inference.session.build_inference_session` | Builds engine, schema, and input/output configs |

## Export API

- `animalposetracker.engine.commands.export.run(argv)`: CLI entry point for exporting a `.pt` checkpoint.
- `animalposetracker.engine.export.export_with_backend(export_format, *, onnx_path, torchscript_path, adapter, dummy, output_path, metadata, values, context)`: backend converter invoked by `export.run`.

Backend libraries are imported lazily inside each exporter. See [Export formats and the inference runtime](DeploymentFormats.md).
