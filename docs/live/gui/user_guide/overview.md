# Inferencer overview

The window has one job: take an artifact and a source, and keep them running while writing what
it sees.

## Select config and weights

The configuration file describes the classes and keypoints — either a project YAML
(`classes_name` / `keypoint_names` / `skeleton`) or a dataset YAML (`names` / `kpt_shape` /
`skeleton`). The counts are not labels only: they tell the decoder how the output tensor is laid
out, so a configuration that disagrees with the artifact decodes nonsense.

The weights are the exported artifact. The window reads its sidecar and reports a mismatch before
the run starts.

## Engine and device

The engine follows the artifact's format; the device list comes from the runtime. A CPU-only
runtime shows one device, a CUDA build shows the GPUs, OpenVINO shows CPU/GPU/NPU.

Precision is a property of the artifact: exporting FP32 and passing `--bits INT8` (or picking `INT8` in **Model Bits**) does not
quantize the model, and the window will not pretend it does.

## Start and tune

| Control | What it changes |
|---|---|
| **Mode: One-stage / Two-stage** | switches between one-stage inference and two-stage detector + SimCC inference |
| **Poser Conf** / **Detector Conf** | drops detections below the confidence threshold |
| **NMS IoU** | overlap threshold for one-stage non-maximum suppression |
| **Track** / **ReID** | enables multi-object tracking and optional ONNX ReID |
| visualization toggles | boxes, keypoints, skeleton, class labels, background mode, and timing overlays |

## Outputs

| Path | Contents |
|---|---|
| `engine/inference/records.json` | JSON-lines (`{"frame": ..., "predictions": [...]}` per line), with `track_id` when tracking is enabled |
| `engine/inference/output.avi` | the rendered video, when **Save Video** is checked |

There is no switch for the records: they are always written when frames run. The records file can be replayed with
another tracker later through `animalposetracker.inference.workflows.track_frame_predictions` without re-running the network.

## Where to go next

- [Device and precision](device_config.md)
- [Inference engines](backends/engine_support.md)
- [Records format](misc/records_format.md)
