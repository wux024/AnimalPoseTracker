# Inferencer overview

## Load a model and configuration

1. Open `animalpose-inferencer`.
2. Select a configuration YAML containing `names`, `kpt_shape`, and `skeleton` (use `configs/dataset.yaml` or a custom inference YAML; current `project.yaml` files omit those fields).
3. Select an exported artifact (`.onnx`, `.engine`, `.mlpackage`, OpenVINO `.xml`, or CANN `.om`). If sidecar metadata is present next to the artifact, `input_size` and output schema are loaded automatically; if `kpt_shape` differs from the config YAML, a warning is logged and the config file takes precedence.

## Select engine, device, and precision

- **Engine**: selectable runtimes compatible with the artifact suffix (for example, `.onnx` allows ONNX, OpenVINO, TensorRT, and OpenCV).
- **Device**: populated by probing host hardware (`nvidia-smi`, OS GPU/NPU info, `/dev/accel/accel0`, `npu-smi`, macOS), and checking `import tensorrt` for TensorRT.
- **Model Bits**: always displays `FP32`, `FP16`, and `INT8`. Note that `Model Bits` does not quantize weights at runtime; only OpenCV OpenCL checks `FP16`, while other runtimes execute whatever precision was compiled into the artifact.

## Select input source and run

Choose either a local camera index (enumerated via `PyCameraList` on Windows, `/dev/video*` on Linux, or index probing on macOS) or a video file. For RTSP/HTTP stream URLs, use `animalpose-cli infer --source <url>`.

Adjust visualization toggles (`show_bbox`, `show_keypoints`, `show_skeletons`, line width, radius, thresholds) and click start. When recording is enabled, outputs are written relative to the current working directory to:

- `engine/inference/records.json` (JSON Lines format)
- `engine/inference/output.avi`
