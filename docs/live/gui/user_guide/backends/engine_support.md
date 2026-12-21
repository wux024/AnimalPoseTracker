# Inference engine support

Six runtime backends share the `InferenceEngine` interface. Select one explicitly with `--engine <name>` on the CLI or via the Engine dropdown in `animalpose-inferencer`.

| Engine | Artifacts accepted | Installation | Notes |
|---|---|---|---|
| [ONNX Runtime](onnx.md) | `.onnx` | `.[onnx-cpu]` or `.[onnx-gpu]` | Default cross-platform runtime; falls back to `CPUExecutionProvider` if requested EP is absent |
| [OpenVINO](openvino.md) | `.xml` (+ `.bin`), `.onnx` | `.[export-openvino]` | Pass the `.xml` file inside `<stem>_openvino_model/`; Intel CPU/GPU/NPU target mapping |
| [TensorRT](tensorrt.md) | `.engine`, `.onnx` | TensorRT + `cuda-python` (vendor) | Compiles `.onnx` plans on the fly when given `.onnx`; NVIDIA GPUs only |
| [CoreML](coreml.md) | `.mlpackage`, `.mlmodel` | `.[export-coreml]` | macOS only; handles both `TensorType` and `ImageType` inputs |
| CANN | `.om` | `ais_bench` + Ascend CANN toolkit | Ascend NPU; `.om` auto-selects `--engine cann` |
| OpenCV DNN | `.onnx`, `.xml`+`.bin`, `.om` | Core `opencv-contrib-python` | No `onnxruntime` needed when sidecar metadata or `--imgsz` provides input size |

## Choosing a backend

- **Cross-platform default**: ONNX Runtime (`onnx-cpu` or `onnx-gpu`).
- **Intel CPU, integrated GPU, or NPU**: OpenVINO.
- **NVIDIA discrete GPU or Jetson**: TensorRT (`.engine` exported for the target GPU).
- **macOS (Apple Silicon / Intel Mac)**: CoreML.
- **Huawei Ascend NPU**: CANN (`.om`).
- **Minimal dependencies**: OpenCV DNN with an explicit `--imgsz` or exported sidecar JSON.

## Related docs

- [Installing AnimalPoseTracker](../../../../installation.md) for the full extras table.
- [Device configuration](../device_config.md) for device aliases, hardware probing, and fallback behavior.
