# Device configuration

Device selection depends on the chosen runtime engine and available hardware.

## Supported devices by runtime

| Device class | Typical runtime |
|---|---|
| CPU (`Intel CPU`, `AMD CPU`, `ARM CPU`, `CPU`) | ONNX Runtime, OpenVINO (Intel), OpenCV DNN |
| NVIDIA GPU (`NVIDIA GPU`, `NVIDIA GPU TensorRT`) | ONNX Runtime (`onnx-gpu`), TensorRT (`tensorrt` + `cuda-python`) |
| Intel GPU / Intel NPU | OpenVINO, ONNX Runtime (DirectML/OpenVINO EP), OpenCV DNN |
| AMD GPU | ONNX Runtime (ROCm/MIGraphX EP on Linux builds) |
| Apple Silicon (`Metal`) | CoreML (macOS), ONNX Runtime (CoreML EP) |
| Ascend NPU | CANN (`ais_bench`), ONNX Runtime (CANN EP) |

On the CLI, `--device` also accepts lowercase aliases `auto`, `cpu`, `cuda`, `cuda:0`, and `gpu`, mapping them to the matching backend table keys.

## GUI device list

The GUI populates the device dropdown by probing host hardware (plus `import tensorrt` when selecting TensorRT). It does not probe which ONNX Runtime execution providers are installed inside the Python package.

## Fallback and precision behavior

- **ONNX Runtime**: every device entry in `ENGINEtoBackend["ONNX"]` appends `CPUExecutionProvider` as a fallback. If the requested GPU provider is unavailable (for example, `onnxruntime` CPU-only is installed while `NVIDIA GPU` is selected), execution silently falls back to CPU. Check the startup message `ONNX session successfully initialized with provider: ...` to verify the active provider.
- **OpenCV DNN**: when OpenVINO targets are unavailable for `Intel GPU`, OpenCV falls back to `DNN_BACKEND_OPENCV` with OpenCL (`FP16` when `--bits FP16`, else standard OpenCL).
- **Precision (`--bits` / `Model Bits`)**: runtime precision is determined by the exported artifact itself. Only OpenCV OpenCL inspects `FP16`; ONNX, OpenVINO, TensorRT, CoreML, and CANN ignore `--bits` at inference time.
