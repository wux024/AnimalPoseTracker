# ONNX engine

Runs `.onnx` artifacts through ONNX Runtime.

## Artifact

| Property | Value |
|---|---|
| Format | `.onnx` |
| Install | `pip install -e ".[onnx-cpu]"` (`onnxruntime`) or `pip install -e ".[onnx-gpu]"` (`onnxruntime-gpu`) |
| Devices | CPU, CUDA GPU, TensorRT EP, Intel/AMD GPU, Metal, Ascend NPU (provider-dependent) |

## When to use it

Pick this engine when deploying broadly across CPUs or GPUs with an `.onnx` artifact. The engine is implied by the artifact's extension;
`--engine onnx` overrides the choice when a format has several runtimes.

## Limits

- providers are filtered from `onnxruntime.get_available_providers()` for the selected device (e.g., `CPUExecutionProvider`, `CUDAExecutionProvider`, `TensorrtExecutionProvider`)
- dynamic shapes follow the exported axes
- INT8 requires a quantized artifact, not just the runtime

## Checks

```bash
animalpose-cli infer --config infer.yaml
```

The first frames report the engine and device in use; a mismatch between the artifact
and the runtime fails there rather than mid-stream.
