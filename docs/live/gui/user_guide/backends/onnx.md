# ONNX Runtime backend

- **Artifact**: `.onnx` (optional `<stem>.onnx.json` sidecar)
- **Install**: `pip install -e ".[onnx-cpu]"` or `pip install -e ".[onnx-gpu]"` (do not install both in the same environment)

## Usage

ONNX Runtime is the default backend for `.onnx` files:

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source video.mp4 --device "NVIDIA GPU"
```

Pass `--engine openvino`, `--engine tensorrt`, or `--engine opencv` to run the same `.onnx` file on another runtime.

## Behavior and limits

- **Provider fallback**: every device mapping in `ENGINEtoBackend["ONNX"]` appends `CPUExecutionProvider`. If a requested GPU provider (such as `CUDAExecutionProvider`) is absent in your build, ONNX Runtime silently falls back to CPU.
- **Active provider log**: startup prints `ONNX session successfully initialized with provider: <provider>`. Check this line to confirm GPU execution.
- **Dynamic shapes**: `infer` sends batch size `1` and resolves dynamic spatial axes from the sidecar `input_size` or `--imgsz`.
- **Precision**: `--bits` does not modify or re-quantize the ONNX graph at runtime; export quantized models with `animalpose-cli export --bits INT8` (or `FP16`).
