# TensorRT backend

- **Artifact**: serialized TensorRT plan `.engine` (or `.onnx` built into a plan at load time)
- **Install**: TensorRT Python API, CUDA runtime, and `cuda-python` (installed separately from NVIDIA / PyPI)

## Usage

Pre-built TensorRT plan (recommended for fast startup):

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format engine --bits FP16 --workspace 4
animalpose-cli infer --poser-weights engine/export/best.engine --source video.mp4
```

You can also pass an `.onnx` file with `--engine tensorrt`; the backend compiles a TensorRT engine in memory during initialization.

## Behavior and limits

- **Hardware and version coupling**: `.engine` plans are tied to the GPU architecture, CUDA version, and TensorRT major/minor version used to build them. Rebuild plans when moving to another GPU generation.
- **Dependencies**: requires both `tensorrt` and `cuda-python` (`from cuda import cuda, cudart`).
- **Precision**: precision is baked into the `.engine` file during export; `--bits` is ignored when loading an existing plan.
