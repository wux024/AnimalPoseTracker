# CoreML backend

- **Artifact**: `.mlpackage` or `.mlmodel` (sidecar `<stem>.mlpackage.json` written next to the bundle)
- **Install**: `pip install -e ".[export-coreml]"` (`coremltools>=8.0`, macOS)

## Usage

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format coreml --bits FP16
animalpose-cli infer --poser-weights engine/export/best.mlpackage --source video.mp4
```

## Behavior and limits

- **Input contract**: `animalpose-cli export --format coreml` exports a `ct.TensorType` (`multiArrayType`, NCHW float32) model. At load time, the backend inspects the protobuf input specification with `HasField("imageType")` and `HasField("multiArrayType")`: `TensorType` models receive NCHW float tensors, while external `ImageType` CoreML models automatically receive `PIL.Image` inputs.
- **Compute units**: the backend calls `ct.models.MLModel(path)` without overriding `compute_units`, so CoreML selects compute units automatically using its default policy.
- **Platform**: CoreML execution is supported on macOS only.
- **Precision**: precision (`fp32` or `fp16`) is determined at export time; `--bits` is ignored at inference time.
