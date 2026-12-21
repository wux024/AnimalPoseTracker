# Export format matrix

Convert a trained `.pt` checkpoint into a deployment artifact, verify its sidecar metadata, and smoke-test it in `animalpose-cli infer`.

## Conversion paths

- **From ONNX**: OpenVINO, TensorRT (`engine`), TensorFlow (`saved_model`, `pb`, `tflite`, `edgetpu`, `tfjs`), MNN, and RKNN.
- **Direct from PyTorch**: TorchScript, CoreML, PaddlePaddle, and IMX500.
- **From TorchScript**: NCNN (via `pnnx`).

## Steps

### 1. Export ONNX

Install the `export` extra (`pip install -e ".[export]"`):

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt \
    --format onnx --bits FP32 --opset 17 --dynamic
```

This writes `engine/export/best.onnx` and `engine/export/best.onnx.json`. Use `--no-simplify` to skip `onnxsim` if a custom op fails simplification.

### 2. Inspect sidecar metadata

Directory-based targets (`openvino`, `saved_model`, `tfjs`, `paddle`, `ncnn`, `imx`, `rknn`) write `metadata.json` inside the exported directory; single-file targets and CoreML `.mlpackage` write `<artifact>.json` next to the artifact. Fields include:

- `head`, `input_size`, `input_layout` (`NCHW`), `input_dtype`, `color_order` (`RGB`), `kpt_shape`, `outputs`.
- For `SimCCHead`: `pixel_mean`, `pixel_std`, `bbox_padding`, `simcc_split_ratio`.
- For quantized exports: `quantization` and `calibration_images` (where calibration applies).

### 3. Export target-specific formats

Install the required extra or vendor toolchain first:

```bash
# OpenVINO (requires .[export-openvino])
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format openvino --bits FP16

# TensorRT (requires NVIDIA GPU + TensorRT + cuda-python)
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format engine --bits INT8 --workspace 4

# TFLite (requires .[export-tensorflow])
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format tflite --bits FP16
```

If a required dependency is missing, `export` fails with an error naming the package or executable to install.

### 4. Select precision with `--bits`

`--bits` accepts `FP32`, `FP16`, or `INT8` (stored as `export.bits` in `configs/engine.yaml`). Each format declares the precisions it supports, and unsupported `(format, bits)` pairs fail with an explicit `ValueError`:

- **ONNX / OpenVINO / TensorRT**: `fp32`, `fp16`, `int8` (calibrates on up to 200 training images for `int8`).
- **TFLite**: `fp32`, `fp16`, `int8` (calibrates on up to 100 `val`/`test` images).
- **Edge TPU / IMX500**: `fp32`, `int8` (calibrates on up to 100 `val`/`test` images).
- **MNN**: `fp32`, `fp16`, `int8` (weight-only 8-bit quantization).
- **CoreML / TF.js / NCNN**: `fp32`, `fp16`.
- **TorchScript / SavedModel / PB / PaddlePaddle / RKNN**: `fp32`.

### 5. Verify with `infer`

Run the exported artifact on a short clip and compare detections and keypoints against PyTorch `predict`:

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source path/to/video.mp4 --max-frames 30 --output check.mp4
```

See [Deployment formats](../../recipes/DeploymentFormats.md) for the complete format and extra table.
