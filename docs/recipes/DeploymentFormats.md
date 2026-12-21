# Export formats and the inference runtime

`animalpose-cli export` converts `.pt` checkpoints into 15 deployment formats. Every export writes sidecar metadata (`.json` next to single-file artifacts and `.mlpackage`, or `metadata.json` inside directory-based exports).

## Format matrix

| Format (`--format`) | Output | Precisions (`--bits`) | Extra or toolchain | Conversion origin |
|---|---|---|---|---|
| `torchscript` | `<stem>.torchscript` | `fp32` | `.[training]` | PyTorch |
| `onnx` | `<stem>.onnx` | `fp32`, `fp16`, `int8` | `.[export]` (add `onnxruntime` for INT8) | PyTorch |
| `openvino` | `<stem>_openvino_model/` | `fp32`, `fp16`, `int8` | `.[export-openvino]` (add `nncf` for INT8) | ONNX |
| `engine` (TensorRT) | `<stem>.engine` | `fp32`, `fp16`, `int8` | TensorRT + `cuda-python` (vendor) | ONNX |
| `coreml` | `<stem>.mlpackage` | `fp32`, `fp16` | `.[export-coreml]` (macOS) | PyTorch |
| `saved_model` | `<stem>_saved_model/` | `fp32` | `.[export-tensorflow]` | ONNX |
| `pb` | `<stem>.pb` | `fp32` | `.[export-tensorflow]` | ONNX |
| `tflite` | `<stem>.tflite` | `fp32`, `fp16`, `int8` | `.[export-tensorflow]` (`onnx2tf`) | ONNX |
| `edgetpu` | `<stem>_edgetpu.tflite` | `fp32`, `int8` | `.[export-tensorflow]` + Edge TPU compiler | ONNX |
| `tfjs` | `<stem>_web_model/` | `fp32`, `fp16` | `.[export-tensorflow]` | ONNX |
| `paddle` | `<stem>_paddle_model/` | `fp32` | `.[export-paddle]` | PyTorch |
| `mnn` | `<stem>.mnn` | `fp32`, `fp16`, `int8` | `.[export-mnn]` | ONNX |
| `ncnn` | `<stem>_ncnn_model/` | `fp32`, `fp16` | `.[export-ncnn]` + `pnnx` on `PATH` | TorchScript |
| `imx` | `<stem>_imx_model/` | `fp32`, `int8` | Sony IMX500 toolchain | PyTorch |
| `rknn` | `<stem>_rknn_model/` | `fp32` | Rockchip RKNN toolkit (`--rknn-target`) | ONNX |

Note: the `predict-triton` extra installs `tritonclient[http,grpc]` for external client scripts; AnimalPoseTracker does not include a built-in Triton inference runner.

## Example commands

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx --bits FP32 --dynamic --opset 17

animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format engine --bits INT8 --workspace 4
```

## Precision and INT8 calibration

Unsupported `(format, bits)` combinations are rejected with a `ValueError`. Calibration data for `int8` depends on the target exporter:

- **ONNX, OpenVINO, TensorRT**: up to 200 training images.
- **TFLite, Edge TPU, IMX500**: up to 100 validation/test images.
- **MNN**: weight-only 8-bit quantization (no calibration images required).

## Sidecar metadata contract

Every export sidecar records `format`, `model_type`, `model_scale`, `head`, `input_size`, `dynamic`, `input_name`, `input_layout` (`NCHW`), `input_dtype`, `color_order` (`RGB`), `kpt_shape`, and `outputs`. `SimCCHead` exports additionally store `simcc_split_ratio`, `bbox_padding`, `pixel_mean`, and `pixel_std`.
