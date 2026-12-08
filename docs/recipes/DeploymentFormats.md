# Export formats and the inference runtime

`AnimalPoseTrackerProject.predict()` (and `animalpose-cli predict`) is a dataset- and image-oriented pose workflow. With `--split` (`train`, `val`, or `test`; `project.predict()` defaults to `test`), it reads the split from `configs/dataset.yaml`; with `--source`, it accepts local image files, directories, or globs. AnimalRTPose predicts detections on each full image. AnimalViTPose uses each instance box from the selected split's COCO annotations, performs the same padded top-down crop and normalization as training, and maps SimCC points back to the source image, writing `engine/predict/coco.json` and rendered images in `engine/predict/images/`.

Project videos belong to `animalpose-cli pose2d` (in `--analysis` projects), which scans `sources/videos/` and writes wide CSV tables to `analysis/pose2d/unfiltered/<clip>_<cam>.csv`. Neither `predict` nor `pose2d` opens camera indices or RTSP/HTTP streams — those belong to the live inference runtime (`animalpose-cli infer` and `animalpose-inferencer`).

For `AnimalViTPose` video prediction in `pose2d`, supply a YOLO detector via `--detector-weights` on the CLI, or pass an `InstanceBoxProvider` (`boxes_for_image(image, image_path)`) / `DetectorBoxProvider` (adapting a callable or an object with `predict_boxes(image)`) to `animalposetracker.analysis.commands.pose2d.run(argv, box_provider=...)` in Python. The project never trains or loads a detector automatically.

## Artifact formats

`AnimalPoseTrackerProject.export()` and `animalpose-cli export` convert a native `.pt` checkpoint into a deployment artifact. `.pt` is the native checkpoint format and the only format `pose2d` and `predict` accept; the exported artifacts below target deployment runtimes (with `animalpose-cli infer` and `animalpose-inferencer` directly supporting ONNX, OpenVINO, TensorRT, CoreML, CANN, and OpenCV DNN without PyTorch).

| Format | Export target | Local `infer` engine | Runtime / converter requirement |
|---|---|---|---|
| PyTorch checkpoint | Native `.pt` | No — offline `predict`/`pose2d` only | `.[training]` |
| TorchScript | `torchscript` | External / PyTorch | PyTorch |
| ONNX | `onnx` | Yes (`onnx`, `opencv`) | `onnxruntime` / `onnxruntime-gpu`; export uses `.[export]` |
| OpenVINO | `openvino` | Yes (`openvino`, `opencv` on Intel) | `openvino>=2024.0.0` (`export-openvino`) |
| TensorRT | `engine` | Yes (`tensorrt`) | TensorRT Python API, CUDA, and a CUDA device |
| CoreML | `coreml` | Yes (`coreml`) | `coremltools>=8.0` (`export-coreml`); macOS / Apple Silicon |
| TensorFlow SavedModel | `saved_model` | External TF runtime | `tensorflow`, `onnx2tf` (`export-tensorflow`) |
| TensorFlow GraphDef | `pb` | External TF runtime | `tensorflow`, `onnx2tf` (`export-tensorflow`) |
| TensorFlow Lite | `tflite` | External TFLite runtime | `tensorflow` or `tflite-runtime` |
| TensorFlow Edge TPU | `edgetpu` | External Coral runtime | TFLite plus Coral compiler/runtime and compatible Edge TPU hardware |
| TensorFlow.js | `tfjs` | Browser only | `tensorflowjs` (`export-tensorflow`) |
| PaddlePaddle | `paddle` | External Paddle runtime | `paddlepaddle`, `x2paddle` (`export-paddle`) |
| MNN | `mnn` | External MNN runtime | `MNN>=2.9.6` (`export-mnn`) |
| NCNN | `ncnn` | External NCNN runtime | NCNN Python bindings and PNNX executable (`export-ncnn`) |
| Sony IMX500 | `imx` | ONNX graph (`onnx`) / IMX500 target | Linux, Model Compression Toolkit, Edge MDT target package, IMX500 converter |
| Rockchip NPU | `rknn` | External RKNN runtime | RKNN Toolkit 2 for export; `rknn-toolkit-lite2` on supported Rockchip hardware |
| Huawei Ascend CANN | `.om` (vendor ATC) | Yes (`cann`, `opencv`) | Ascend CANN toolkit (`ais_bench`) on ARM Linux |
| NVIDIA Triton | Remote model URL | External client (`predict-triton`) | `tritonclient[http]` or `tritonclient[grpc]`; not a local export target |

Export and inference share the same raw-output contract: model-specific preprocessing and pose decoding stay outside the exported weights (recorded in the sidecar `.json` / `metadata.json`). Deployment libraries are loaded lazily, so only the selected format's packages are required; missing SDKs fail with a format-specific dependency message.

Optional Python extras are available for common software backends:

```powershell
pip install -e ".[export]"
pip install -e ".[export-openvino]"
pip install -e ".[export-coreml]"
pip install -e ".[export-tensorflow]"
pip install -e ".[export-paddle]"
pip install -e ".[export-mnn]"
pip install -e ".[export-ncnn]"
pip install -e ".[predict-triton]"
```

TensorRT, Edge TPU, IMX500, RKNN, and CANN require vendor/platform components beyond a portable Python extra and are not installed automatically by AnimalPoseTracker. INT8 quantization is wired for ONNX (static QDQ), OpenVINO (NNCF), TensorRT (entropy calibrator, cache kept beside the engine), TFLite, Edge TPU, MNN, and IMX500; unsupported precision requests are rejected rather than silently ignored. Precision is selected with one flag, `--bits {FP32,FP16,INT8}`, stored in `export.bits`. Calibration reads up to the first 200 training images and preprocesses them identically to inference.

Offline commands (`predict` writing `engine/predict/coco.json`, `pose2d` writing `analysis/pose2d/unfiltered/<clip>_<cam>.csv`) consume native `.pt` checkpoints only; exported artifacts run in `animalpose-cli infer` and `animalpose-inferencer` without PyTorch.
