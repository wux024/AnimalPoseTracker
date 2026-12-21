# Installing the inferencer

The inferencer GUI requires the `gui` extra plus at least one runtime backend. PyTorch is not required.

```bash
pip install -e ".[gui,onnx-cpu]"      # CPU-only ONNX Runtime
pip install -e ".[gui,onnx-gpu]"      # CUDA ONNX Runtime (mutually exclusive with onnx-cpu)
```

Optional runtime extras from `pyproject.toml`:

- OpenVINO: `pip install -e ".[export-openvino]"`
- CoreML (macOS): `pip install -e ".[export-coreml]"`

Vendor-only runtimes (TensorRT with `cuda-python`, Ascend CANN with `ais_bench`) are installed from their vendor toolchains. OpenCV DNN is included through the core `opencv-contrib-python` dependency.

## Verify

```bash
animalpose-inferencer
```

Load an exported artifact together with `configs/dataset.yaml` (or an inference YAML specifying `names`, `kpt_shape`, and `skeleton`). If sidecar `kpt_shape` disagrees with the selected config file, the inferencer prints a warning and uses the config file.
