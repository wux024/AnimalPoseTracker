# OpenVINO backend

- **Artifact**: OpenVINO IR `.xml` (with matching `.bin` in the same folder) or `.onnx`
- **Install**: `pip install -e ".[export-openvino]"` (installs `openvino>=2024.0.0`)

## Usage

`animalpose-cli export --format openvino` produces a directory named `<stem>_openvino_model/`. Pass the `.xml` file inside that directory (not the directory itself):

```bash
animalpose-cli infer --poser-weights engine/export/best_openvino_model/best.xml \
    --source video.mp4 --device "Intel CPU"
```

OpenVINO can also load an `.onnx` file directly:

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --engine openvino --source video.mp4 --device "Intel GPU"
```

## Behavior and limits

- **Platform mapping**: `ENGINEtoDEVICE["OpenVINO"]` defines Intel device keys (`Intel CPU`, `Intel GPU`, `Intel NPU`). Omitting `--device` on AMD or ARM hosts raises a device error.
- **Precision**: compiled precision (`FP32`, `FP16`, `INT8`) is fixed inside the exported IR; `--bits` is ignored at inference time.
