# Inferencer GUI

`animalpose-inferencer` is the standalone PySide6 window for running exported pose models on local cameras or video files without PyTorch or a project directory.

```bash
conda activate animalposetracker
animalpose-inferencer
```

## Guides

| Page | Covers |
|---|---|
| [Install](quickstart/install.md) | Runtime extras and toolchain setup |
| [Overview](user_guide/overview.md) | Loading models, running cameras/videos, outputs |
| [Engine support](user_guide/backends/engine_support.md) | Six runtime backends and supported artifact formats |
| [Device config](user_guide/device_config.md) | Hardware selection, fallbacks, and `--bits` behavior |
| [Records format](user_guide/misc/records_format.md) | JSONL schema written by GUI and CLI |

## Video demos

### Launching and loading a configuration

Select a dataset YAML defining `names`, `kpt_shape`, and `skeleton` (such as `configs/dataset.yaml` or a custom inference YAML; current `project.yaml` files do not contain those fields).

<video controls width="100%" src="https://github.com/user-attachments/assets/f680f9b6-1635-4d9f-b400-0102057dc750"><a href="https://github.com/user-attachments/assets/f680f9b6-1635-4d9f-b400-0102057dc750">Watch demo video: Launch inferencer and load config</a></video>

### Selecting an artifact, engine, and device

The engine dropdown offers backends compatible with the artifact extension (for `.onnx`: ONNX, OpenVINO, TensorRT, OpenCV). The device list probes host hardware (plus `import tensorrt` for TensorRT). See [Engine support](user_guide/backends/engine_support.md) and [Installing AnimalPoseTracker](../../installation.md) for package dependencies.

<video controls width="100%" src="https://github.com/user-attachments/assets/32433f8e-64c0-4a09-8499-e3079789cfad"><a href="https://github.com/user-attachments/assets/32433f8e-64c0-4a09-8499-e3079789cfad">Watch demo video: Select artifact, engine, and device</a></video>

### Running live inference and saving outputs

<video controls width="100%" src="https://github.com/user-attachments/assets/05675e78-69ad-412b-aa08-69373f0f8572"><a href="https://github.com/user-attachments/assets/05675e78-69ad-412b-aa08-69373f0f8572">Watch demo video: Run live inference and save outputs</a></video>
