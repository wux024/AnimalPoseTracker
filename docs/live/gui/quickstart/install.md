# Installing the inferencer

The inferencer is part of the package; what you install on top is the engine runtime for the
artifact you ship.

## Extras

```bash
pip install -v -e ".[gui]"              # the window
pip install onnxruntime                 # ONNX, CPU
pip install onnxruntime-gpu             # ONNX, CUDA (uninstall the CPU wheel first)
pip install openvino                    # Intel CPU/GPU/NPU
```

TensorRT, CoreML and CANN come from their vendor toolchains rather than from a Python extra; the
[engine matrix](../user_guide/backends/engine_support.md) lists what each needs.

## Artifact preparation

The inferencer reads exported artifacts only:

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx --dynamic --opset 17
```

Export writes the artifact and its `.json` sidecar. Keep them together: the sidecar carries the
preprocessing and the class/keypoint contract, and the window refuses an artifact whose sidecar
disagrees with the configuration.

## Launch

```bash
animalpose-inferencer
```

Pick the configuration file (**Select Configure**) and poser weights (**Select Poser**); the engine and device lists populate from what
the runtime supports. For a SimCC artifact (`AnimalViTPose`), toggle **Mode: Two-stage** and also pick an ONNX detector via **Select Detector** (or use `animalpose-cli infer --detector-weights` from the terminal).
