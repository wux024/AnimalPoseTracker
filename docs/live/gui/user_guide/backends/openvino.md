# OpenVINO engine

Runs `.xml + .bin` artifacts through the OpenVINO runtime.

## Artifact

| Property | Value |
|---|---|
| Format | `.xml + .bin` |
| Install | `pip install openvino>=2024.0.0` |
| Devices | Intel CPU, GPU, NPU |

## When to use it

Pick this engine when the deployment machine is Intel hardware (CPU, integrated/discrete GPU, or NPU) and the
artifact was exported for OpenVINO. The engine is implied by the artifact's extension;
`--engine openvino` overrides the choice when a format has several runtimes.

## Limits

- the IR pair (`.xml` + `.bin`) is written by the OpenVINO exporter
- the device name selects `Intel CPU`, `Intel GPU`, or `Intel NPU`
- FP16 is common on GPU/NPU; INT8 requires a calibrated artifact

## Checks

```bash
animalpose-cli infer --config infer.yaml
```

The first frames report the engine and device in use; a mismatch between the artifact
and the runtime fails there rather than mid-stream.
