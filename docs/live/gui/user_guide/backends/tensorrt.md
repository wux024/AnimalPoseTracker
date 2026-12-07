# TensorRT engine

Runs `.engine` artifacts through the TensorRT runtime.

## Artifact

| Property | Value |
|---|---|
| Format | `.engine` |
| Install | TensorRT Python API + CUDA (from NVIDIA) |
| Devices | NVIDIA GPU (`NVIDIA GPU TensorRT`) |

## When to use it

Pick this engine when deploying on an NVIDIA GPU where minimum latency matters and the
artifact was built for that card. The engine is implied by the `.engine` extension;
`--engine tensorrt` overrides the choice when a format has several runtimes.

## Limits

- the engine is built for one GPU architecture and TensorRT version
- building is slow; the artifact is not portable across GPUs
- FP16 is the usual choice; INT8 requires calibration

## Checks

```bash
animalpose-cli infer --config infer.yaml
```

The first frames report the engine and device in use; a mismatch between the artifact
and the runtime fails there rather than mid-stream.
