# CoreML engine

Runs `.mlpackage` artifacts through the CoreML runtime.

## Artifact

| Property | Value |
|---|---|
| Format | `.mlpackage` / `.mlmodel` |
| Install | `pip install coremltools>=8.0` |
| Devices | Apple Silicon (`Metal`), macOS |

## When to use it

Pick this engine when deploying on Apple Silicon / macOS and the
artifact was exported for CoreML. The engine is implied by the artifact's extension;
`--engine coreml` overrides the choice when a format has several runtimes.

## Limits

- export requires a Mac with `coremltools`
- compute units: CPU, GPU, Neural Engine, or all
- the package bundles the preprocessing it was exported with

## Checks

```bash
animalpose-cli infer --config infer.yaml
```

The first frames report the engine and device in use; a mismatch between the artifact
and the runtime fails there rather than mid-stream.
