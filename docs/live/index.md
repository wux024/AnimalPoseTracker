# Live inference

`animalpose-cli infer` runs exported artifacts on a camera index, video file, or stream URL without PyTorch or project configuration files.

## Supported runtimes

| Engine | Flag | Typical artifact | Dependencies |
|---|---|---|---|
| ONNX Runtime | `--engine onnx` | `.onnx` | `.[onnx-cpu]` or `.[onnx-gpu]` |
| OpenVINO | `--engine openvino` | `.xml` (with `.bin`) or `.onnx` | `.[export-openvino]` |
| TensorRT | `--engine tensorrt` | `.engine` or `.onnx` | TensorRT + `cuda-python` (vendor install) |
| CoreML | `--engine coreml` | `.mlpackage` / `.mlmodel` | `.[export-coreml]` (macOS) |
| Ascend CANN | `--engine cann` | `.om` | `ais_bench` + CANN toolkit |
| OpenCV DNN | `--engine opencv` | `.onnx`, `.xml`+`.bin`, `.om` | OpenCV (no `onnxruntime` needed when sidecar/`--imgsz` gives size) |

Full version requirements and extras are in [Installing AnimalPoseTracker](../installation.md) and [Inference engine support](gui/user_guide/backends/engine_support.md).

## Configuration template

Generate a standalone template with:

```bash
animalpose-cli infer --write-template infer.yaml
```

`infer.yaml` configures core model, input, threshold, and detector options (`device` accepts `auto`, `cpu`, `cuda:0`, or explicit backend device names like `"NVIDIA GPU"`). Tracking and trail flags (`--tracker`, `--trail-length`, `--track-*`) are passed on the command line. CLI flags always override values in `infer.yaml`.

## Common commands

```bash
# Single-stage video file with tracking and preview window
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source video.mp4 --tracker bytetrack --trail-length 30 \
    --show --output out.mp4 --records out.jsonl

# RTSP camera stream (stop with q in preview or Ctrl+C)
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source rtsp://camera-host/stream --max-frames 300 --records stream.jsonl

# Webcam index 0
animalpose-cli infer --poser-weights engine/export/best.onnx --source 0 --show
```

## Two-stage top-down inference

`SimCCHead` exports require an ONNX NMS-free detector producing `(1, N, 6)` outputs:

```bash
# RT-DETR detector (defaults: cxcywh, normalized, stretch)
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --detector-weights rtdetr.onnx --source video.mp4

# YOLO NMS-free detector (exported with nms=False)
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --detector-weights yolo26n.onnx --source video.mp4 \
    --detector-box-format xyxy --detector-coord-mode pixels \
    --detector-preprocess-mode letterbox
```

Omitting `--detector-weights` with a SimCC artifact fails at startup with an error naming the flag.

## Online trackers

Pass `--tracker <name>` with one of: `bytetrack`, `botsort`, `ocsort`, `deepocsort`, `fasttrack`, `tracktrack`. For appearance ReID on `botsort` or `deepocsort`, add `--track-with-reid --track-model <reid.onnx>`.

## Output formats

- **`--output <file>`**: annotated MP4 video.
- **`--records <file>`**: JSON Lines (NDJSON) file buffered in memory and written at the end of the run (see [Records format](gui/user_guide/misc/records_format.md)).
- **Console summary**: prints per-stage timing averages (`detector`, `preprocess`, `inference`, `postprocess`, `total`, and `fps`) after one warmup pass.

## Common issues

| Symptom | Cause and fix |
|---|---|
| `kpt_shape is unknown` | Artifact has no sidecar and config YAML omits `kpt_shape`; pass `--config configs/dataset.yaml` |
| Sidecar keypoint warning | Config YAML `kpt_shape` differs from sidecar metadata; decoding warns and follows the config YAML |
| SimCC artifact rejected | Add `--detector-weights <detector.onnx>` |
| Unexpected CPU speed on ONNX | Requested GPU provider unavailable; check the `ONNX session successfully initialized with provider:` startup line |
