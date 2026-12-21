# Live stream inference

Run an exported artifact on a webcam, video file, or RTSP/HTTP stream using `animalpose-cli infer`. This path does not depend on PyTorch or project configuration files.

## Steps

### 1. Generate a standalone config template (optional)

```bash
animalpose-cli infer --write-template infer.yaml
```

Uncomment only the keys you want to override (`poser_weights`, `source`, `device`, `conf`, `iou`, and detector settings). Command-line flags override values in `infer.yaml`.

### 2. Run a quick smoke test

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source path/to/video.mp4 --max-frames 30 \
    --output smoke.mp4 --records smoke.jsonl
```

Accepted `--source` values:

- Integer index (`0`, `1`, ...) for a local camera.
- Video file path (`video.mp4`).
- Stream URL (`rtsp://...`, `http://...`).

Pass `--show` to display a live preview window (press `q` to close).

### 3. Enable tracking

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source path/to/video.mp4 --tracker bytetrack --trail-length 30 \
    --output tracked.mp4 --records live.jsonl
```

Supported trackers: `bytetrack`, `botsort`, `ocsort`, `deepocsort`, `fasttrack`, `tracktrack`.

### 4. Inspect timing and records

The pipeline runs one warmup pass before frame timing begins. At completion, it prints:

```text
Stage averages: preprocess X.XXX ms | inference X.XXX ms | postprocess X.XXX ms | total X.XXX ms (XX.X fps)
```

Two-stage runs include a `detector` timing field before `preprocess`.

`--records live.jsonl` is written at the end of the run as JSON Lines (NDJSON), one frame object per line containing `frame` and `predictions`.

### 5. Run a top-down SimCC export

Top-down `SimCCHead` artifacts require an ONNX NMS-free detector producing `(1, N, 6)` outputs:

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --detector-weights yolo26n.onnx --source path/to/video.mp4 \
    --detector-box-format xyxy --detector-coord-mode pixels \
    --detector-preprocess-mode letterbox --records live.jsonl
```

Omit `--detector-box-format`, `--detector-coord-mode`, and `--detector-preprocess-mode` for RT-DETR detectors (default: `cxcywh`, `normalized`, `stretch`).

More details: [Live inference](../../live/index.md) and [Records format](../../live/gui/user_guide/misc/records_format.md).
