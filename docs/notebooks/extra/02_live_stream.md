# Live inference on a camera or stream

Run the exported artifact from the [export walkthrough](01_export_matrix.md) on a live
source and keep the per-frame records. `infer` is a standalone command: it reads no project
configuration — the artifact, its sidecar, and one optional config file are all it sees.

## The infer config file

```bash
animalpose-cli infer --write-template infer.yaml
```

The template lists every key with its default, commented out. Uncomment what you change;
command-line flags win over the file. Two keys matter most:

```yaml
poser_weights: engine/export/best.onnx   # the exported pose artifact
source: 0                                  # camera index, video file, or stream URL
```

## Camera vs video vs stream

`--source` accepts three kinds of input:

- a **camera index** (`0`, `1`, ...) — opens the local device;
- a **video file** — runs at read speed, useful for validating a deployment offline;
- a **stream URL** — RTSP or HTTP, for a remote camera.

Smoke-test any source without committing to a full run:

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source 0 --max-frames 30 --records smoke.json
```

## Tracking live

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx --source 0 \
    --tracker bytetrack --records live.jsonl
```

Tracking attaches a `track_id` per detection while the stream runs. Boxes and trails are
colored by identity, so one animal keeps one color. `--trail-length N` draws the last `N`
box centers of each tracked identity as a trail under the box (`0`, the default, draws
nothing; the flag requires `--tracker`).

Smoothing belongs to the offline tables (`filter-2d`), which read a CSV written by `pose2d`;
the live engine does not filter its own output.

## Stage timings

The pipeline times preprocess, inference, and postprocess itself for every frame, and `infer`
prints the per-stage averages plus total and FPS at the end of a run:

```text
Stage averages: preprocess 1.234 ms | inference 5.678 ms | postprocess 0.901 ms | total 7.813 ms (128.0 fps)
```

Before timing starts, the pipeline warms up — a few dummy forwards plus detector and NMS
passes — so the first real frame does not pay CUDA context and kernel-compile costs. Warmup
runs never enter the averages. The GUI's overlay shows the same engine timings.

## The records file

`--records` writes **JSON Lines (NDJSON)**: one `{"frame": N, "predictions": [...]}` object per line, where each
prediction carries `bbox_xyxy`, `score`, `class_id`, `class_name`, `keypoints`, and — when tracking is enabled — `track_id`, `age`, `hits`, `is_confirmed`, and `embedding`. Live records can be replayed with another tracker (`track_frame_predictions`) or triangulated in Python (`triangulate_multiview_predictions`).

Rendering is independent of recording: `--output live.mp4` writes the rendered stream,
`--show` opens a preview window (press `q` to quit), and both work with or without `--records`.

## The two-stage stream

For a SimCC (top-down) artifact, attach a detector or the inferencer refuses the model:

```bash
animalpose-cli infer --poser-weights vitpose.onnx --detector-weights rtdetr.onnx \
    --source 0 --records live.json
```

The stream becomes detector → box → crop → ViT → points mapped back. The detector is any
NMS-free artifact that emits boxes; `--detector-box-format`, `--detector-coord-mode` and
`--detector-preprocess-mode` cover the two common conventions (the defaults match RT-DETR;
YOLO exports use `xyxy` + `pixels` + `letterbox`).

## Where to go next

- [Live inference overview](../../live/index.md) — engines, devices and the GUI front-ends.
- [Tracking and filtering](../main_demos/04_tracking_and_filtering.md) — the tracker and
  filter choices in detail.
