# Live inference

`animalpose-cli infer` runs an exported artifact on a camera, a video file or a stream URL. It
reads no project configuration: its own YAML is the whole surface.

## What `infer` is

The deployment-side counterpart of `predict`:

| | `predict` | `infer` |
|---|---|---|
| input | a project and a checkpoint (`.pt`) | an exported artifact |
| needs PyTorch | yes | no |
| needs a project | yes | no |
| sources | images, folders, dataset splits | camera, video, stream URL |
| output | `engine/predict/coco.json` + `images/` | `--records` JSONL + `--output` video |

`infer` refuses `.pt` checkpoints — export first. That keeps the deployment path free of the
training stack, which is what makes an artifact portable.

## Install the engine

Only the engine you deploy with has to be installed:

| Format | Install |
|---|---|
| ONNX | `onnxruntime` (CPU) or `onnxruntime-gpu` |
| OpenVINO | `openvino` |
| TensorRT | TensorRT Python API |
| CoreML | `coremltools` |
| CANN | Ascend toolkit |
| OpenCV | nothing |

The [installation page](../installation.md) has the versions and the extras.

## The config file

```bash
animalpose-cli infer --write-template              # writes ./infer.example.yaml
animalpose-cli infer --write-template -             # prints it
```

The template is the whole surface: poser weights, engine and device, source, thresholds,
drawing, and tracking, plus the class/keypoint description (`names` / `kpt_shape` /
`skeleton`) that decodes the output tensor.

```bash
animalpose-cli infer --config infer.yaml
animalpose-cli infer --config infer.yaml --conf 0.4   # an explicit flag wins for that run
```

`--poser-weights` and `--source` have no defaults: the file or the command line must supply
them.

## Sources

- **Video file** — any format OpenCV decodes.
- **Camera** — an index; the device must support the requested resolution and FPS.
- **Stream URL** — RTSP or HTTP.

## Two-stage inference

A SimCC artifact (AnimalViTPose) needs boxes. Supply a detector:

```bash
animalpose-cli infer --config infer.yaml --detector-weights detector.onnx
```

Without the flag, the inferencer refuses the artifact and names the flag. With it, the stream
becomes: detector → box → crop → ViT → points mapped back to the frame.

The detector is an ONNX artifact that emits boxes; `OnnxDetectorAdapter` implements the
`DetectorProvider.predict_boxes` interface the stream pipeline expects.

## Records and tracking

Passing `--records <path>` (or setting `records:` in the YAML) writes per-frame JSON-lines (`{"frame": ..., "predictions": [...]}` — one object per line),
with `track_id`, `age`, `hits`, `is_confirmed`, and `embedding` on each detection when tracking is enabled (`animalpose-inferencer` always writes `engine/inference/records.json`).

- **tracking** — `--tracker` selects among six algorithms (`bytetrack`, `botsort`, `ocsort`, `deepocsort`, `fasttrack`, `tracktrack`); boxes and trails
  are colored by identity, and `--trail-length N` draws the last `N` box centers per track.

### Appearance re-identification

`botsort`, `deepocsort`, and `tracktrack` can take a second pass over pairs that motion alone could not
match, comparing appearance instead of position:

```bash
animalpose-cli infer ... --tracker botsort --track-with-reid --track-model yolo26s-reid.onnx
```

`--track-model` is a path to an ONNX model that maps one crop to one vector; the four
backbones in `tools/reid_export.py` (`dinov2_vits14`, `dinov2_vitb14`, `resnet50`, `convnext_tiny`) can be
wrapped into that shape, and a purpose-trained ReID model exports the same way.
`--track-proximity-thresh` (default 0.5) gates a pair on box IoU before appearance is
consulted, and `--track-appearance-thresh` (default 0.8) gates it on cosine similarity.
A tracker with `--track-with-reid` but no model is rejected at construction.

Widening NMS (`--iou 0.9`) is not a substitute: two peaks on one animal both survive, and
the appearance pass then adopts the spurious one, so the box count grows. Keep `--iou` at
its default and let `--track-proximity-thresh` decide which detections are eligible.

Every run ends with per-stage timing averages (preprocess / inference / postprocess) plus total
and FPS; a warmup pass before timing keeps one-time setup out of the numbers. The GUI overlay
shows the same engine timings. Details in
[live stream](../notebooks/extra/02_live_stream.md).

## Engine matrix

| Engine | Artifact | Devices |
|---|---|---|
| ONNX Runtime | `.onnx` | CPU, CUDA GPU, some NPUs |
| OpenVINO | `.xml` + `.bin` | Intel CPU, GPU, NPU |
| TensorRT | `.engine` | NVIDIA GPU |
| CoreML | `.mlpackage` | Apple silicon, macOS |
| CANN | `.om` | Huawei Ascend |
| OpenCV DNN | `.onnx`, `.xml` + `.bin`, `.om` | CPU (GPU/NPU with matching OpenCV build) |

## Failure modes

| Symptom | Cause |
|---|---|
| `infer` rejects the weights | a `.pt` checkpoint — export it first |
| "does not match the configuration" | the sidecar and the YAML disagree on classes or keypoints |
| a SimCC artifact is refused | top-down needs `--detector-weights` |
| keypoints decode into nonsense | `kpt_shape` in the YAML disagrees with the artifact's output layout |
| the stream stalls on a camera | resolution or FPS the device does not support |
