# Export matrix in practice

One checkpoint, several deployment formats, and the sidecar file that makes each artifact
self-describing. Start from the trained model in the
[quickstart](../main_demos/01_quickstart_cli.md) (`engine/train/weights/best.pt`).

## Steps

### 1. ONNX first

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx --opset 17
```

ONNX is the hub format: OpenVINO, TensorFlow, PaddlePaddle, MNN and NCNN exports all start
from this graph, so exporting it first doubles as a sanity check. The artifact lands in
`engine/export/` next to a sidecar JSON.

### 2. The sidecar contract

Every file-based export writes `<artifact>.json` beside the artifact (directory-based formats such as OpenVINO, SavedModel, TF.js, Paddle, NCNN, IMX, and RKNN write `<artifact_dir>/metadata.json`). The inferencer reads it to learn
what the graph cannot say about itself:

| Key | Meaning |
|---|---|
| `head` | which decoder applies (`YOLOPoseHead` / `SimCCHead`) |
| `input_size`, `input_layout`, `input_dtype` | the tensor shape and type to feed |
| `color_order` | RGB — the graph does not carry this |
| `kpt_shape` | keypoint count and dims, for slicing the output |
| `outputs` | output tensor names (`predictions`, or `simcc_x` / `simcc_y`) |
| `pixel_mean` / `pixel_std` / `bbox_padding` | top-down preprocessing (SimCC heads only) |
| `simcc_split_ratio` | SimCC binning granularity (SimCC heads only) |
| `quantization` | how the artifact was quantized (`int8_static_qdq` / `int8_nncf` / `int8_tensorrt`; INT8 exports only) |
| `calibration_images` | how many images the calibration saw (INT8 exports only) |

Never edit or delete the sidecar for a SimCC artifact: mmpose-style graphs do not bake
normalization into the graph, so a missing sidecar means the inferencer feeds raw 0–255
pixels and the decoded pose scatters. A one-stage artifact can survive a missing sidecar if
you pass `--imgsz`; a top-down one cannot — without `pixel_mean`, `pixel_std`, `bbox_padding`
and `simcc_split_ratio` the decoder cannot reproduce the training preprocessing, so re-export
instead of running it.

### 3. The derivatives

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format openvino
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format engine --device 0
```

Each format needs its own SDK, loaded lazily — you only install what you export
(`.[export-openvino]`, `.[export-tensorflow]`, and so on; see
[Deployment formats](../../recipes/DeploymentFormats.md) for the per-format requirements). TensorRT
(`engine`) additionally requires a CUDA device at export time. Formats that need vendor
toolchains beyond pip (Edge TPU, IMX500, RKNN) fail with a format-specific message when the
pieces are missing — that is a dependency statement, not a crash.

### 4. Verify by running the exported artifact with `infer`

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source clip.mp4 --records check.jsonl
```

`infer` loads the exported artifact directly (using the sidecar for preprocessing and decoding), while offline `predict` and `pose2d` run native `.pt` checkpoints only. Comparing `check.jsonl` against a `.pt` `pose2d` run on the same clip is the
real export test — a format conversion that shifts keypoints shows up here, not in the
exporter's exit code.

### 5. Precision and graph options

`--bits {FP32,FP16,INT8}` picks the precision in one word — the same flag `infer` uses, so
the two entry points read alike. FP16 and INT8 shrink and speed up the artifact where the
format supports it; unsupported requests are rejected rather than silently ignored. INT8
covers ONNX (static QDQ), OpenVINO (NNCF), TensorRT (entropy calibrator, cache kept beside
the engine), TFLite, Edge TPU, MNN, and IMX500. The project records the choice in `export.bits` in `configs/engine.yaml`. Calibration reads up to the first 200 training images and preprocesses
them exactly as inference does; for ONNX, the FP32 graph is an intermediate and only the
`_int8` artifact is kept. `--dynamic` requests dynamic input axes for families whose export graph allows it;
`--simplify` / `--no-simplify` toggles ONNX graph simplification. The defaults are the safe path — change one flag
at a time and re-run step 4.

## Where to go next

- [Deployment formats](../../recipes/DeploymentFormats.md) — the full matrix with runtime
  requirements.
- [Live inference](02_live_stream.md) — running the artifact you just verified.
