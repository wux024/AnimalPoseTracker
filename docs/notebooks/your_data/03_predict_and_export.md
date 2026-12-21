# 3. Predict and export

Run inference on test images or project videos, inspect outputs, export `best.pt` to ONNX, and verify the exported artifact with the standalone inferencer.

Change into the project directory first:

```bash
cd projects/mice-me-AnimalRTPose-N-demo
```

## Predict on images or a split

```bash
animalpose-cli predict --config configs/engine.yaml \
    --weights engine/train/weights/best.pt \
    --split test --conf 0.25
```

Outputs: `engine/predict/coco.json` and rendered images under `engine/predict/images/`. Review the rendered overlays to check localization quality, occlusions, and missed detections.

## Video prediction and smoothing (analysis projects)

For projects created with `--analysis` (or upgraded via `project.enable_analysis()`), place videos under `sources/videos/` and run:

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt --conf 0.25 --render-2d
animalpose-cli filter-2d --config configs/analysis.yaml --method median --window 7
```

`pose2d` writes `analysis/pose2d/unfiltered/<video_stem>.csv` (plus overlays under `analysis/pose2d/videos/` when `--render-2d` is set). `filter-2d` writes smoothed tables to `analysis/pose2d/filtered/`.

## Export to ONNX

Requires the `export` extra (`pip install -e ".[export]"`):

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt \
    --format onnx --bits FP32 --opset 17
```

This creates `engine/export/best.onnx` and `engine/export/best.onnx.json` (recording head type, input size, layout, color order, keypoint shape, and output tensor names).

## Smoke-test the exported artifact

Requires `.[onnx-cpu]` or `.[onnx-gpu]`. `infer` reads no project YAML files; it uses the exported model and its sidecar:

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source path/to/video.mp4 --max-frames 30 \
    --output out.mp4 --records out.jsonl
```

Confirm that rendered keypoints in `out.mp4` align with the subject and match PyTorch `predict` outputs before deploying.

See also [Export format matrix](../extra/01_export_matrix.md) and [Live stream inference](../extra/02_live_stream.md).
