# 3. Predict and export

Run the model trained in [the previous page](02_train_and_validate.md) on new material,
track and filter the sequence, then ship the checkpoint as a deployment artifact.

## Predicting on images or project videos

For loose images, image folders, globs, or dataset splits (`--split`), use `predict`:

```bash
animalpose-cli predict --config configs/engine.yaml \
    --source newfootage/ --conf 0.25
```

`predict` loads `engine/train/weights/best.pt` and writes `engine/predict/coco.json` plus rendered drawings under `engine/predict/images/`.

For project videos (in an `--analysis` project with videos placed under `sources/videos/`), use `pose2d`:

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt --conf 0.25 --render-2d
```

`pose2d` writes one CSV table per video to `analysis/pose2d/unfiltered/<video_stem>.csv` (and overlay videos under `analysis/pose2d/videos/` when `--render-2d` is set). Camera indices and stream URLs belong to `infer`.

## Smoothing the sequence

In an `--analysis` project:

```bash
animalpose-cli filter-2d --config configs/analysis.yaml --method median --window 7
```

`filter-2d` reads `analysis/pose2d/unfiltered/<video_stem>.csv`, writes a smoothed sibling
(`analysis/pose2d/filtered/<video_stem>.csv`), and leaves the raw table in place. Tracking runs in the live
engine (`infer --tracker`), not in the offline chain — see the
[tracking and filtering walkthrough](../main_demos/04_tracking_and_filtering.md).

This is also the moment of truth for your labels: review the rendered images or videos and watch for
the postures that fail. Those frames are what go back to
[the annotator](01_annotate_and_export.md).

## Exporting to ONNX

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx
```

`engine/export/` gains `best.onnx` and `best.onnx.json` — the sidecar that records the head,
the input size, the keypoint layout, and the preprocessing the graph does not carry. ONNX is
the hub format; OpenVINO, TensorRT, and the TensorFlow family are one flag away and are
covered in the [export walkthrough](../extra/01_export_matrix.md).

## Running the artifact with `infer`

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source newfootage/clip.mp4 --records check.jsonl --output check.mp4
```

`infer` reads no project configuration — the artifact and its sidecar are enough. Running
the exported model on the same clip and comparing `check.jsonl` against
the `.pt` `pose2d` table is the real export test: a conversion that shifts keypoints shows up here,
not in the exporter's exit code. On a camera or stream, the same command runs live
(`--source 0`, `--max-frames 30` for a smoke test); see the
[live inference walkthrough](../extra/02_live_stream.md).

## Where to go next

- [User guide](../../main-workflows/user-guide.md) — the full loop including the refinement
  phase.
- [Driving the pipeline from Python](../extra/04_python_api.md) — the same steps without the
  CLI.
