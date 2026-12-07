# Batch and multi-camera runs

## One run, every camera

- `pose2d` walks `sources/videos/` recursively and writes one table per file
- the filename carries clip and camera (`analysis/pose2d/unfiltered/<clip>_<cam>.csv`), and `pose3d`
  groups the tables by clip automatically
- `--clips hand_0 hand_1` narrows a run to the named recordings
- `--render-2d` adds a drawn video per clip under `analysis/pose2d/videos/`
- in Python, `reconstruct_project(..., views={camera: path})` overrides individual camera tables

## Throughput

- `--video-batch N` predicts N frames per forward pass (default 8; `1` disables it)
- decoding runs on a reader thread, so the next frames are ready while the GPU works;
  raising N helps until GPU or host memory saturates
- the flag is also a project setting (`pose2d.video_batch`), persisted in `configs/analysis.yaml`

## Where the paths come from

- `pose2d` deliberately takes no `--source`: the project owns its videos under `sources/videos/`
- `predict` accepts loose paths (`--source`), a directory, a glob, or a dataset split (`--split`) — for images
- exported artifacts (ONNX and friends) belong to neither: they run in the inference
  runtime (`animalpose-cli infer` / `animalpose-inferencer`), which needs no PyTorch
