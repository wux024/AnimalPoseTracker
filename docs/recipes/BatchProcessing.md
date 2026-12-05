# Batch and multi-camera runs

## One run, every camera

- `pose2d` walks `sources/videos/` recursively and writes one table per file
- the filename carries clip and camera (`analysis/pose2d/unfiltered/hand_0_camA.csv`), and `pose3d`
  groups the tables by clip without being told which camera is which
- `--clips hand_0 hand_1` narrows a run to the named recordings
- `--render-2d` adds a drawn video per clip beside the table
- `--views camera=path` overrides an individual camera's table when `pose3d` runs

## Throughput

- `--video-batch N` predicts N frames per forward pass (default 8; `1` disables it)
- decoding runs on a reader thread, so the next frames are ready while the GPU works;
  raising N helps until the GPU or host memory saturates
- the flag is also a project setting (`pose2d.video_batch`), so a server run can keep its
  own value in `configs/engine.yaml`

## Where the paths come from

- `pose2d` deliberately takes no `--source`: the project owns its videos
- `predict` is the command that accepts loose paths, a directory or a glob — for images
- exported artifacts (ONNX and friends) belong to neither: they run in the inference
  runtime (`animalpose-cli infer`), which needs no torch
