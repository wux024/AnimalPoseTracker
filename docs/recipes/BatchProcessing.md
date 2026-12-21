# Batch and multi-camera runs

Most commands accept directories or multiple recordings directly without writing shell loops:

- **Image directories and splits (`predict`)**: pass `--source path/to/images/` or `--split test`. Outputs are saved to `engine/predict/coco.json` and `engine/predict/images/`.
- **Project videos (`pose2d`)**: processes every video in `sources/videos/` (or a subset via `--clips clip_a clip_b`) using `--video-batch N` frames per forward pass. Adding `--render-2d` writes one overlay video per camera video under `analysis/pose2d/videos/` (whereas standalone `render-2d` writes under `analysis/pose2d/<state>/videos/`).
- **Multi-camera 3D (`pose3d`)**: groups camera tables in `analysis/pose2d/<state>/` by clip stem automatically. In Python, call:

```python
from animalposetracker.analysis.pose3d import reconstruct_project

report = reconstruct_project("projects/rig-me-AnimalRTPose-N-demo")
```

- **Full offline chain (`pipeline`)**: runs `pose2d`, optional `filter-2d`, `pose3d`, optional `filter-3d`, optional `angles`, and (unless `--no-vis` is set) `render-2d`, `render-3d`, and `render-combined` in order.

For streaming inference across exported models (`.onnx`, `.engine`, `.mlpackage`, etc.), run `animalpose-cli infer` once per source or video file.
