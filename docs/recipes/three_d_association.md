# 3D association and rendering

## Instance association across views

`animalpose-cli pose3d --association` controls how detections from multiple cameras are matched before triangulation:

- **`index` (default)**: pairs the *n*-th detection in each camera. Safe only for single-animal recordings.
- **`epipolar`**: matches detections using Sampson epipolar distance capped by `--max-sampson` (default `25.0` px). Requires an accurate rig calibration in `configs/cameras.yaml`.

```bash
animalpose-cli pose3d --config configs/analysis.yaml --association epipolar --max-sampson 25
```

## Rendering outputs

Output paths repeat the active `common.filtered_2d` and `common.filtered_3d` state from `configs/analysis.yaml`:

- `render-2d`: `analysis/pose2d/<2d_state>/videos/<clip>_<cam>.mp4`
- `render-3d`: `analysis/pose3d/2d-<2d_state>/3d-<3d_state>/videos/<clip>.mp4`
- `render-combined`: `analysis/pose3d/2d-<2d_state>/3d-<3d_state>/videos/<clip>-combined.mp4` (stacks camera views above the 3D view)

## Report fields

`reconstruct_project()` returns the `report` dictionary (without per-frame `view_indices`) and writes it to `analysis/pose3d/2d-<2d_state>/3d-<3d_state>/<clip>-report.json`. Under `association_stats`, `index` mode stores `null`, and `epipolar` mode stores clip-wide `max_sampson_px`, `matched_instances`, and `unmatched_instances`. Aggregate error metrics and `instances_per_camera` are recorded under `summary`.
