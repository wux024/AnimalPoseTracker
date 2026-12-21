# Multi-camera tracking and identity association

Offline 3D reconstruction consumes per-camera 2D CSV tables, associates detections across views, and triangulates 3D keypoints. Identity consistency can be maintained across frames (online tracking during live inference) and across cameras (cross-view association during `pose3d`).

## Pose records

`pose2d` generates one CSV table per camera video under `analysis/pose2d/unfiltered/`:

```bash
animalpose-cli pose2d --config configs/analysis.yaml
animalpose-cli pose2d --config configs/analysis.yaml --clips hand_0
animalpose-cli pose2d --config configs/analysis.yaml --video-batch 8
animalpose-cli pose2d --config configs/analysis.yaml --render-2d
```

For example, `hand_0_camA.mp4` produces `analysis/pose2d/unfiltered/hand_0_camA.csv`. Running `filter-2d` writes a smoothed copy to `analysis/pose2d/filtered/hand_0_camA.csv`. Setting `common.filtered_2d: true` in `configs/analysis.yaml` configures `pose3d` to consume the filtered tables.

## Online trackers

Six online trackers are available for `animalpose-cli infer --tracker <name>` and Python post-processing (`animalposetracker.inference.workflows.track_frame_predictions`):

| Tracker | Approach | Typical use case |
|---|---|---|
| `bytetrack` | IoU association with Kalman motion model | Default, fast general tracking |
| `botsort` | IoU association with optional appearance ReID | Animals that pause or cross |
| `ocsort` | Observation-centric motion association | Brief occlusions |
| `deepocsort` | OC-SORT with optional appearance ReID | Crowded multi-animal scenes |
| `fasttrack` | Occlusion rollback and reappearance matching | Heavy overlap and frequent occlusions |
| `tracktrack` | Multi-frame confirmation and strict thresholds | Continuous motion minimizing ID switches |

`botsort` and `deepocsort` run with `with_reid=False` by default. To enable appearance features, pass `--track-with-reid --track-model <reid.onnx>`.

Shared tuning flags on `animalpose-cli infer`:

- `--track-track-buffer`: frames a lost track is retained.
- `--track-match-thresh`: association cost threshold.
- `--track-new-track-thresh`: score threshold for starting a new track.
- `--track-min-track-len`: minimum track length before confirmation/pruning.

## Cross-camera association

`pose3d --association` selects how instances are paired across cameras before triangulation:

- **`index` (default)**: pairs the *n*-th detection of every camera. Use only when a single animal appears in each frame.
- **`epipolar`**: pairs detections across views using the epipolar constraint and Sampson distance, capped by `--max-sampson` (default `25.0` px).

```bash
animalpose-cli pose3d --config configs/analysis.yaml --association epipolar
```

`epipolar` association handles detection reordering, dropped detections in one view, and crossing animals. It requires accurate camera calibration.

## Reconstruction report

`reconstruct_project()` writes one 3D CSV table (`<clip>.csv` with `frame`, `instance`, and per-keypoint `x`, `y`, `z`, `err`, `conf` columns) plus `<clip>-report.json`, and returns the `report` dictionary (it does not return per-frame `view_indices`).

In `<clip>-report.json`:

- `association_stats` is `null` in `index` mode, and stores clip-wide totals (`max_sampson_px`, `matched_instances`, and `unmatched_instances`) in `epipolar` mode.
- `summary` records aggregate reprojection error statistics, dropped ratio, and `instances_per_camera`.

## Synchronization and troubleshooting

Passing `--check-sync` estimates inter-camera frame offsets from epipolar Sampson residuals over time. When a confident non-zero offset is detected, `pose3d` raises an error and stops triangulation, instructing you to record `sync.offsets.<camera>` in `configs/cameras.yaml`.

| Symptom | Likely cause |
|---|---|
| 3D skeleton jitters along one axis | Extrinsics error on one camera |
| Identity swaps when animals cross | Using `index` association instead of `epipolar` |
| High `unmatched_instances` in `epipolar` mode | Calibration drift or `--max-sampson` set too low |
| Mirrored 3D coordinates | World-axis convention mismatch relative to anchor camera |

Note that the offline `pose2d` -> `pose3d` pipeline does not run a temporal tracker.

## Example pipeline

```bash
# 1. Predict 2D keypoints for every camera video
animalpose-cli pose2d --config configs/analysis.yaml

# 2. Optional: smooth 2D tables (set common.filtered_2d: true in analysis.yaml to read them)
animalpose-cli filter-2d --config configs/analysis.yaml --method savgol --window 5

# 3. Associate across views and triangulate
animalpose-cli pose3d --config configs/analysis.yaml --association epipolar --check-sync

# 4. Render 2D overlays, 3D view, and stacked combined video
animalpose-cli render-2d --config configs/analysis.yaml
animalpose-cli render-3d --config configs/analysis.yaml
animalpose-cli render-combined --config configs/analysis.yaml
```

Inspect the rendered videos (`render-combined` stacks the camera views above the 3D view) to confirm geometric alignment across views.
