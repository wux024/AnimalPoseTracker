# Multi-camera tracking and identity association

The 3D stage does not track by itself: it consumes the 2D records, associates one instance per
camera, and triangulates. This page covers the two places identity can be lost — across frames
and across cameras — and what the toolbox does about each.

## Pose records as the tracking input

Everything starts from one table per camera, named after the video:

```bash
animalpose-cli pose2d                  # every video under sources/videos
animalpose-cli pose2d --clips hand_0   # one recording only
animalpose-cli pose2d --video-batch 8  # frames per forward pass (default 8)
animalpose-cli pose2d --render-2d      # also draw the keypoints back onto the source
```

One table comes out of a prediction run: `analysis/pose2d/unfiltered/hand_0_camA.csv`, with per-frame and
per-instance keypoints and scores. Smoothing is a separate step that writes a sibling
`analysis/pose2d/filtered/hand_0_camA.csv`; with `common.filtered_2d: true` in
`configs/analysis.yaml`, `pose3d` reads those instead of the raw tables.

## Trackers

Six trackers ship for live stream inference (`animalpose-cli infer --tracker <name>`) and Python post-processing (`animalposetracker.inference.workflows.track_frame_predictions`):

| Tracker | Behavior | When it helps |
|---|---|---|
| `bytetrack` | IoU association with a motion model | the default; fast and predictable |
| `botsort` | IoU plus appearance features | animals that cross or stop |
| `ocsort` | observation-centric association | long occlusions |
| `deepocsort` | OCSort with appearance | crowded scenes |
| `fasttrack` | lightweight IoU association | many short tracks |
| `tracktrack` | tracking-through-time association | dense, continuous motion |

The core tuning flags in `animalpose-cli infer` are shared across trackers:
`--track-track-buffer` (frames a lost track survives), `--track-match-thresh` (association
cost), `--track-new-track-thresh` (birth), and `--track-min-track-len` (pruning).

## Association across cameras

Triangulation needs to know which detection in camera A is the same animal as which in camera
B. `pose3d --association` chooses how:

- **`index`** (default) pairs the n-th instance of every camera. It is only correct with one
  animal per frame, and it silently produces wrong 3D points when that assumption breaks.
- **`epipolar`** matches by the epipolar constraint: for a point in camera A, the candidate in
  camera B must lie near the corresponding epipolar line. Cost is the Sampson distance, capped
  by `--max-sampson` (default 25 px).

```bash
animalpose-cli pose3d --config configs/analysis.yaml --association epipolar
```

`epipolar` is what keeps identities stable when detection order changes, a detection drops in
one view, or two animals cross. It needs a calibrated rig; with a bad calibration the epipolar
lines point at the wrong place and every match fails.

## Identity in the output

In the `reconstruct_project()` result payload, each instance records `view_indices` — the instance index chosen in each
camera — while `<clip>.csv` writes `frame`, `instance`, and per-keypoint `x`/`y`/`z`/`err`/`conf` columns.

`<clip>-report.json` records the association statistics under `association_stats`: how many frames
were solved with how many views, and how many candidates were rejected. A sudden drop in the
average view count means the association started failing, not that the animals moved.

## Sync and failure modes

`--check-sync` estimates inter-camera frame offsets using epipolar Sampson residuals over time across views. A non-zero offset indicates that the
cameras are out of sync; persistently high residuals indicate that one view is miscalibrated.

| Symptom | Likely cause |
|---|---|
| 3D skeleton jitters along one axis | that camera's extrinsics are off |
| identity swaps when two animals cross | `index` association, or a weak tracker |
| average view count drops mid-sequence | a detection disappeared and `epipolar` rejected the wrong match |
| 3D points look mirrored | world-axis convention differs between the calibration and the renderer |

Side-by-side rendering (`render-2d`, `render-3d`, and `render-combined`) is the fastest way to inspect whether the 2D detections and reconstructed 3D pose agree across views.

## Putting it together

```bash
# 1. predict every camera; one table per clip and camera
animalpose-cli pose2d

# 2. optional: smooth the 2D tables (set common.filtered_2d: true in configs/analysis.yaml to consume them)
animalpose-cli filter-2d --method savgol --window 5

# 3. associate and triangulate
animalpose-cli pose3d --association epipolar --check-sync

# 4. render and inspect
animalpose-cli render-2d --config configs/analysis.yaml
animalpose-cli render-3d --config configs/analysis.yaml
animalpose-cli render-combined --config configs/analysis.yaml
```

Step 4 is the visual check that matters: if the 2D skeletons and 3D reconstruction align across views, the
records, the association, and the calibration all agree.
