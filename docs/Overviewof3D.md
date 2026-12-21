# Multi-camera 3D pose estimation

With two or more synchronized cameras, keypoints observed in multiple views can be triangulated into 3D coordinates. This page covers creating an analysis project, calibrating the rig with a ChArUco board, running triangulation, and rendering the results.

## Requirements

- **At least two synchronized cameras.**
- **An analysis project** created with `--analysis` (`analysis: true` in `project.yaml`), which enables `configs/analysis.yaml`, `configs/cameras.yaml`, `sources/`, `analysis/`, and the **Pose Analysis Pipeline** GUI tab.
- **A printed ChArUco board.** Measure the actual printed square and marker dimensions carefully because they define the world scale.
- **One 2D CSV table per camera.** `pose3d` scans `analysis/pose2d/<state>/` and groups files by clip stem (for example, `hand_0_camA.csv`, `hand_0_camB.csv`, and `hand_0_camC.csv` form clip `hand_0`).

Public-benchmark projects cannot use `--analysis` because they contain no multi-camera capture.

### More than two cameras

`calibrate` accepts any number of `--view camera=path` arguments and runs joint bundle adjustment across all views. Adding cameras improves outlier rejection when one view is occluded or noisy.

## Five-step workflow

### 1. Create an analysis project

```bash
animalpose-cli create --keypoints 21 --classes 1 --class-names hand \
    --workspace projects --name demo3d --worker me \
    --model AnimalRTPose --scale N --date demo --analysis
```

Additional directories and config files created by `--analysis`:

```text
projects/demo3d-me-AnimalRTPose-N-demo/
├── configs/
│   ├── analysis.yaml       pose2d, calibrate, pose3d, filter, angles, render, and pipeline settings
│   └── cameras.yaml        written by calibrate, read by pose3d
├── sources/                images/, videos/, extracted/
└── analysis/
    ├── pose2d/             unfiltered/ and filtered/ 2D CSV tables, videos/
    └── pose3d/             2d-<state>/3d-<state>/<clip>.csv, <clip>-report.json, angles/, videos/
```

To upgrade an existing custom model-only project in the GUI, select **Tools → Enable pose analysis for this project** (one-way operation; disabled for public benchmarks).

### 2. Run ChArUco calibration

Provide one ChArUco image folder or video per camera:

```bash
animalpose-cli calibrate \
    --view camA=frames/camA --view camB=frames/camB --view camC=frames/camC \
    --board-squares 10x7 --square-size 22 --marker-size 16.5 \
    --output configs/cameras.yaml --report calibration_report.csv
```

| Option | Description |
|---|---|
| `--view camera=path` | Repeat once per camera; accepts an image directory or video |
| `--board-squares 10x7` | ChArUco board squares (`columns x rows`) |
| `--square-size` / `--marker-size` | Printed square and marker lengths (mm) |
| `--dictionary` | ArUco dictionary (default `DICT_4X4_50`) |
| `--frame-step` / `--max-frames` | Video sampling stride and per-view frame limit |
| `--min-corners` | Minimum detected corners per usable frame (default `12`) |
| `--intrinsic-frames` | Frames used for lens calibration (default `60`) |
| `--intrinsic-model` | `brown` (default), `fisheye`, `none` (pinhole), or `auto` (chooses by 2D reprojection RMS) |
| `--intrinsics-from` | Reuse intrinsics and distortion from an existing `cameras.yaml` |
| `--anchor` | Camera defining the world origin (default: first `--view`) |
| `--world-unit mm\|cm\|m` | Output coordinate unit (default `mm`) |
| `--sync hardware\|software\|unknown` | Sync mode recorded in `cameras.yaml` |
| `--report` | Optional CSV report path summarizing per-camera calibration metrics |
| `--force` | Overwrite an existing `cameras.yaml` |

Calibration performs joint bundle adjustment across all views (`--skip-joint` uses the PnP median instead). `--holdout` (default `0.2`) reserves frames for out-of-sample error reporting. Capture the board across diverse tilts and positions throughout the capture volume.

### 3. Check calibration and sync

Review the console summary and `calibration_report.csv` from step 2: if one camera shows a much larger held-out reprojection error than the others, verify its detected corners, lens model, and square size.

Then check temporal alignment across views with `pose3d --check-sync`:

```bash
animalpose-cli pose3d --config configs/analysis.yaml --check-sync
```

If a confident non-zero frame offset is detected, `pose3d` stops and asks you to add `sync.offsets.<camera>` to `configs/cameras.yaml`. Finally, confirm 3D alignment visually after rendering in step 5.

### 4. Generate 2D predictions and triangulate

Run `pose2d` on the project videos under `sources/videos/`:

```bash
animalpose-cli pose2d --config configs/analysis.yaml
animalpose-cli pose2d --config configs/analysis.yaml --clips hand_0
animalpose-cli pose2d --config configs/analysis.yaml --render-2d
```

Then run `pose3d`, which reads `analysis/pose2d/<state>/` according to `common.filtered_2d` in `configs/analysis.yaml` and writes outputs under `analysis/pose3d/2d-<state>/`:

| Path | Contents |
|---|---|
| `3d-unfiltered/<clip>.csv` | `frame`, `instance`, and per-keypoint `x`, `y`, `z`, `err`, `conf` (rejected points left empty) |
| `3d-unfiltered/<clip>-report.json` | Calibration snapshot, thresholds, sync check, summary stats, and `association_stats` |
| `3d-filtered/<clip>.csv` | Smoothed 3D table written by `filter-3d` (or automatically when `common.filtered_3d: true`) |

```bash
animalpose-cli pose3d --config configs/analysis.yaml
animalpose-cli pose3d --config configs/analysis.yaml --clips hand_0 hand_1
animalpose-cli pose3d --config configs/analysis.yaml --association epipolar
animalpose-cli pose3d --config configs/analysis.yaml --check-sync --no-refine
animalpose-cli pose3d --config configs/analysis.yaml --render-3d
```

Triangulation processes frames in batched blocks of 2048 frames. `numpy` is the default backend; `numba` (`pose3d-numba`) and `jax-gpu` (`pose3d-jax`) accelerate very large blocks. Each point is triangulated across all views, views exceeding `--reprojection-threshold` are dropped down to `min_views`, and `--no-refine` skips the nonlinear least-squares polish. On a typical 200-frame, 17-keypoint sequence, triangulation takes on the order of seconds (faster with `--no-refine`).

In Python (`reconstruct_project`), `views={camera: path}` can override individual camera CSV paths.

#### Associating instances across cameras

- **`index` (default)**: pairs the *n*-th detection from each camera. Valid only for single-animal recordings.
- **`epipolar`**: matches detections by Sampson epipolar distance capped by `--max-sampson` (default `25.0` px).

`reconstruct_project()` returns the `report` dictionary (without per-frame `view_indices`). In `<clip>-report.json`, `association_stats` is `null` for `index` mode and contains clip-wide `max_sampson_px`, `matched_instances`, and `unmatched_instances` for `epipolar` mode.

### 5. Visualize and compute joint angles

```bash
animalpose-cli render-2d --config configs/analysis.yaml
animalpose-cli render-3d --config configs/analysis.yaml --clips hand_0 --plot analysis/pose3d/trajectory.png
animalpose-cli render-combined --config configs/analysis.yaml
animalpose-cli angles --config configs/analysis.yaml
```

| Output | Command | Path |
|---|---|---|
| 2D overlay video per camera | `render-2d` | `analysis/pose2d/<2d_state>/videos/<clip>_<cam>.mp4` |
| 3D skeleton video | `render-3d` | `analysis/pose3d/2d-<2d_state>/3d-<3d_state>/videos/<clip>.mp4` |
| Stacked camera views + 3D view | `render-combined` | `analysis/pose3d/2d-<2d_state>/3d-<3d_state>/videos/<clip>-combined.mp4` |
| Trajectory PNG (one instance) | `render-3d --plot` | Path passed to `--plot` (pass `--clips` to avoid overwriting across clips) |
| Joint angles CSV | `angles` | `analysis/pose3d/angles/2d-<2d_state>/3d-<3d_state>/<clip>.csv` |

`common.filtered_2d` and `common.filtered_3d` in `configs/analysis.yaml` select which state every downstream command reads and writes. `render-3d` supports `--stride`, `--fps`, `--revolve`, `--azimuth`, `--elevation`, `--view-camera`, and `--zoom`. `render-combined` stacks the rendered camera videos above the `render-3d` video (run `render-2d` and `render-3d` first).

### Using the GUI

For projects with `analysis: true`, the **Pose Analysis Pipeline** tab displays a camera table (double-click to pick calibration folders/videos and 2D CSV prediction tables) and five stage buttons (`Run calibration`, `2D`, `Run 3D reconstruction`, `Render`, and `Run` for `pipeline`). Right-click any button to edit stage options. The tab executes the same CLI commands and streams live logs.

## Citation

If you use the 3D stage, cite the toolbox along with [Wu et al. 2022](https://doi.org/10.1016/j.engappai.2022.104667) (motion-parameter formulation) and [Wu et al. 2024](https://doi.org/10.1109/JSEN.2024.3374236) (visual perception system). See [Citation](citation.md).
