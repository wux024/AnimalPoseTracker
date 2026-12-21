# Three-D pipeline

End-to-end multi-camera workflow: create an analysis project, calibrate with ChArUco frames, predict 2D tables, triangulate, filter, and render.

## Steps

### 1. Create an analysis project

```bash
animalpose-cli create --keypoints 21 --classes 1 --class-names hand \
    --workspace projects --name rig --worker me \
    --model AnimalRTPose --scale N --date demo --analysis
cd projects/rig-me-AnimalRTPose-N-demo
```

Packaged benchmark descriptors cannot be combined with `--analysis`.

### 2. Calibrate the rig

```bash
animalpose-cli calibrate \
    --view camA=frames/camA --view camB=frames/camB --view camC=frames/camC \
    --board-squares 10x7 --square-size 22 --marker-size 16.5 \
    --output configs/cameras.yaml --report calibration_report.csv
```

Default `--holdout` is `0.2`. To re-run calibration while reusing previously solved lens intrinsics and overwriting `configs/cameras.yaml`, pass `--intrinsics-from configs/cameras.yaml --force`.

### 3. Predict 2D keypoints for all camera videos

Place synchronized videos in `sources/videos/` named `<clip>_<cam>.mp4`, then run:

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt
```

Output tables are written to `analysis/pose2d/unfiltered/<clip>_<cam>.csv`. Optionally run `filter-2d` and set `common.filtered_2d: true` in `configs/analysis.yaml`.

### 4. Triangulate

```bash
animalpose-cli pose3d --config configs/analysis.yaml --association epipolar --check-sync
```

Triangulation processes frames in batched blocks of 2048 frames and writes `analysis/pose3d/2d-<state>/3d-unfiltered/<clip>.csv` (per-keypoint `x`, `y`, `z`, `err`, `conf`) and `<clip>-report.json`.

### 5. Filter and render

```bash
animalpose-cli filter-3d --config configs/analysis.yaml --method savgol --window 5 --polyorder 2
animalpose-cli render-2d --config configs/analysis.yaml
animalpose-cli render-3d --config configs/analysis.yaml --revolve --clips hand_0 --plot analysis/pose3d/trajectory.png
animalpose-cli render-combined --config configs/analysis.yaml
```

To execute the entire offline sequence in one command:

```bash
animalpose-cli pipeline --config configs/analysis.yaml
```

Reference: [Multi-camera 3D](../../Overviewof3D.md) and [Multi-camera tracking](../../main-workflows/multi-camera-tracking.md).
