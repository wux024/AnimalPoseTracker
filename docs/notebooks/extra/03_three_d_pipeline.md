# Full 3D pipeline

From a bare rig to a rendered 3D sequence: create a 3D project, calibrate with a ChArUco
board, triangulate the 2D records, and check the result visually. Two or more synchronized
cameras are required — one camera cannot produce a 3D point.

## Steps

### 1. Create the 3D project

```bash
animalpose-cli create --keypoints 21 --classes 1 --class-names hand \
    --workspace projects --name demo3d --worker me \
    --model AnimalRTPose --scale N --date demo --analysis
cd projects/demo3d-me-AnimalRTPose-N-demo
```

`--analysis` adds `configs/analysis.yaml`, `configs/cameras.yaml` (written by `calibrate`, read by `pose3d`), `sources/`, and
`analysis/{pose2d,pose3d}/`. Packaged public-benchmark descriptors cannot be combined with `--analysis` — they ship no multi-camera
capture, so there is nothing to calibrate against.

### 2. Calibrate the rig

Print a ChArUco board, measure the printed board (the square size sets the world scale), move it
through the shared view of all cameras, and run:

```bash
animalpose-cli calibrate \
    --view camA=frames/camA --view camB=frames/camB --view camC=frames/camC \
    --board-squares 10x7 --square-size 22 --marker-size 16.5 \
    --output configs/cameras.yaml
```

Pass one `--view` per camera (an image folder or a video each). The fit runs a joint bundle
adjustment across all views; `--holdout` (default 0.2) holds frames back so the reported
error is honest. Check that number before going further: a camera whose held-out
reprojection error is an order of magnitude above the others usually means a mis-detected
board or a wrong square size. Re-running on the same rig later can reuse the lens fit with
`--intrinsics-from configs/cameras.yaml`.

### 3. Predict 2D keypoints per camera

Place synchronized camera videos under `sources/videos/` named `<clip>_<cam>.mp4` (for example `hand_0_camA.mp4`, `hand_0_camB.mp4`, `hand_0_camC.mp4`) and run:

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt
```

`pose2d` writes one CSV table per camera into `analysis/pose2d/unfiltered/<clip>_<cam>.csv` (and optionally runs `filter-2d` when `common.filtered_2d: true`). `pose3d` scans that folder and groups views by clip name automatically (use `--detector-weights` when running `AnimalViTPose`).

### 4. Triangulate

```bash
animalpose-cli pose3d --config configs/analysis.yaml --association epipolar
```

`--association index` (the default) pairs the n-th detection of every camera and is only
valid with one animal per frame; `epipolar` matches by the epipolar constraint,
so a dropped detection or two animals crossing cannot swap identities. Frames are solved in
blocks of 2048 — one batched call per block, not one SVD per joint — with outlier cameras
dropped and re-solved per joint. Outputs land under `analysis/pose3d/2d-<state>/3d-unfiltered/`:

| File | Contents |
|---|---|
| `<clip>.csv` | per-frame, per-instance 3D keypoints (`x`, `y`, `z`, `err`, `conf`; rejected points left empty) |
| `<clip>-report.json` | calibration snapshot, thresholds, sync check, and association statistics |

### 5. Render and inspect

```bash
animalpose-cli render-2d --config configs/analysis.yaml
animalpose-cli render-3d --config configs/analysis.yaml --revolve --plot analysis/pose3d/trajectory.png
animalpose-cli render-combined --config configs/analysis.yaml
```

`render-2d` draws the 2D skeletons onto each camera video (`analysis/pose2d/<state>/videos/<clip>_<cam>.mp4`), `render-3d` renders the 3D view (`analysis/pose3d/2d-<state>/3d-<state>/videos/<clip>.mp4`, plus an optional `--plot` trajectory PNG), and `render-combined` stacks the camera row above the 3D view (`<clip>-combined.mp4`) so you can verify calibration and triangulation frame by frame. (`animalpose-cli pipeline --config configs/analysis.yaml` runs the entire offline chain in one command.)

## Where to go next

- [3D AnimalPoseTracker](../../Overviewof3D.md) — the stage end to end with every option.
- [Multi-camera tracking](../../main-workflows/multi-camera-tracking.md) — the identity side
  of the pipeline.
