# Pose analysis workflow

Prediction, smoothing and 3D reconstruction are separate stages, and each one reads what the
previous one wrote. That is what lets a re-filter happen without touching the weights, and a
re-triangulation happen without re-decoding the videos.

## Videos: pose2d → filter-2d → pose3d

```bash
animalpose-cli pose2d              # every video under sources/videos
animalpose-cli filter-2d           # optional smoothing
animalpose-cli pose3d              # smoothed input: common.filtered_2d in configs/analysis.yaml
```

`pose2d` writes one row per frame and instance: `source, frame, instance, bbox_*, score,
kp{i}_x/y/conf`. A frame without a detection keeps a placeholder row (`instance = -1`), so
frame numbers stay addressable and the table never shifts against the video.

`filter-2d` smooths each trajectory — the `(source, instance)` pair — along time, with
`median` for spikes or `savgol` for drift, and writes a sibling table instead of overwriting:
`analysis/pose2d/unfiltered/hand_0_camA.csv` becomes `analysis/pose2d/filtered/hand_0_camA.csv`. `pose3d --filtered`
reads the smoothed state; without the flag it reads the raw one, so the two triangulations
never collide.

Tables are independent work, so `filter-2d` and `filter-3d` run one worker process per table
and smooth the cameras of a recording at the same time. `--workers 1` keeps everything in one
process.

## Images and dataset splits

`predict` owns those — it walks an image, a directory or a glob and writes COCO:

```bash
animalpose-cli predict --source photos/ --split test
```

It writes `build/predict/images/` and `build/predict/coco.json`. It takes no tracker and
no filter: smoothing belongs to the table chain above.

## Tracking while running

Tracking also exists in the live engine, applied to the stream rather than to a table:
`animalpose-cli infer --tracker bytetrack`, with an `infer.yaml` supplying the default.
Configuring it there does not affect the offline tables, and vice versa.

## Synchronized multi-camera 3D

With one table per synchronized camera, load the calibrations as `CameraCalibration` objects
or mappings and hand the tables to `project.triangulate()`:

```python
from animalposetracker.analysis.pose3d import CameraCalibration

cameras = {
    "left": CameraCalibration.from_mapping(left_calibration),
    "right": CameraCalibration.from_mapping(right_calibration),
    "top": CameraCalibration.from_mapping(top_calibration),
}

results_3d = project.triangulate(
    predictions_by_camera={
        "left": "analysis/pose2d/analysis/pose2d/unfiltered/hand_0_camA.csv",
        "right": "analysis/pose2d/unfiltered/hand_0_camB.csv",
        "top": "analysis/pose2d/unfiltered/hand_0_camC.csv",
    },
    cameras=cameras,
    source_by_camera={
        "left": "videos/hand_0_camA.mp4",
        "right": "videos/hand_0_camB.mp4",
        "top": "videos/hand_0_camC.mp4",
    },
)
```

Each entry may be a table path or a list of prediction records. The API requires matching
frame indices and camera IDs. With one animal per camera it assigns the shared identity
`animal_0`; for several animals pass an explicit `identity_map`, for example
`{"left": {1: "mouse_a"}, "right": {4: "mouse_a"}}`, to map camera-local instance indices onto
the same animal. The result holds one `TriangulationSequence` per identity: XYZ coordinates,
confidence, reprojection error, view counts and inlier cameras.

The stage assumes camera synchronization, calibration and cross-camera identity
correspondence are already available; it does not estimate them.
