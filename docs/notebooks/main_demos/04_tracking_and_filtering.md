# Tracking and filtering a recorded sequence

Take a recorded video sequence, attach identities
across frames with the live tracker, or smooth offline 2D keypoint tables. Tracking and filtering operate on saved predictions,
so changing the tracker or filter does not require retraining or re-exporting.

## The six trackers

`animalpose-cli infer --tracker` (and `create_tracker()` in Python) accepts six algorithms, all reading per-frame detections:

| Tracker | Behavior | When it helps |
|---|---|---|
| `bytetrack` | IoU association with a motion model | the default; fast and predictable |
| `botsort` | IoU plus appearance features | animals that cross or stop |
| `ocsort` | observation-centric association | long occlusions |
| `deepocsort` | OCSort with appearance | crowded scenes |
| `fasttrack` | lightweight IoU association | many short tracks |
| `tracktrack` | tracking-through-time association | dense, continuous motion |

Core tuning flags are shared across trackers: `--track-track-buffer` (frames a lost track
survives), `--track-match-thresh` (association cost), `--track-new-track-thresh` (birth), and
`--track-min-track-len` (pruning).

## Steps

### 1. Track a video with `infer`

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source videos/camA.mp4 --tracker bytetrack \
    --records camA-tracked.jsonl --output camA-tracked.mp4
```

Each run gets a fresh tracker instance, so track IDs are local to that video — ID 3 in one
file is not ID 3 in another. Every line in `camA-tracked.jsonl` is a JSON object `{"frame": N, "predictions": [...]}` whose detections carry `bbox_xyxy`, `score`, `class_id`, `class_name`, `keypoints`, and `track_id` (plus `age`, `hits`, `is_confirmed`, `embedding`).

### 2. Predict and filter offline tables (`pose2d` + `filter-2d`)

In an `--analysis` project with videos placed under `sources/videos/`:

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt
animalpose-cli filter-2d --config configs/analysis.yaml --method median --window 7
```

| File | Contents |
|---|---|
| `analysis/pose2d/unfiltered/<clip>_<cam>.csv` | raw per-frame, per-instance keypoints and scores |
| `analysis/pose2d/filtered/<clip>_<cam>.csv` | temporally smoothed sequence written by `filter-2d` |

`median` is robust to single-frame outliers; `savgol` is smoother but can overshoot sharp
turns. The filter operates along time per `(source, instance)` trajectory and only
smooths detections that exist — it does not invent poses for missed frames.

### 3. Replay saved records with another tracker

Because records are plain data, you can re-associate a saved JSONL sequence (or a `pose2d` CSV table loaded with `read_prediction_table`) without
re-running the network:

```python
import json
from animalposetracker.inference.tracking import create_tracker
from animalposetracker.inference.workflows import track_frame_predictions

with open("camA-tracked.jsonl", encoding="utf-8") as handle:
    records = [json.loads(line) for line in handle if line.strip()]

tracker = create_tracker("ocsort")
tracked = [
    {"frame": entry["frame"],
     "predictions": track_frame_predictions(entry["predictions"], tracker, entry["frame"])}
    for entry in records
]
```

This is the same tracking code path `infer` uses; only the tracker changes. Try `ocsort` when
`bytetrack` loses an animal across an occlusion, or `botsort` when two animals cross.

## Where to go next

- [Multi-camera tracking](../../main-workflows/multi-camera-tracking.md) — carrying these
  identities into the 3D stage.
- [Pose analysis workflow](../../recipes/post.md) — the same chain from Python.
