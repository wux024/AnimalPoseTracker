# Tracking and filtering

Online tracking associates detections across frames during live inference; offline temporal filtering smooths 2D or 3D CSV keypoint tables after prediction.

## Online trackers

Six algorithms are available via `--tracker <name>` on `animalpose-cli infer` and through `animalposetracker.inference.tracking`:

- `bytetrack`
- `botsort` (supports optional ReID via `--track-with-reid --track-model`)
- `ocsort`
- `deepocsort` (supports optional ReID via `--track-with-reid --track-model`)
- `fasttrack`
- `tracktrack`

Shared CLI tuning flags: `--track-track-buffer`, `--track-match-thresh`, `--track-new-track-thresh`, and `--track-min-track-len`.

## Steps

### 1. Run live inference with tracking

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source path/to/video.mp4 \
    --tracker bytetrack --trail-length 30 \
    --output tracked.mp4 --records tracked.jsonl
```

Each line in `tracked.jsonl` is a JSON object containing `frame` and `predictions`. Tracked detections include `bbox_xyxy`, `score`, `class_id`, `class_name`, `keypoints`, `track_id`, `age`, `hits`, `is_confirmed`, and (when ReID is enabled) `embedding`.

### 2. Replay another tracker from Python

Because tracking operates on detection records rather than image frames, you can test another tracker without re-running the pose model:

```python
import json
from pathlib import Path
from animalposetracker.inference.tracking import create_tracker
from animalposetracker.inference.workflows import track_frame_predictions

tracker = create_tracker("ocsort")
for line in Path("tracked.jsonl").read_text(encoding="utf-8").splitlines():
    entry = json.loads(line)
    updated = track_frame_predictions(entry["predictions"], tracker, entry["frame"])
    # `updated` contains detections annotated with the new track_id values
```

### 3. Smooth offline 2D CSV tables

In an `--analysis` project, `filter-2d` smooths `analysis/pose2d/unfiltered/<clip>_<cam>.csv` and writes `analysis/pose2d/filtered/<clip>_<cam>.csv` without altering the unfiltered file or filling missing detections:

```bash
animalpose-cli pose2d --config configs/analysis.yaml --weights engine/train/weights/best.pt
animalpose-cli filter-2d --config configs/analysis.yaml --method savgol --window 5 --polyorder 2
```

To read a `pose2d` CSV table back into per-frame Python dictionaries, import `read_prediction_table`:

```python
from animalposetracker.postprocessing.prediction_table import read_prediction_table

records = read_prediction_table("analysis/pose2d/filtered/hand_0_camA.csv")
```

Set `common.filtered_2d: true` in `configs/analysis.yaml` so `pose3d` and `render-2d` read the filtered tables.

Further reading: [Multi-camera tracking](../../main-workflows/multi-camera-tracking.md) and [Pose analysis workflow](../../recipes/post.md).
