# The records file

Every `animalpose-inferencer` run writes `engine/inference/records.json` (and `animalpose-cli infer --records <path>` writes the same format). It is the run's structured result: the video
is a rendering of it, not the other way around.

## Schema

The file uses **JSON Lines (NDJSON)** — one JSON object per frame, separated by newlines:

```json
{"frame": 0, "predictions": [{"bbox_xyxy": [120.0, 88.0, 310.0, 260.0], "score": 0.93, "class_id": 0, "class_name": "mouse", "keypoints": [[210.0, 150.0, 0.91], [214.0, 132.0, 0.88]], "track_id": 1, "age": 1, "hits": 1, "is_confirmed": true, "embedding": null}]}
```

| Field | Meaning |
|---|---|
| `frame` | 0-based frame index in the source |
| `predictions` | one dictionary per detected instance in that frame (`[]` when none) |
| `bbox_xyxy` | `[x1, y1, x2, y2]` in source pixels, or `null` |
| `score` | detection confidence |
| `class_id` | 0-based class index into the configured `names` |
| `class_name` | class label string |
| `keypoints` | `[[x, y, conf], ...]` (or `[[x, y], ...]` if unscored), one entry per configured keypoint |
| `track_id`, `age`, `hits`, `is_confirmed`, `embedding` | present only when tracking is enabled (`embedding` is an L2-normalized vector when ReID is active, otherwise `null`) |

## Tracking IDs

`track_id` is assigned by the tracker, not the model. Two consequences:

- a track that is lost and reacquired gets a new ID, so the same animal can appear under multiple IDs in a
  long sequence;
- replaying the records with another tracker renumbers them — the IDs mean nothing outside the
  run that produced them.

## Reading records

```python
import json

with open("engine/inference/records.json", encoding="utf-8") as handle:
    records = [json.loads(line) for line in handle if line.strip()]
for entry in records:
    for instance in entry["predictions"]:
        points = instance["keypoints"]
```

Because each line is an independent JSON object in frame order, an interrupted run leaves every completed frame readable and another process can tail the file live.

## Replaying and offline filtering

Tracking records can be replayed with another tracker via `animalposetracker.inference.workflows.track_frame_predictions` without re-running inference. Offline temporal smoothing (`animalpose-cli filter-2d` and `filter-3d`) operates on the CSV tables written by `pose2d` and `pose3d` (`analysis/pose2d/unfiltered/<clip>_<cam>.csv`), leaving live `records.json` untouched.
