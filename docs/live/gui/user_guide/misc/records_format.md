# Records format

Both `animalpose-cli infer --records <path>` and `animalpose-inferencer` write detections in JSON Lines (NDJSON) format: one JSON object per frame.

In standalone `animalpose-inferencer`, the default output file is `engine/inference/records.json` relative to the current working directory.

## Line schema

```json
{"frame": 0, "predictions": [{"bbox_xyxy": [12.3, 45.6, 180.2, 210.4], "score": 0.94, "class_id": 0, "class_name": "mouse", "keypoints": [[50.1, 80.2, 0.98], [62.4, 91.0, 0.95]], "track_id": 1, "age": 1, "hits": 1, "is_confirmed": true}]}
```

Fields per detection:

- `bbox_xyxy`: `[x1, y1, x2, y2]` in source-image pixels.
- `score`: instance confidence score.
- `class_id`, `class_name`: integer class ID and name from the config YAML.
- `keypoints`: list of `[x, y, score]` triples in source-image pixels.
- Optional tracking fields (added when `--tracker` is enabled): `track_id`, `age`, `hits`, `is_confirmed`, and (when ReID is enabled) L2-normalized `embedding`.

## Write behavior

Both `animalpose-cli infer` and `animalpose-inferencer` buffer frame records in memory and write the JSONL file once at the end of the run. Interrupting a CLI run before completion does not flush partial records.

## Reusing records in Python

Pass each frame's `predictions` list to `animalposetracker.inference.workflows.track_frame_predictions` to test different trackers or hyperparameters without re-running pose inference.
