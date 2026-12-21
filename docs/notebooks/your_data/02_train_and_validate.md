# 2. Train and validate

Run a short training and validation cycle from a Python script using `AnimalPoseTrackerProject`. Everything written under `projects/mice-me-AnimalRTPose-N-demo/` matches the CLI layout.

## Load the project and configure a run

Run from the workspace directory containing `projects/`:

```python
from animalposetracker.project.api import AnimalPoseTrackerProject

project = AnimalPoseTrackerProject()
project.load_project_config("projects/mice-me-AnimalRTPose-N-demo/project.yaml")

project.set_runtime_value("train.training.epochs", 20)
project.set_runtime_value("train.training.batch_size", 8)
project.set_runtime_value("train.run.pretrained", False)  # or place pretrained weights in pretrained/
project.save_configs("runtime")
```

Note that `project.train()` automatically downloads missing pretrained checkpoints when `train.run.pretrained` is `True`. Setting it to `False` trains from scratch for offline runs.

## Start training

`project.train()` spawns a training subprocess and returns immediately. Wait for completion with `project.process.wait()`:

```python
project.train()
exit_code = project.process.wait()
print("Training exited with code:", exit_code)
```

Exit code `0` indicates normal completion, including early stopping when `early_stopping_patience` is reached. Training events are appended to `engine/train/training.jsonl` (including `started`, `optimizer`, `batch`, `validation`, `epoch_end`, and `finished`).

## Inspect epoch metrics

```python
import json
from pathlib import Path

log_path = Path("projects/mice-me-AnimalRTPose-N-demo/engine/train/training.jsonl")
for line in log_path.read_text(encoding="utf-8").splitlines():
    event = json.loads(line)
    if event.get("event") == "epoch_end":
        print(event["epoch"], event.get("metrics"))
```

Check that losses trend downward and validation metrics improve before scaling up epochs. Summary tables and plots are written to `engine/train/training.csv` and `engine/train/results.png`.

## Validate `best.pt`

```python
project.evaluate()
project.process.wait()

metrics_path = Path("projects/mice-me-AnimalRTPose-N-demo/engine/val/metrics.json")
print(metrics_path.read_text(encoding="utf-8"))
```

`metrics.json` records aggregate scalar metrics for `best.pt` (`YOLO/AP`, `AP50`, `AP75`, `P`, `R` by default, or `COCO/AP`/`AR` when `best_metric: COCO/AP`, plus `PCK`, `AUC`, `EPE`, `RMSE`, and EPE percentiles `p50` to `p99`). No per-keypoint breakdown is emitted.

## Resume from a checkpoint

```python
project.resume("engine/train/weights/last.pt")  # resolved relative to project_path
project.process.wait()
```

After evaluating your initial model, continue to [3. Predict and export](03_predict_and_export.md), or add labeled failure frames and retrain following Phase 5 of the [User guide](../../main-workflows/user-guide.md).
