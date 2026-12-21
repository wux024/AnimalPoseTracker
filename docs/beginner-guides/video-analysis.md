# Video analysis and export

## Inference Source (prediction)

Open **Inference Source**, click **Selection Source** to pick images or a split, adjust thresholds (`confidence`, `iou`, `max_det`), and click **Start Inference**.

For images and dataset splits, `predict` writes `engine/predict/coco.json` and rendered images under `engine/predict/images/`. For project videos in an analysis project (`analysis: true`), run `pose2d` from the **Pose Analysis Pipeline** tab (or CLI) to generate `analysis/pose2d/unfiltered/<clip>_<cam>.csv`.

## Export Model

Open **Export Model**, click **Selection model weights** (typically `engine/train/weights/best.pt`), choose the target `format` and `bits` (`fp32`, `fp16`, or `int8`), and click **Start Export**.

Export runs the same exporter as `animalpose-cli export` and writes the artifact and sidecar metadata into `engine/export/`. Supported precision options depend on the target format; unsupported combinations fail with an error. See [Deployment formats](../recipes/DeploymentFormats.md) for the full table.

![Export Model tab](../assets/screenshots/export.png)

## Live inferencer

Launch the standalone inferencer window:

```bash
conda activate animalposetracker
animalpose-inferencer
```

Load an exported artifact (`.onnx`, `.engine`, `.mlpackage`, OpenVINO `.xml`, or CANN `.om`) and its configuration YAML (`configs/dataset.yaml` or a custom inference YAML), select the runtime engine (ONNX Runtime, OpenVINO, TensorRT, CoreML, CANN, or OpenCV DNN) and device, and open a camera or video file. Recorded runs write `engine/inference/records.json` (JSONL) and `engine/inference/output.avi` relative to the current working directory. See [Inferencer GUI](../live/gui/index.md).

## Pose Analysis Pipeline (analysis projects)

For projects with `analysis: true`, the **Pose Analysis Pipeline** tab displays the camera table (double-click column 1 to pick a calibration image directory or video, and column 2 to pick a 2D prediction `.csv` or `.json` file) and five action buttons: **Run calibration**, **2D**, **Run 3D reconstruction**, **Render**, and **Run** (full `pipeline`). Right-click any button to adjust its stage options. All buttons invoke the corresponding `animalpose-cli` commands and stream logs in place.
