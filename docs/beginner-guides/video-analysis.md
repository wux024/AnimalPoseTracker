# Video analysis and export

The last three tabs: **Inference Source**, **Export Model**, and — for analysis projects — **Pose Analysis Pipeline**.

## Inference Source (`predict`)

Choose an image file or image directory with **Selection Source** (or leave it unset to evaluate the `test` split), then click **Start Inference**: it runs `animalpose-cli predict` with `engine/train/weights/best.pt` and writes:

- `engine/predict/coco.json` — predicted keypoints and scores in COCO format;
- `engine/predict/images/<stem>.jpg` — one rendered drawing per image.

For project videos under `sources/videos/`, run **2D** on the **Pose Analysis Pipeline** tab (or `animalpose-cli pose2d`), which writes:

- `analysis/pose2d/unfiltered/<clip>_<cam>.csv` — per-frame keypoints and scores;
- rendered overlay videos, when `--render-2d` (or `render-2d`) is enabled;
- a `filtered/` sibling table, when `filter-2d` (or `common.filtered_2d: true`) runs.

Both stages show how the model behaves on unseen material, while `val` computes benchmark metrics against a labeled split.

## Export Model

Pick the format and weights (**Selection model weights**), then click **Start Export** to invoke the same exporter the CLI uses. Each artifact is written alongside a
`.json` (or `metadata.json`) sidecar that records the preprocessing, NMS, and class contract.

![Export configuration](../assets/screenshots/export.png)

The format list matches the [deployment matrix](../recipes/DeploymentFormats.md); only the format you choose needs
its extra installed.

## The inferencer

For a deployed artifact, `animalpose-inferencer` runs it without a project:

```bash
animalpose-inferencer
```

It accepts an ONNX, OpenVINO, TensorRT, CoreML, CANN, or OpenCV artifact on a camera or video file (`animalpose-cli infer` also accepts stream URLs), and writes `engine/inference/records.json` (JSON-lines) plus `engine/inference/output.avi` when **Save Video** is enabled. The full guide is
[Inferencer](../live/gui/index.md).

## The Pose Analysis Pipeline tab

The tab appears for projects with `analysis: true`. Each row in the camera table represents one view; double-click
a cell to pick that camera's calibration folder or video and its 2D predictions file. Five stage buttons drive the offline analysis pipeline — **Run calibration** (`calibrate`), **2D** (`pose2d`), **Run 3D reconstruction** (`pose3d`), **Render** (`render-3d`, or right-click to choose `2d`, `3d`, `combined`, or `all`), and **Run** (`pipeline`) — with right-click option dialogs on each button and live log output on the page.

The commands it runs are the CLI's own — the tab simply collects paths and parameters. What each
stage does, and how to check the result, is covered in [3D AnimalPoseTracker](../Overviewof3D.md).
