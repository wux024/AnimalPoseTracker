# Video analysis and export

The last three tabs: **Predict**, **Export**, and — for 3D projects — **Pose Analysis Pipeline**.

## Predict

Pick a checkpoint, then run the stage: it processes every video under `sources/videos/` with
the same code as `animalpose-cli pose2d`. Images and dataset splits go through
`animalpose-cli predict` instead.

- `analysis/pose2d/unfiltered/hand_0_camA.csv` — per-frame keypoints and scores;
- rendered videos — the overlay, when the stage draws them;
- a `filtered/` sibling, when the stage runs `filter-2d`.

The stage shows how the model behaves on material it has never seen; `val` is the command
that prints a number comparable to the validation split.

## Export

Pick the format and the tab calls the same exporter the CLI uses. Each artifact lands with a
`.json` sidecar that records the preprocessing, NMS and class contract.

![Export configuration](../assets/screenshots/export.png)

The format list is the [deployment matrix](../recipes/DeploymentFormats.md); only the row you pick needs
its extra installed.

## The inferencer

For a deployed artifact, `animalpose-inferencer` runs it without a project:

```bash
animalpose-inferencer
```

It accepts an ONNX, OpenVINO, TensorRT, CoreML, CANN or OpenCV artifact, a camera, a video or
a stream, and writes `build/inference/records.json` plus a rendered video. The full guide is
[Inferencer](../live/gui/index.md).

## The Pose Analysis Pipeline tab

The tab appears only for a project created with the 3D option. Each row is a camera; double
click a cell to pick that camera's calibration folder or video and its predictions file. The
tab then runs `calibrate`, `pose3d` and `render-3d` with the live output in the page.

The commands it runs are the CLI's own — the tab only collects paths and numbers. What each
one does, and how to check the result, is in [3D AnimalPoseTracker](../Overviewof3D.md).
