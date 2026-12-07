# Annotator GUI

`animalpose-annotator` is the labeling window: it draws boxes, assigns classes, places
keypoints, and builds or applies the skeleton, saving per-image annotations and exporting YOLO-Pose or COCO datasets.

## What the window is for

- Label a handful of frames per behavior — the one-stage family needs less data than most
  people expect.
- Fix individual frames the model gets wrong, without leaving the project.
- Export the same set of labeled frames to YOLO-Pose TXT, COCO JSON, or both.

It does not train, predict, or export models; the workspace and the CLI handle those stages.

## Table of contents

| Page | Covers |
|---|---|
| [Basic usage](annotator/basic_usage.md) | launch, load images, draw a box, place keypoints, save |
| [Classes, skeleton and multi-instance](annotator/advanced_usage.md) | class list, skeleton editing, several animals per frame |
| [Reviewing and exporting labels](annotator/review_and_export.md) | the review loop, corrections, YOLO and COCO export |
