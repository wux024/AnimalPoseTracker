# Annotator GUI

`animalpose-annotator` is the standalone labeling window for AnimalPoseTracker. It opens a project configuration (`configs/dataset.yaml` or `project.yaml`) and an image folder, writes per-image JSON labels alongside the images, and exports YOLO-Pose TXT or COCO Keypoints JSON.

Start with roughly 20 to 40 diverse frames spanning the behaviors and viewpoints you want to track, train an initial model, then add more labels around failure cases.

## Guides

| Page | Covers |
|---|---|
| [Basic usage](annotator/basic_usage.md) | Loading data, drawing boxes and keypoints, visibility flags, saving |
| [Advanced usage](annotator/advanced_usage.md) | Skeleton editing, overlapping instances, third keypoint channel |
| [Review and export](annotator/review_and_export.md) | Reviewing predictions, deleting bad labels, YOLO/COCO export, dataset checks |

## Launch

```bash
conda activate animalposetracker
animalpose-annotator
```

The annotator works on any image folder paired with `configs/dataset.yaml` (or a `project.yaml` defining classes, keypoints, and skeleton).
