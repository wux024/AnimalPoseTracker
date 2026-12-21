# 1. Annotate and export

Label an initial set of 20 to 40 diverse frames in `animalpose-annotator`, then export annotations into the project's `datasets/` directory.

If you have not created the project yet, follow [Create the project first](../your_data.md#create-the-project-first).

## Launch the annotator

```bash
animalpose-annotator
```

1. Click **Open Configure File** and open `projects/mice-me-AnimalRTPose-N-demo/configs/dataset.yaml`.
2. Click **Open File Folder** and select your extracted frames folder (`sources/extracted/`).

Select frames spanning varied postures, lighting, and viewpoints. Diverse examples improve early model generalization more than repetitive frames of a single pose.

## Draw instances

1. Click **DrawBBox** and drag a tight bounding box around each animal (training applies padding automatically).
2. Click **DrawPoint** and place each keypoint in order.
3. Set visibility in the **Visible** dropdown:
   - **Visible** (`v=2`): clearly visible.
   - **Occluded** (`v=1`): present but obscured; place an estimated coordinate (still scored).
   - **Invisible** (`v=0`): absent or out of frame; automatically recorded as `[0, 0, 0]` and excluded from scoring.
4. Click **SaveLabel** to write `<stem>.json` next to the image (or **NoLabel** for empty frames).

Add skeleton edges with **BuildSkeleton** once keypoints are placed on a representative frame.

## Export and split

Option A (split directly inside the project): open `animalposetracker`, load `project.yaml`, set the train/val/test ratios (default `0.8 / 0.1 / 0.1`), and click **Start Create Datasets** (writes `datasets/labels/<split>/`, and optionally `datasets/annotations/{train,val,test}.json` if **Save COCO Format** is checked).

Option B (export beside the images): in `animalpose-annotator`, use **Export → Export YOLO Format** or **Export → Export COCO Format**.

## Verify

```bash
cd projects/mice-me-AnimalRTPose-N-demo
animalpose-cli load .
```

`load` checks `project.yaml` and `configs/{dataset,model,engine}.yaml` and reports paths, class count, `kpt_shape`, and non-default overrides. It does not inspect individual image or label files. For YOLO splits, click **Check Datasets** in `animalposetracker` to confirm every image/label pair under `datasets/labels/`.

Next: [2. Train and validate](02_train_and_validate.md).
