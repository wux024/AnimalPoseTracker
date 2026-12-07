# 1. Annotate a few frames and export labels

Label a short clip with the annotator and leave the result where training will find it. A
minute of footage is enough to see whether the labels are right — the one-stage family needs
less data than most people expect.

This page assumes the project exists already; [Create the project
first](#create-the-project-first) is the one command that makes it, and the
place to record the keypoint count the annotator will show you.

## Picking the frames worth labeling

Frames go into `datasets/images/<split>/` of your project (`train` to learn from, `val` to
score against), or start in `sources/extracted/` if extracted from video in `animalposetracker`. Uniform sampling is fine for a first pass; after that, label what the model
gets wrong, not what it already does well. Ten frames that cover the pose variety beat a
hundred frames of one posture.

## Boxes, classes, and keypoints

```bash
animalpose-annotator
```

Use **Open Configure File** to pick `configs/dataset.yaml` (or `project.yaml`) and **Open File Folder** to pick the images directory. Per animal:

1. **Box** — select **DrawBBox**, click one corner, then click the opposite corner for a tight rectangle. Padding is added by the trainer, not by you.
2. **Class** — pick from the list the dataset descriptor defines (editable in the sidebar if needed).
3. **Keypoints** — select **DrawPoint** and place landmarks in the order the sidebar shows (use the **Visible** dropdown for `Visible`, `Occluded`, or `Invisible`). Click **DrawLine** to draw the skeleton from `configs/dataset.yaml`, then **SaveLabel** to save `<image_stem>.json` beside the image.

The full window walkthrough is in [Annotator GUI](../../gui/annotator_GUI.md); this page focuses on
where the output lands.

## The YOLO and COCO layouts

From the saved `<image_stem>.json` files, use **Export → Export YOLO Format** or **Export → Export COCO Format** in the annotator (or **Start Create Datasets** in `animalposetracker` to split into `datasets/`):

| Format | Layout |
|---|---|
| YOLO-Pose | one `.txt` per image under `datasets/labels/<split>/` |
| COCO | one `annotations/<split>.json` per split; a bare `file_name` joins the split's image folder, while a name with folder parts is relative to the dataset root |

`create` detects the format from the dataset root (`annotations/*.json` resolves to COCO),
or you can pin it with `--annotation-format`. Both describe the same annotations; COCO is easier to
diff, while YOLO is easier to move around.

## Checking the labels

```bash
animalpose-cli load .
```

`load` re-reads the project and reports the keypoint count, the class list, the instances
per split, and the detected annotation format. A label file whose keypoint count disagrees
with `kpt_shape` fails here rather than mid-training — run this after every labeling
session, not just the first.

## Where to go next

- [2. Train and validate from Python](02_train_and_validate.md) — run a short training pass on the labels you just created.
- [Labeling guide](../../beginner-guides/labeling.md) — labeling practices in more detail.
