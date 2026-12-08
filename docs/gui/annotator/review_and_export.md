# Reviewing and exporting labels

## The review loop

Label a few frames, train briefly, predict on the same frames, and inspect the difference. The
frames where the skeleton is visibly off are worth relabeling — that loop raises
accuracy faster than labeling more easy frames.

The practical order:

1. label 20–40 frames across the behaviors you care about;
2. train 50 epochs and run `val`;
3. predict on the labeled frames and inspect the rendered drawings;
4. relabel the frames where the prediction disagrees with the animal;
5. retrain with `--pretrained engine/train/weights/best.pt` and `--freeze N` to freeze the early layers.

## Correcting labels

Open the same image in the annotator. In **Label Information View**, right-click an individual keypoint, skeleton connection, or target and choose **Delete**, then place the corrected keypoint with **DrawPoint** (or redraw the target with **DrawBBox**) and click **SaveLabel**. Saving overwrites that
image's `<stem>.json` annotation list, so there is no undo history across saves.

When a box is wrong rather than a single keypoint, delete the target and draw it again: a misaligned box leaves keypoints outside the crop boundary that top-down training uses.

## YOLO export

**Export → Export YOLO Format** converts the saved `<stem>.json` files in the current folder into `yolo_format/<stem>.txt` — one line per instance, 0-based class ID followed by the
normalized `[cx, cy, w, h]` box and keypoint coordinates (boxless annotations are skipped). In `animalposetracker`, **Start Create Datasets** runs this conversion automatically (when `Save YOLO Format` is active) and splits the files into `datasets/labels/<split>/`.

## COCO export

**Export → Export COCO Format** merges all `<stem>.json` files in the current folder into `coco_format/coco_format.json` (with **Start Create Datasets** in `animalposetracker` writing per-split files under `datasets/annotations/{train,val,test}.json` when `Save COCO Format` is checked). Instances are written with pixel coordinates and 1-based category IDs. Each image's `file_name` is the bare
filename, which the trainer joins onto the split's image folder; a relative subpath is
resolved against the dataset root instead.

Both formats are read directly by the trainer.

## Consistency checks

Before a long run, check the three things that break training:

| Check | How |
|---|---|
| keypoint count | `animalpose-cli load .` checks `kpt_shape` against the labels |
| split pairing | **Check Datasets** on the **Extract and Label Frames** tab verifies every split image has a non-empty label file, and `animalpose-cli load .` reports counts per split |
| class IDs | a label referencing a class outside the descriptor fails at `load` |

The window and the CLI read the same files, so a problem found in one is visible in the other.
