# Annotator: basic usage

## Launch and load

```bash
animalpose-annotator
```

Use **Open Configure File** to select the project's `configs/dataset.yaml` (or `project.yaml`) and **Open File Folder** to choose the images directory.
The window lists every image in the folder and loads any `<image_stem>.json` annotations already saved alongside them.

https://github.com/user-attachments/assets/7d820fbe-390e-4387-9678-ac229e930cda

## Navigate images

| Action | Control |
|---|---|
| next / previous image | **NextFrame** / **PreviousFrame** toolbar buttons |
| zoom | scroll wheel (`0.1×`–`10.0×`, centered on cursor) |
| cancel active box or skeleton edge | `Esc` |
| return to selection / view mode | **NoLabel** toolbar button |

The frame counter and file name are shown in the window, making it easy to confirm which image is currently open.

## Draw a box

1. Pick the **DrawBBox** tool on the left toolbar and select the target class in the sidebar (single-class projects can leave the default).
2. Click one corner of the animal, move the cursor to preview the rectangle, and click the opposite corner to finish (boxes `5 px` or smaller are ignored, and `Esc` cancels). Keep the box tight: padding is added
   by the trainer, not by the label.

## Place keypoints

1. Pick the **DrawPoint** tool.
2. Click each landmark in sequence. The active keypoint selector in the sidebar advances automatically after every click.
3. For an occluded or out-of-frame landmark, set the **Visible** dropdown (`Visible`, `Occluded`, or `Invisible`) before placing — selecting `Invisible` records `[0, 0, 0]` immediately and advances to the next keypoint rather than forcing a guessed coordinate.
4. Click **DrawLine** to connect placed keypoints using the configured skeleton, or **BuildSkeleton** to click two placed keypoints and add a new edge to the skeleton configuration.

https://github.com/user-attachments/assets/a22b28df-4b12-48b0-a087-4ab07f6ea17f

## Save

Click **SaveLabel** to write `<image_stem>.json` next to the current image (**DeleteLabel** clears the current image's annotations). When the folder is finished, use **Export → Export YOLO Format** (`yolo_format/<stem>.txt`) or **Export → Export COCO Format** (`coco_format/coco_format.json`), or click **Start Create Datasets** in `animalposetracker` to convert and split the folder directly into `datasets/`.

Saving is per image, so an interrupted session affects only unsaved edits on the currently open frame (closing the window prompts to save if unsaved changes are detected).
