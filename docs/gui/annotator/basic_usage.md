# Basic usage

## Open a project and image folder

```bash
conda activate animalposetracker
animalpose-annotator
```

1. Click **Open Configure File** and select `configs/dataset.yaml` (or `project.yaml`).
2. Click **Open File Folder** and select the directory containing images to label (such as `sources/extracted/`).
3. Move between frames using **NextFrame** and **PreviousFrame**. The status bar displays `Displaying: <filename>` for the active image.

<video controls width="100%" src="https://github.com/user-attachments/assets/49587bc3-4689-424c-bb52-415d030be3fd"><a href="https://github.com/user-attachments/assets/49587bc3-4689-424c-bb52-415d030be3fd">Watch demo video: Annotator setup and loading</a></video>

## Drawing controls

| Action | Control |
|---|---|
| Next / previous image | **NextFrame** / **PreviousFrame** |
| Mark image with no animals | **NoLabel** |
| Draw bounding box | **DrawBBox** |
| Place keypoint | **DrawPoint** |
| Draw skeleton edge | **DrawLine** |
| Add skeleton links from labeled points | **BuildSkeleton** |
| Save current image labels | **SaveLabel** |
| Delete selected instance | **DeleteLabel** (or right-click **Delete** in **Label Information View**) |
| Zoom canvas | Mouse wheel (`0.1x` to `10.0x`) |
| Cancel active drawing operation | `Esc` |

## Boxes, keypoints, and visibility

1. Select the class, click **DrawBBox**, and drag a tight box around the animal (training applies padding automatically). Boxes with both `|dx| <= 5` and `|dy| <= 5` pixels are ignored to filter accidental clicks.
2. Select the keypoint name, click **DrawPoint**, and click the landmark.
3. Choose the landmark visibility from the **Visible** dropdown:
   - **Visible** (`v=2`): clearly visible landmark.
   - **Occluded** (`v=1`): landmark present but hidden behind an object or another animal; place your best coordinate estimate.
   - **Invisible** (`v=0`): landmark absent or out of frame; automatically recorded as `[0, 0, 0]` so no coordinate needs to be guessed.
4. Click **SaveLabel** to write `<stem>.json` next to the image (or click **NoLabel** for empty frames). Closing the window with unsaved edits displays a prompt.

<video controls width="100%" src="https://github.com/user-attachments/assets/b385a351-67f0-4a8e-a4a8-8b2f8d0475c8"><a href="https://github.com/user-attachments/assets/b385a351-67f0-4a8e-a4a8-8b2f8d0475c8">Watch demo video: Annotating boxes and keypoints</a></video>

## Export annotations

Select **Export → Export YOLO Format** or **Export → Export COCO Format** to write annotations into `yolo_format/<stem>.txt` or `coco_format/coco_format.json`. To split labeled frames directly into `datasets/`, use **Start Create Datasets** in the `animalposetracker` workspace GUI.
