# Labeling poses

This page summarizes labeling essentials for the desktop workspace. For full UI controls, see [Annotator GUI](../gui/annotator_GUI.md).

## Annotation components

Each labeled instance stores:

- **Bounding box**: tight rectangle around one animal (`x1, y1, x2, y2`).
- **Class**: species or individual identity index matching `configs/dataset.yaml`.
- **Keypoints**: ordered landmarks `(x, y, v)` matching `kpt_shape`.

## Launch and label

1. Click the annotator button in `animalposetracker` or run `animalpose-annotator`.
2. Open `configs/dataset.yaml` and the extracted image directory (`sources/extracted/`).
3. Draw a tight box around each animal (padding is applied during training).
4. Place each keypoint consistently across frames:
   - Mark **Visible** (`v=2`) when clearly seen.
   - Mark **Occluded** (`v=1`) when hidden but estimable (coordinates are still scored).
   - Mark **Invisible** (`v=0`) when absent or out of frame (records `[0, 0, 0]` and is excluded from scoring).
5. Click **SaveLabel** after each image (or **NoLabel** for empty frames).

Keep landmark definitions consistent across annotators and frames. Mixed definitions increase localization noise.

## Verifying configuration and splits

- Run `animalpose-cli load .` to validate `project.yaml` and `configs/{dataset,model,engine}.yaml` (checks YAML structure, class count, and `kpt_shape`; does not inspect label files).
- Click **Check Datasets** in `animalposetracker` after splitting to check YOLO `.txt` label files under `datasets/labels/{train,val,test}/`.
