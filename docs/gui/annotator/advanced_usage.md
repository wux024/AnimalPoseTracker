# Advanced usage

## Editing classes, keypoints, and skeleton

The annotator provides **Edit Classes**, **Edit Keypoints**, and **Edit Skeleton** buttons to update project definitions directly inside the open YAML file. Changes apply immediately to the active session.

- Add new classes or keypoints at the end of the list to preserve existing numeric indices in saved labels.
- Reordering or deleting existing entries shifts indices and invalidates previously saved annotations referencing those positions.

## Building skeleton links

After placing keypoints on a representative frame, click **BuildSkeleton** and click pairs of points to connect them. Duplicate edges are ignored, and the updated `skeleton` list is written atomically back to the open configuration file (`configs/dataset.yaml` uses the `names` mapping format).

## Adjusting display settings

Use **Line Width** and **Radius** in the annotator panel to scale drawn skeleton lines and keypoint markers for high-resolution or small-subject footage.

## Labeling overlapping instances

In crowded frames:

1. Draw each bounding box tightly around a single animal so top-down crops include minimal background from neighboring animals.
2. Assign keypoints sequentially per instance and double-check the selected instance row in **Label Information View** before clicking **SaveLabel**.
3. If two animals are too heavily occluded to distinguish a limb, mark the keypoint **Occluded** (`v=1`) at its estimated location or **Invisible** (`v=0`) if completely absent from view.

## Visibility channel (`[x, y, v]`)

Datasets with `kpt_shape: [K, 3]` store a visibility value `v` alongside each coordinate:

| Value | Label in GUI | Validation behavior |
|---|---|---|
| `0` | **Invisible** | Recorded as `[0, 0, 0]`; skipped during evaluation |
| `1` | **Occluded** | Keeps placed `(x, y)` coordinates; included in evaluation |
| `2` | **Visible** | Keeps placed `(x, y)` coordinates; included in evaluation |

Only `v=0` (**Invisible**) is excluded from scoring. Use **Invisible** for landmarks that are truly absent or out of frame, and **Occluded** only when you can reasonably estimate where the hidden joint is located.
