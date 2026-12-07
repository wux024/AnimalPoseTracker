# Annotator: classes, skeleton and multi-instance

## Class list

The class list is loaded from `configs/dataset.yaml` (`names`) or `project.yaml`. You can edit classes, keypoints, and skeleton edges in the sidebar (**Edit Classes** / **Save Classes**, **Edit Keypoints** / **Save Keypoints**, and **Edit Skeleton** / **Save Skeleton**, with right-click options to add or delete rows); saving writes the updated list back to the open YAML file so labels and configuration stay aligned (keypoints or skeleton edges already referenced by cached annotations cannot be deleted).

A single-species project usually keeps one class and lets the instance box do the separating.
Multiple classes are for genuinely different animals in the same recording.

## Skeleton editing

The skeleton is a list of keypoint pairs in the dataset descriptor:

```yaml
skeleton: [[0, 1], [0, 2], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11]]
```

It defines the edges shared by every instance — use **DrawLine** to populate all configured connections on the active target, or **BuildSkeleton** to click two placed keypoints and append that edge to the open YAML file. If **DrawLine** connects the wrong joints, check the index pairs in the skeleton configuration rather than individual annotations.

The keypoint **order** matters more than the names: the model learns position in the vector.
Reordering `keypoint_names` without reordering the labels shifts every point.

## Multiple instances per frame

Every box is one instance with its own set of keypoints. Two rules keep this usable:

- **draw each box and select the active target** — creating a new box with **DrawBBox** makes that target active, and clicking any `Target <id>` entry in the **Label Information View** tree switches back to it before placing keypoints;
- **do not share keypoints between boxes**; a landmark belongs to exactly one instance.

For the one-stage family this is all the identity information there is. For the top-down family
each box becomes one crop, so a box that contains two animals teaches the model a crop that
contains two animals.

## Visibility

Some datasets carry a third keypoint channel (`kpt_shape: [K, 3]`). When it is present:

| Dropdown choice (`v`) | Meaning |
|---|---|
| `Visible` (`2`) | the landmark is in the frame and clearly visible |
| `Occluded` (`1`) | the animal is present, but the landmark is hidden |
| `Invisible` (`0`) | the landmark is absent or outside the frame (records `[0, 0, 0]`) |

Validation skips absent points rather than scoring them as misses, which is why marking an
occluded point beats guessing one.
