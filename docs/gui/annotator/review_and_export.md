# Review and export

## Iterative refinement

After training an initial model (even on 20 to 40 diverse frames), run `predict` or `pose2d` on unseen footage and review rendered overlays. Prioritize correcting frames with large localization errors, swapped limbs, or missed instances before labeling additional easy frames.

## Reviewing and fixing labels

1. Open the image folder in `animalpose-annotator` and navigate to problematic frames.
2. Select an incorrect instance in **Label Information View** and right-click **Delete** (or use **DeleteLabel**) to remove it.
3. Redraw boxes or adjust keypoints, then click **SaveLabel** to overwrite `<stem>.json` atomically.
4. Keep the validation and test splits unchanged when comparing models across refinement rounds.

## Exporting labels

From `animalpose-annotator`:

- **Export → Export YOLO Format**: writes per-image `yolo_format/<stem>.txt` files.
- **Export → Export COCO Format**: writes `coco_format/coco_format.json`.

To build train/val/test splits directly inside a project's `datasets/` directory, open `animalposetracker` and click **Start Create Datasets** (default split ratio `0.8 / 0.1 / 0.1`, writing `datasets/labels/<split>/` and optionally `datasets/annotations/{train,val,test}.json`).

## Fine-tuning after adding labels

Retrain from the previous checkpoint into a separate run directory so prior metrics remain intact:

```bash
animalpose-cli train --config configs/engine.yaml \
    --pretrained engine/train/weights/best.pt --freeze 10 \
    --epochs 60 --output-dir engine/train_round2
```

For `AnimalViTPose` (2 graph layers), use `--freeze 1` instead of `--freeze 10`.

## Consistency checks

| Check | Command or button | What it verifies |
|---|---|---|
| YAML config check | `animalpose-cli load .` | Validates `project.yaml` and `configs/{dataset,model,engine}.yaml`; prints paths, class count, `kpt_shape`, and non-default overrides (does not scan images or label files) |
| YOLO split pairing | **Check Datasets** (in `animalposetracker`) | Verifies YOLO `.txt` label files under `datasets/labels/{train,val,test}/` against split images (does not validate COCO-only datasets) |
| Visual overlay check | `animalpose-cli predict --split val` | Draws model predictions onto validation images in `engine/predict/images/` |
