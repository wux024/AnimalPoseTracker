# Using your own data

Step-by-step command-line and Python walkthroughs for creating a project from custom recordings, labeling frames, training, evaluating, predicting, and exporting. No Jupyter server is required.

| Guide | Covers |
|---|---|
| [1. Annotate and export](your_data/01_annotate_and_export.md) | Label frames in `animalpose-annotator` and verify config/splits |
| [2. Train and validate](your_data/02_train_and_validate.md) | Drive training and validation from Python via `AnimalPoseTrackerProject` |
| [3. Predict and export](your_data/03_predict_and_export.md) | Run `predict`, `pose2d`, `filter-2d`, `export`, and `infer` |

## Before you start

- Activate your Conda or virtual environment (`animalpose-cli --version` succeeds).
- Install the extras you need (`pip install -e ".[training,gui]"`, plus `.[export]` and `.[onnx-cpu]`/`[onnx-gpu]` for ONNX export and inference).
- Prepare a directory of images or videos covering the target behaviors.

(create-the-project-first)=
## Create the project first

All three guides assume a custom project exists. Create one with inline keypoint and class flags:

```bash
animalpose-cli create --keypoints 12 --classes 1 --class-names mouse \
    --skeleton 0-1,1-2,2-3 \
    --workspace projects --name mice --worker me \
    --model AnimalRTPose --scale N --date demo --analysis
```

This creates `projects/mice-me-AnimalRTPose-N-demo/` with `analysis: true`, enabling both the model workflow and `pose2d` / `filter-2d` video commands. (Omit `--analysis` if you only need image/split training and export.)

To enable horizontal flip augmentation, add `flip_idx` manually in `configs/dataset.yaml` mapping each left-right landmark index pair (leave symmetric/midline points mapped to themselves).

If your dataset is already annotated in YOLO-Pose TXT or COCO JSON format, point `--dataset-root` at the dataset directory and pass `--annotation-format yolo` or `coco` (or let `create` auto-detect it).
