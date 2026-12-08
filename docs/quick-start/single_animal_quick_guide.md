# Single-animal at a glance

The shortest path from a dataset to a trained one-stage model. Every command assumes the
install is done ([Installing AnimalPoseTracker](../installation.md)) and runs from the
project directory. The full explanation of each step is in the
[User guide](../main-workflows/user-guide.md).

## Start the environment

```bash
conda activate animalposetracker
animalpose-cli --version
```

## Workflow

### 1. Create a project

```bash
animalpose-cli create --dataset trimouse --workspace projects --name demo --worker me \
    --model AnimalRTPose --scale N --date demo
cd projects/demo-me-AnimalRTPose-N-demo
```

`--dataset` takes a packaged name (`animalposetracker/cfg/datasets/`) or a path to your own
descriptor. The project directory is `name-worker-model-scale-date`.

### 2. Configure the project

Defaults are already usable. Change what matters for your data in `configs/engine.yaml`:

```yaml
train:
  training:
    epochs: 100
    batch_size: 8
    image_size: 640
```

`configs/dataset.yaml` already carries the keypoint names, the skeleton, and the split
folders; edit it only when bringing your own dataset.

### 3. Extract frames

For custom video projects (created with `--analysis` or **Create Analysis Project** in the GUI), frame extraction runs from the desktop workspace's **Extract and Label Frames** tab:

```bash
animalposetracker
```

Automatic extraction samples the video — `kmeans` clustering by default (one representative per
appearance cluster) or `uniform` spacing — and writes frames into `sources/extracted/`. The CLI has no `extract` subcommand; copy frames into
`datasets/images/<split>/` directly if you prefer the terminal.

### 4. Label frames

```bash
animalpose-annotator
```

Open `configs/dataset.yaml` (or `project.yaml`) and the extracted image folder, draw a box per animal, and place the keypoints. Save per-image annotations, then export YOLO-Pose TXT or COCO JSON from the **Export** menu (or split directly into `datasets/` via **Start Create Datasets** in `animalposetracker`).

### 5. Check labels

```bash
animalpose-cli load .
```

`load` prints the keypoint count, the class list, the instances per split, and the annotation
format it detected. A label file whose keypoint count disagrees with `kpt_shape` fails here
rather than during training.

### 6. Review the training inputs

There is no separate "build dataset" command: the dataloader reads the split folders on every
run. What you can check up front:

- every image has a label (or is deliberately unlabeled);
- `kpt_shape`, `flip_idx`, and `kpt_oks_sigmas` describe your landmark set;
- the class names match what the annotator wrote.

### 7. Train the network

```bash
animalpose-cli train --config configs/engine.yaml \
    --epochs 100 --batch-size 8 --device 0
```

Watch `engine/train/training.jsonl` while it runs; `engine/train/training.csv` and `engine/train/results.png` are written at
the end. Early stopping can end the run before `--epochs`, which is a normal completion.

### 8. Evaluate the trained network

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt
```

`engine/val/metrics.json` holds AP, AR, PCK, AUC, and EPE, with the per-keypoint breakdown
where applicable.

### 9. Predict on images or videos

For images or a dataset split (works on any project, including benchmark projects):

```bash
animalpose-cli predict --config configs/engine.yaml --split test --conf 0.25
```

`engine/predict/coco.json` records the predicted keypoints in COCO format, and rendered images are written to `engine/predict/images/`.

For project videos (in an `--analysis` project with videos placed under `sources/videos/`):

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt --conf 0.25
```

`analysis/pose2d/unfiltered/<video_stem>.csv` records the per-frame keypoints.

### 10. Smooth the video predictions

In an `--analysis` project:

```bash
animalpose-cli filter-2d --config configs/analysis.yaml --method median --window 7
```

`filter-2d` reads `analysis/pose2d/unfiltered/<video_stem>.csv`, writes the smoothed
`analysis/pose2d/filtered/<video_stem>.csv`, and leaves the raw table untouched.

### 11. Summarize results

The built-in summaries are the training curves (`engine/train/results.png`), the validation metrics (`engine/val/metrics.json`), and — for 3D
projects — a trajectory plot:

```bash
animalpose-cli render-3d --config configs/analysis.yaml --plot analysis/pose3d/trajectory.png
```

For a 2D sequence there is no dedicated plotting command; read the CSV tables or COCO output and plot them
with your own tools.

### 12. Create labeled videos

In an `--analysis` project, pass `--render-2d` to `pose2d` (writing to `analysis/pose2d/videos/`) or run `render-2d` on existing 2D tables:

```bash
animalpose-cli pose2d --config configs/analysis.yaml \
    --weights engine/train/weights/best.pt --render-2d \
    --show-skeletons --show-keypoints --line-width 3
# or replay existing 2D tables without re-running the network:
animalpose-cli render-2d --config configs/analysis.yaml
```

`render-2d` writes overlay videos into `analysis/pose2d/<state>/videos/`.

That is the full 2D loop. The refinement loop — add frames, retrain from `best.pt`, compare
on the same split — is Phase 5 of the [User guide](../main-workflows/user-guide.md).
