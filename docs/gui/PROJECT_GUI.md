# Project workspace GUI

`animalposetracker` is the desktop workspace that drives the full project workflow: create or load a
project, extract frames, train, evaluate, predict, export, and — for analysis projects — calibrate,
triangulate, and render in 3D. It reads and writes the exact same files as the CLI, so a run started here can be
continued in a terminal and vice versa.

## Getting started

```bash
conda activate animalposetracker
animalposetracker
```

The window opens on the welcome screen (`File → Open Recent` also lists your five most recent projects). From there:

- **Create Analysis Project** starts a full video/multi-camera project (`analysis: true`), while **Create Model-Only Project** builds a benchmark or pre-split dataset project (`analysis: false`);
- **Load Project** opens an existing project from its `project.yaml` (or `configs/engine.yaml` / `configs/analysis.yaml`);
- the tabs then follow the workflow: **Manage Configure**, **Extract and Label Frames** (analysis projects), **Training Configure**, **Evaluate Model**, **Inference Source**,
  **Export Model**, and **Pose Analysis Pipeline** (analysis projects; custom model-only projects can unlock it later via **Tools → Enable pose analysis for this project**).

The status bar at the bottom reports active job status and live training metrics polled from `engine/train/training.jsonl`.

## User guide

Each stage has its own page, in the order you meet it:

| Page | Covers |
|---|---|
| [Setting up a new project](../beginner-guides/beginners-guide.md) | first launch, create vs load, what the form asks for |
| [Managing a project](../beginner-guides/manage-project.md) | project files, frame extraction, splits, configuration edits |
| [Labeling poses](../beginner-guides/labeling.md) | the annotator window, boxes, keypoints, saving |
| [Training and evaluation](../beginner-guides/Training-Evaluation.md) | the training form, curves, validation metrics |
| [Video analysis and export](../beginner-guides/video-analysis.md) | predict, export, the inferencer, the 3D tab |

Two other windows have their own pages:

- [Annotator GUI](annotator_GUI.md) — boxes, classes, keypoints, skeleton, and label export.
- [Inferencer](../live/gui/index.md) — running an exported artifact on a camera or video file.

## Video demos

Short recordings of the same steps, on the built-in datasets:

### How to launch and run the Project Manager GUI

https://github.com/user-attachments/assets/156b6e16-5660-4c81-b14b-73120b67417a

### Creating a project, extracting frames and labeling

https://github.com/user-attachments/assets/c48b6511-7979-4a84-ac59-b9ba4d6edebe

### Training, evaluating and predicting

https://github.com/user-attachments/assets/79636a6e-3813-40f1-8595-06040e2fe178

### Running an exported model in the inferencer

https://github.com/user-attachments/assets/db726dd8-a092-40e3-94ea-e3d423973a03

Each clip is a demonstration, not a tutorial; the five pages above describe the same steps
with the settings that matter.
