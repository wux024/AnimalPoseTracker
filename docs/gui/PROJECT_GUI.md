# Project workspace GUI

`animalposetracker` is the desktop workspace for the full project workflow: creating and loading projects, extracting frames, training, evaluating, predicting, exporting, and (for analysis projects) calibrating, triangulating, and rendering in 3D. It reads and writes the same files as the CLI, so workflows can move freely between the GUI and terminal.

## Getting started

```bash
conda activate animalposetracker
animalposetracker
```

The window opens on the welcome screen (`File → Open Recent` lists up to five recent projects):

- **Create Analysis Project**: creates a video and multi-camera project (`analysis: true`).
- **Create Model-Only Project**: creates a benchmark or pre-split dataset project (`analysis: false`).
- **Load Project**: opens an existing project from `project.yaml`, `configs/engine.yaml`, or `configs/analysis.yaml`.

Project tabs follow the workflow order: **Manage Configure**, **Extract and Label Frames** (analysis projects), **Training Configure**, **Evaluate Model**, **Inference Source**, **Export Model**, and **Pose Analysis Pipeline** (analysis projects; custom model-only projects can enable it via **Tools → Enable pose analysis for this project**).

The status bar reports job state and polls live metrics from `engine/train/training.jsonl` (or `engine/val/training.jsonl` during evaluation).

## User guide

| Page | Covers |
|---|---|
| [Setting up a new project](../beginner-guides/beginners-guide.md) | First launch, create vs. load, form fields |
| [Managing a project](../beginner-guides/manage-project.md) | Project files, frame extraction, splits, config edits |
| [Labeling poses](../beginner-guides/labeling.md) | Annotator window, boxes, keypoints, saving |
| [Training and evaluation](../beginner-guides/Training-Evaluation.md) | Training form, curves, validation metrics |
| [Video analysis and export](../beginner-guides/video-analysis.md) | Prediction, export, inferencer, 3D analysis tab |

Companion desktop windows:

- [Annotator GUI](annotator_GUI.md): bounding boxes, classes, keypoints, skeleton editing, and label export.
- [Inferencer](../live/gui/index.md): running exported artifacts on cameras or video files.

## Video demos

Short recordings demonstrating the desktop workflow:

### Launching and running the Project Manager GUI

<video controls width="100%" src="https://github.com/user-attachments/assets/156b6e16-5660-4c81-b14b-73120b67417a"><a href="https://github.com/user-attachments/assets/156b6e16-5660-4c81-b14b-73120b67417a">Watch demo video: Launch and run Project Manager GUI</a></video>

### Creating a project, extracting frames, and labeling

<video controls width="100%" src="https://github.com/user-attachments/assets/c48b6511-7979-4a84-ac59-b9ba4d6edebe"><a href="https://github.com/user-attachments/assets/c48b6511-7979-4a84-ac59-b9ba4d6edebe">Watch demo video: Create project, extract frames, and label</a></video>

### Training, evaluating, and predicting

<video controls width="100%" src="https://github.com/user-attachments/assets/79636a6e-3813-40f1-8595-06040e2fe178"><a href="https://github.com/user-attachments/assets/79636a6e-3813-40f1-8595-06040e2fe178">Watch demo video: Train, evaluate, and predict</a></video>

### Running an exported model in the inferencer

<video controls width="100%" src="https://github.com/user-attachments/assets/db726dd8-a092-40e3-94ea-e3d423973a03"><a href="https://github.com/user-attachments/assets/db726dd8-a092-40e3-94ea-e3d423973a03">Watch demo video: Run exported model in inferencer</a></video>

Refer to the five pages linked above for step-by-step instructions and parameter descriptions.
