<div align="center">

![AnimalPoseTracker logo](docs/assets/logo.png)

![Hand pose estimation demo](docs/assets/demos/hand.gif) ![Koi fish pose estimation demo](docs/assets/demos/koi.gif) ![Multi-species pose estimation demo](docs/assets/demos/animals.gif)

[Documentation](docs/UseOverviewGuide.md) |
<a href="#installation">Installation</a> |
<a href="#quick-start">Quick start</a> |
[3D](docs/Overviewof3D.md) |
[GUI](docs/gui/PROJECT_GUI.md) |
<a href="https://github.com/wux024/AnimalPoseTracker/issues">Reporting Issues</a>

<a href="#getting-assistance">Getting Assistance</a> |
<a href="#references-and-citations">Publications</a> |
[Deployment formats](docs/recipes/DeploymentFormats.md) |
<a href="https://github.com/wux024/AnimalPoseTracker">Source</a>

<a href="https://github.com/wux024/AnimalPoseTracker/actions/workflows/docs.yml"><img src="https://github.com/wux024/AnimalPoseTracker/actions/workflows/docs.yml/badge.svg" alt="Docs build"></a>
<img src="https://img.shields.io/badge/python-3.10%2B-purple" alt="Python 3.10+">
<img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-blue" alt="License">
<img src="https://img.shields.io/badge/platform-linux%20%7C%20macos%20%7C%20windows-lightgrey" alt="Platforms">
<img src="https://img.shields.io/badge/status-0.1.0-orange" alt="Status">
<a href="https://github.com/wux024/AnimalPoseTracker/stargazers"><img src="https://img.shields.io/github/stars/wux024/AnimalPoseTracker.svg?style=social&label=Star" alt="Stars"></a>
<img src="https://img.shields.io/badge/contributions-welcome-brightgreen.svg" alt="Contributions welcome">

<img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c" alt="PyTorch 2.0+">
<img src="https://img.shields.io/badge/OpenCV-4.10%2B-5c3ee8" alt="OpenCV 4.10+">
<img src="https://img.shields.io/badge/PySide6-6.2%2B-41cd52" alt="PySide6 6.2+">
<img src="https://img.shields.io/badge/ONNXRuntime-1.10%2B-005ced" alt="ONNXRuntime 1.10+">

</div>

# AnimalPoseTracker

**AnimalPoseTracker** is an open-source toolkit for markerless pose estimation of animals performing diverse behaviors. It supports custom keypoint definitions across species, camera viewpoints, and camera counts. Read the [development summary](#development-and-applications) below for background on the underlying models.

## Installation

Follow [Installing AnimalPoseTracker](docs/installation.md) to set up a Python 3.10+ environment, install a PyTorch build matching your hardware, and select optional extras for training, GUI, 3D rendering, export, and deployment runtimes.

## Quick start

Packaged dataset descriptors define keypoints, skeletons, and split paths; supply the matching images under `datasets/` (and a local pretrained checkpoint in `<project>/pretrained/animalrtpose-n.pt`, or pass `--no-pretrained`).

1. Create a project and train a model:

```bash
animalpose-cli create --dataset trimouse --workspace projects --name smoke --worker user \
    --model AnimalRTPose --scale N --date demo
# Place the Tri-Mouse images and labels in projects/smoke-user-AnimalRTPose-N-demo/datasets/
animalpose-cli train --config projects/smoke-user-AnimalRTPose-N-demo/configs/engine.yaml \
    --epochs 100 --batch-size 8 --image-size 640 --no-pretrained
```

2. Validate and export the checkpoint:

```bash
animalpose-cli val --config projects/smoke-user-AnimalRTPose-N-demo/configs/engine.yaml \
    --weights projects/smoke-user-AnimalRTPose-N-demo/engine/train/weights/best.pt
animalpose-cli export --config projects/smoke-user-AnimalRTPose-N-demo/configs/engine.yaml \
    --weights projects/smoke-user-AnimalRTPose-N-demo/engine/train/weights/best.pt \
    --format onnx --dynamic --opset 17
```

`create` writes four core files (`project.yaml`, `configs/dataset.yaml`, `configs/model.yaml`, and `configs/engine.yaml`) populated from the model profile defaults. Add `--analysis` to also generate `configs/analysis.yaml` and `configs/cameras.yaml` for offline video and multi-camera 3D workflows.

`load` validates a project's YAML files and prints a summary without opening the GUI or modifying files. Command-line overrides on `train`, `val`, `export`, and analysis commands are written back to `configs/engine.yaml` (or `configs/analysis.yaml`) so subsequent runs inherit them. Run-level options (`--project`, `--name`, `--no-overwrite`, `--device`) apply only to the current invocation and are never persisted.

## Documentation: The AnimalPoseTracker Process

![AnimalPoseTracker overview](docs/assets/overview.svg)

Run `animalpose-cli --help` to list all 17 commands. Three desktop applications (`animalposetracker`, `animalpose-annotator`, and `animalpose-inferencer`) operate on the same project files; the inferencer can also run exported artifacts (`.onnx`, `.engine`, `.mlpackage`, and others) without a project.

| Step | Command | Output |
|---|---|---|
| 1. Create / Load | `animalpose-cli create` | Project directory and configuration files |
| | `animalpose-cli load` | YAML validation and project configuration summary |
| 2. Label | `animalpose-annotator` | Bounding boxes, class labels, keypoints, and skeleton |
| 3. Train | `animalpose-cli train` | `engine/train/weights/best.pt`, `training.jsonl`, `training.csv`, `results.png` |
| 4. Evaluate | `animalpose-cli val` | `engine/val/metrics.json` (AP, AR/P/R, PCK, AUC, EPE, RMSE) |
| 5. Predict | `animalpose-cli predict` | `engine/predict/coco.json` and rendered images (`engine/predict/images/`) |
| 6. Export | `animalpose-cli export` | `engine/export/<stem>.<format>` with `.json` or `metadata.json` sidecar |
| 7. Infer | `animalpose-cli infer` | Live overlay, output video, or JSONL records from a camera, file, or stream |
| 8. Analysis & 3D | `animalpose-cli pose2d` | `analysis/pose2d/unfiltered/<clip>_<cam>.csv` |
| | `animalpose-cli filter-2d` | `analysis/pose2d/filtered/<clip>_<cam>.csv` |
| | `animalpose-cli calibrate` | `configs/cameras.yaml` (ChArUco intrinsics and extrinsics) |
| | `animalpose-cli pose3d` | `analysis/pose3d/2d-<state>/3d-unfiltered/<clip>.csv` |
| | `animalpose-cli filter-3d` | `analysis/pose3d/2d-<state>/3d-filtered/<clip>.csv` |
| | `animalpose-cli angles` | `analysis/pose3d/angles/2d-<state>/3d-<state>/<clip>.csv` |
| | `animalpose-cli render-2d` | 2D overlay videos (`analysis/pose2d/<state>/videos/`) |
| | `animalpose-cli render-3d` | 3D view videos and optional trajectory plot |
| | `animalpose-cli render-combined` | Combined video with camera views stacked above the 3D view |
| | `animalpose-cli pipeline` | End-to-end execution of the offline analysis chain |

Every command supports `--help`. Detailed workflows are in [Getting started](docs/UseOverviewGuide.md) and [Desktop applications](docs/gui/PROJECT_GUI.md).

## Usage demo

Follow the [single-animal quick guide](docs/quick-start/single_animal_quick_guide.md) for a walkthrough covering project creation, training, evaluation, prediction, and optional video analysis.

## Why AnimalPoseTracker

AnimalPoseTracker combines annotation, training, evaluation, deployment export, live tracking, and calibrated multi-camera 3D reconstruction in a single project format with working defaults across species. The AnimalRTPose and AnimalViTPose papers referenced below describe the model designs and training trade-offs.

### Performance

Two model families share the training loop, CLI, evaluator, and export pipeline:

- **AnimalRTPose**: single-stage model predicting boxes and keypoints in one forward pass (scales `N`/`S`/`M`/`L`/`X`), requiring no external detector.
- **AnimalViTPose**: top-down Vision Transformer with a SimCC head (scales `S`/`B`/`L`/`H`), cropping each instance from an annotated or detected bounding box.

Live inference decodes one-stage models from raw, NMS-applied, or end-to-end output layouts, and runs top-down SimCC models when paired with an ONNX detector via `--detector-weights`.

**AnimalRTPose** on AnimalPose at 640 x 640 input (Neural Networks, 2025):

<details open><summary>AnimalRTPose accuracy on AnimalPose</summary>

| Model | AP<sub>50:95</sub> | AR<sub>50:95</sub> | Params |
|---|---|---|---|
| AnimalRTPose-N | 72.0 | 80.0 | 2.9 M |
| AnimalRTPose-S | 76.0 | 83.4 | 9.8 M |
| AnimalRTPose-M | 77.2 | 83.9 | 25.3 M |
| AnimalRTPose-L | 77.8 | 84.4 | 47.9 M |
| AnimalRTPose-X | 80.1 | 87.3 | 74.8 M |

</details>

Inference latency on NVIDIA GPUs (ms, from Wu et al., 2025):

<details open><summary>Latency on NVIDIA GPUs</summary>

| Model | RTX 2080 Ti | RTX 3090 | A800 |
|---|---|---|---|
| AnimalRTPose-N | 2.1 | 1.3 | 0.9 |
| AnimalRTPose-S | 3.6 | 2.5 | 1.3 |
| AnimalRTPose-M | 7.5 | 4.9 | 2.4 |
| AnimalRTPose-L | 11.3 | 7.5 | 3.7 |
| AnimalRTPose-X | 17.1 | 11.9 | 5.6 |

</details>

Inference latency on edge devices (ms, from Wu et al., 2025):

<details open><summary>Latency on edge devices</summary>

| Model | Jetson AGX Orin | Raspberry Pi 5 + AI HAT+ | Atlas 200I |
|---|---|---|---|
| AnimalRTPose-N | 5.1 | 13.0 | 15.6 |
| AnimalRTPose-S | 5.0 | 22.0 | 26.5 |
| AnimalRTPose-M | 6.3 | 33.2 | 53.2 |
| AnimalRTPose-L | 7.5 | 49.3 | 105.7 |
| AnimalRTPose-X | 9.1 | 74.1 | 162.6 |

</details>

**AnimalViTPose** on AP10K at 256 x 256 input (EAAI, 2026; latency values as reported in the paper):

<details open><summary>AnimalViTPose accuracy on AP10K</summary>

| Model | AP<sub>50:95</sub> | AR | PCK | EPE | Latency |
|---|---|---|---|---|---|
| AnimalViTPose-S | 70.2 | 72.5 | 73.0 | 25.35 | 45.5 ms |
| AnimalViTPose-B | 78.3 | 79.7 | 79.6 | 20.03 | 49.0 ms |
| AnimalViTPose-L | 82.4 | 84.4 | 83.9 | 16.56 | 86.8 ms |
| AnimalViTPose-H | 83.9 | 87.7 | 88.2 | 15.19 | 119.6 ms |

</details>

Cross-platform AnimalRTPose inference latency measured on a 640 x 480 mouse video (edge rows are inference-only; desktop and workstation rows reflect host-specific runtime configurations for order-of-magnitude comparison):

<details open><summary>AnimalPoseTracker inference time per machine</summary>

| Machine | Compute unit | Inference |
|---|---|---|
| Mac Mini | integrated | 3.2 ms |
| Lenovo laptop | CPU only | 54.5 ms |
| Lenovo desktop | CPU only | 37.7 ms |
| Workstation 1 | RTX 4090 | 6.0 ms |
| | Intel integrated GPU | 10.0 ms |
| | Intel NPU | 25.5 ms |
| | CPU only | 18.2 ms |
| Workstation 2 | RTX 4080 | 2.6 ms |
| | CPU only | 14.2 ms |
| Jetson AGX Orin | Ampere GPU | 4.2 ms |
| Atlas 200I DK A2 | DAVINCI V300 | 15.6 ms |

</details>

CPUs: Apple M4, Ryzen 7 5800H, Core i5-12400, Intel Ultra 9 285K (both workstations), ARM Cortex-A78AE, and TAISHANV200M. See [Performance benchmarks](docs/benchmark.md) for the breakdown and reproduction notes.

### Development and applications

The repository consolidates methods from a sequence of pose-estimation studies:

- **2022 ([EAAI](https://doi.org/10.1016/j.engappai.2022.104667))**: motion-parameter measurement from user-defined keypoints via 3D pose estimation.
- **2024 ([IEEE Sensors](https://doi.org/10.1109/JSEN.2024.3374236))**: visual perception pipeline for quantifying fish swimming behavior.
- **2025 ([Neural Networks](https://doi.org/10.1016/j.neunet.2025.107685))**: **AnimalRTPose**, a single-stage real-time cross-species pose model.
- **2025 ([Optics and Lasers](https://doi.org/10.1016/j.optlaseng.2025.109198); [Chinese Optics Letters](https://doi.org/10.3788/COL202523.091101))**: single-pixel cross-species pose estimation without forming images.
- **2026 ([EAAI](https://doi.org/10.1016/j.engappai.2025.112749))**: **AnimalViTPose**, introducing a feature-map orthogonal decomposition decoder with top-down SimCC decoding.

### Ecosystem

Original research repositories corresponding to each publication:

| Paper | Code | Scope |
|---|---|---|
| EAAI 2022; IEEE Sensors 2024 | [AdamPose](https://github.com/wux024/AdamPose), [AdamPosePlug](https://github.com/wux024/AdamPosePlug) | 3D motion parameters, fish swimming |
| Neural Networks 2025 | [ultralytics fork](https://github.com/wux024/ultralytics/tree/animalrtpose/configs) | AnimalRTPose configs and training |
| Chinese Optics Letters 2025 | [SPCPose](https://github.com/wux024/SPCPose) | Single-pixel pose estimation |
| EAAI 2026 | [mmpose fork](https://github.com/wux024/mmpose/tree/main/configs/animal_2d_keypoint/animalvitpose) | AnimalViTPose configs |

AnimalPoseTracker implements compatible training, evaluation, and export workflows directly without depending on those forks.

### Contributors

AnimalPoseTracker is written and maintained by [Xin Wu](https://github.com/wux024).

## Getting assistance

| Channel | Purpose | Notes |
|---|---|---|
| [GitHub Issues](https://github.com/wux024/AnimalPoseTracker/issues) | Bugs and feature requests | Include the command, configs, and traceback |
| [Discussions](https://github.com/wux024/AnimalPoseTracker/discussions) | Usage questions and configurations | Community Q&A |
| wux024@nenu.edu.cn | Collaboration and dataset inquiries | Best effort |

### References and citations

See the [citation page](docs/citation.md) for the BibTeX entries covering both model families and the related 3D and single-pixel publications.

### License

[AGPL-3.0-or-later](LICENSE). Modules adapted from open-source implementations retain attribution notes in source comments and follow compatible licensing.

### Major versions

See the [releases page](https://github.com/wux024/AnimalPoseTracker/releases) for published tags.

**0.1.0** (2026-10): first public release.

- Two model families sharing one training loop: AnimalRTPose (one-stage, N/S/M/L/X) and AnimalViTPose (top-down SimCC, S/B/L/H).
- Seventeen CLI commands for project management, training, evaluation, prediction, export, live inference, and offline 2D/3D analysis, plus three PySide6 desktop applications using the same project format.
- Export targets covering TorchScript, ONNX, OpenVINO, TensorRT, CoreML, TensorFlow (SavedModel, PB, TFLite, Edge TPU, TF.js), PaddlePaddle, MNN, NCNN, IMX500, and RKNN (with optional pip extras or vendor toolchains; see [Deployment formats](docs/recipes/DeploymentFormats.md)).
- Multi-camera 3D reconstruction with ChArUco calibration, index or epipolar instance association, batched triangulation, 2D/3D/combined video rendering, and joint-angle tables.
- Online multi-object tracking (six algorithms) and offline temporal filtering (median and Savitzky-Golay).

## News

- **2026-10**: **v0.1.0** public release with AnimalRTPose and AnimalViTPose, 17 CLI commands, three desktop GUIs, multi-backend export, and multi-camera 3D analysis.
- **2026**: *AnimalViTPose* published in *Engineering Applications of Artificial Intelligence*.
- **2025-11**: **v0.1.0-alpha** preview introducing the project workflow, trainer, deployment pipeline, and desktop GUIs.
- **2025**: *AnimalRTPose* published in *Neural Networks*, followed by two single-pixel pose estimation papers.
- **2024-09**: AnimalPoseTracker repository created.
- **2024**: *Pose estimation-based visual perception system for analyzing fish swimming* published in *IEEE Sensors Journal*.
- **2022**: *Motion parameters measurement of user-defined key points using 3D pose estimation* published in *Engineering Applications of Artificial Intelligence*.

## Funding

<!-- TODO: list the grants and institutional support behind this work. -->
