# Installing AnimalPoseTracker

AnimalPoseTracker installs from source in editable mode with optional dependency groups (`extras`) for training, desktop GUIs, 3D rendering, export, and deployment runtimes. Python 3.10 or newer is required.

## Using Conda

### Prerequisites

- **Python 3.10 or newer**.
- **Disk space**: several gigabytes for Python packages and checkpoints, plus space for datasets and videos.
- **CUDA GPU (optional)**: recommended for training; CPU-only machines can run small jobs and inference. Exported-artifact inference (`animalpose-cli infer`) does not require PyTorch.

### Step 1: create an environment

```bash
conda create -n animalposetracker python=3.10
conda activate animalposetracker
```

Or with `venv`:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### Step 2: install PyTorch

Skip this step if you only run exported artifacts with `animalpose-cli infer`. Choose the wheel matching your CUDA version (see <https://pytorch.org/get-started/locally/> for other platforms and newer releases; `pyproject.toml` requires `torch>=2.0.0`):

```bash
# CUDA 11.8
pip install torch==2.5.0 torchvision==0.20.0 \
    --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.4
pip install torch==2.5.0 torchvision==0.20.0 \
    --index-url https://download.pytorch.org/whl/cu124

# CPU only
pip install torch==2.5.0 torchvision==0.20.0 \
    --index-url https://download.pytorch.org/whl/cpu
```

### Step 3: install the package

```bash
git clone https://github.com/wux024/AnimalPoseTracker.git
cd AnimalPoseTracker
pip install -v -e ".[training,gui]"          # desktop: GUI + training
pip install -v -e ".[training]"              # headless server: CLI + training
pip install -v -e ".[onnx-cpu]"              # inference-only (CPU)
pip install -v -e ".[onnx-gpu]"              # inference-only (CUDA)
```

Add `viz` for 3D video rendering (`render-3d` and `render-combined`), which uses VTK via `pyvista` (~90 MB):

```bash
pip install -v -e ".[training,viz]"          # server with 3D rendering
pip install -v -e ".[training,gui,viz]"      # desktop with 3D rendering
```

The editable install (`-e`) links the environment directly to the checkout, so code updates apply without reinstalling.

### Step 4: verify the installation

```bash
animalpose-cli --version
animalpose-cli --help
python -c "import torch; print(torch.cuda.is_available())"
```

The last command prints `True` when PyTorch detects a CUDA GPU (`False` on CPU-only machines, where training runs on CPU).

### Environment management tips

```bash
conda env export > environment.yml     # record installed packages
conda env remove -n animalposetracker  # remove the environment
```

Multiple projects share a single environment because project directories hold data and configuration files only.

## Optional extras

All extras defined in `pyproject.toml`:

| Extra | Packages installed | Purpose |
|---|---|---|
| `training` | `torch>=2.0.0`, `pycocotools>=2.0.7` | Training, validation, prediction, TorchScript export |
| `gui` | `PySide6>=6.2.4`, `PyCameraList>=1.0.0` (Windows) | Desktop workspace, annotator, and inferencer GUIs |
| `viz` | `pyvista>=0.43` | 3D rendering (`render-3d`, `render-combined`) |
| `onnx-cpu` | `onnxruntime>=1.10.0` | ONNX Runtime CPU inference (mutually exclusive with `onnx-gpu`) |
| `onnx-gpu` | `onnxruntime-gpu>=1.10.0` | ONNX Runtime GPU inference (mutually exclusive with `onnx-cpu`) |
| `export` | `onnx>=1.14.0`, `onnxsim>=0.4.0` | ONNX export and simplification |
| `export-openvino` | `openvino>=2024.0.0` | OpenVINO export and runtime (add `nncf` separately for INT8) |
| `export-coreml` | `coremltools>=8.0` | CoreML export and runtime (macOS) |
| `export-tensorflow` | `tensorflow>=2.0.0`, `onnx2tf>=1.26.3`, `tensorflowjs` | SavedModel, PB, TFLite, Edge TPU, and TF.js export |
| `export-paddle` | `paddlepaddle>=3.0.0`, `x2paddle` | PaddlePaddle export |
| `export-mnn` | `MNN>=2.9.6` | MNN export |
| `export-ncnn` | `ncnn` | NCNN export (also requires `pnnx` on `PATH`) |
| `predict-triton` | `tritonclient[http,grpc]` | Client dependency for external Triton scripts |
| `pose3d-numba` | `numba>=0.62` | Optional Numba backend for `pose3d` |
| `pose3d-jax` | `jax[cuda12]>=0.4.30` | Optional JAX GPU backend for `pose3d` |

Vendor-only toolchains such as TensorRT (with `cuda-python`), Edge TPU compiler, IMX500, RKNN, and Ascend CANN (`ais_bench`) are installed separately from their vendors. See [Deployment formats](recipes/DeploymentFormats.md) and [Inference engine support](live/gui/user_guide/backends/engine_support.md) for the full compatibility matrix.

## Other ways to install

### `uv` (from a git clone)

`uv` resolves the extras from `pyproject.toml` directly inside the cloned repository:

```bash
git clone https://github.com/wux024/AnimalPoseTracker.git
cd AnimalPoseTracker
uv sync --extra training --extra gui
uv run animalpose-cli --version
```

### Containers

The repository does not publish a prebuilt Docker image or PyPI package yet. See [Running in containers](docker.md) for a Dockerfile recipe.

## Updating

```bash
git pull
pip install -v -e ".[training,gui]"
```

Re-run `pip install -e` whenever `pyproject.toml` changes so new dependencies or entry points are installed.

### Project compatibility

Project configuration keys and directory layout are versioned with the package. If an older project directory fails schema validation, either recreate it with `animalpose-cli create` or check the migration helpers in [tools/ reference](utils/tools.md). Checkpoints (`best.pt` / `last.pt`) remain loadable across minor versions; `tools/convert_legacy_checkpoint.py` handles older serialized checkpoints.

## GPU support

Training and TensorRT export require an NVIDIA GPU with a driver compatible with your installed CUDA version. Check both versions with:

```bash
nvidia-smi
python -c "import torch; print(torch.version.cuda)"
```

Inference supports multiple runtimes: ONNX Runtime, OpenVINO, TensorRT, CoreML, CANN, and OpenCV DNN. Install only the runtime you plan to use.

Notes:

- CPU-only environments can train, evaluate, and predict on small datasets without code changes.
- Mixed precision (`--amp`) probes `fp16`, `bf16`, and `fp32` at startup and falls back when a lower precision produces non-finite values.
- Multi-GPU training uses `--device 0,1` through PyTorch DDP and requires no extra package.

## Troubleshooting

### PyTorch

**`torch.cuda.is_available()` returns `False`.** Reinstall PyTorch from the index URL matching your driver's CUDA version reported by `nvidia-smi`, or pass `--device cpu` explicitly.

**`CUDA out of memory` during training.** Reduce `--batch-size` or `--image-size`, or enable `--amp`.

### Qt

**The GUI fails to start on Linux.** Install the system X11/Wayland and Qt 6 runtime libraries required by PySide6.

**Empty camera list.** On Windows, camera enumeration uses `PyCameraList` (included in the `gui` extra); on Linux it scans `/dev/video*`; on macOS it probes numeric indices. Verify device permissions or open a video file directly (for network streams, use `animalpose-cli infer --source <url>`).

### AnimalPoseTracker

**`animalpose-cli: command not found`.** Activate the environment where the package was installed. Run `pip show animalposetracker` to confirm its location.

**Import errors after `git pull`.** Re-run `pip install -e ".[training,gui]"` (plus any other extras you use).

**`create` cannot resolve a dataset name.** Pass one of the 27 packaged names under `animalposetracker/cfg/datasets/`, a path to your own YAML file, or inline `--keypoints` and `--classes` flags.

## System-wide installation

Avoid installing PyTorch, PySide6, and export dependencies into the system Python. Use a dedicated Conda or `venv` environment located outside project directories. On shared machines, install under the user account running the jobs so the CLI and GUI see the same interpreter.

## Hardware considerations

Cross-platform AnimalRTPose inference latency measured on a 640 x 480 mouse video (edge rows are inference-only; desktop and workstation rows reflect host-specific runtimes and are intended as order-of-magnitude context):

| Machine | Compute unit | Inference |
|---|---|---|
| Mac Mini | integrated | 3.2 ms |
| Lenovo laptop | CPU only | 54.5 ms |
| Lenovo desktop | CPU only | 37.7 ms |
| Workstation 1 | RTX 4090 | 6.0 ms |
| Workstation 1 | Intel integrated GPU | 10.0 ms |
| Workstation 1 | Intel NPU | 25.5 ms |
| Workstation 1 | CPU only | 18.2 ms |
| Workstation 2 | RTX 4080 | 2.6 ms |
| Workstation 2 | CPU only | 14.2 ms |
| Jetson AGX Orin | Ampere GPU | 4.2 ms |
| Atlas 200I DK A2 | DAVINCI V300 | 15.6 ms |

For training, GPU throughput dominates run time; for deployment on workstations without a discrete GPU or on edge hardware, export to an accelerated format suited to the target device. See [Performance benchmarks](benchmark.md) for details.
