# Running AnimalPoseTracker in containers

The repository does not ship a Dockerfile or prebuilt image. Use the recipe below as a starting point for headless CLI jobs, GPU training, and volume-mounted projects.

## Container support

| Supported in containers | Requires extra setup |
|---|---|
| All `animalpose-cli` subcommands | Desktop GUIs (Qt requires an X11 or Wayland display) |
| Training, validation, prediction, export | Live cameras (USB/CSI devices require explicit passthrough) |
| Multi-camera 3D calibration, triangulation, rendering | |
| Inference on exported artifacts | |

## Minimal Dockerfile

Adjust the PyTorch base tag to match your host CUDA driver. On minimal Linux images, `opencv-contrib-python` requires `libgl1` and `libglib2.0-0`:

```dockerfile
FROM pytorch/pytorch:2.5.0-cuda12.4-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

# Add extras as needed (for example: ".[training,export,viz]").
RUN pip install --no-cache-dir -e ".[training]"

ENTRYPOINT ["animalpose-cli"]
CMD ["--help"]
```

Build and verify:

```bash
docker build -t animalposetracker .
docker run --rm animalposetracker --version
```

The base image provides PyTorch and CUDA; installing `.[training]` installs AnimalPoseTracker, its core dependencies (OpenCV, NumPy, SciPy, scikit-learn, Matplotlib, Pillow, PyYAML), and `pycocotools`. Note that this Dockerfile has not been CI-tested inside the repository.

## GPU container

Install the NVIDIA Container Toolkit on the host, pass `--gpus all`, and mount your workspace directory:

```bash
docker run --gpus all --rm -v "$PWD:/work" animalposetracker \
    train --config /work/project/configs/engine.yaml --device 0
```

Without `--gpus all`, the same command runs on CPU.

## Mounting projects and datasets

Store project directories and datasets on the host and bind-mount them at run time:

```bash
docker run --gpus all --rm \
    -v "$PWD/projects:/work/projects" \
    -v "$PWD/datasets:/work/datasets" \
    animalposetracker \
    train --config /work/projects/demo-me-AnimalRTPose-N-demo/configs/engine.yaml
```

Paths written in `configs/dataset.yaml` are resolved verbatim, so mount datasets at the same path used inside the YAML (or update `path:` inside `configs/dataset.yaml`).

## Headless CLI workflow

Place dataset images and labels inside the mounted project `datasets/` directory before running `train`, and supply a local pretrained checkpoint in `pretrained/` or pass `--no-pretrained`:

```bash
docker run --gpus all --rm -v "$PWD:/work" animalposetracker \
    create --dataset trimouse --workspace /work/projects --name demo --worker me \
        --model AnimalRTPose --scale N --date demo

# Copy dataset images and labels into projects/demo-me-AnimalRTPose-N-demo/datasets/
docker run --gpus all --rm -v "$PWD:/work" animalposetracker \
    train --config /work/projects/demo-me-AnimalRTPose-N-demo/configs/engine.yaml \
        --epochs 50 --batch-size 8 --device 0 --no-pretrained
```

Checkpoints and `training.jsonl` are written to the mounted volume, so containers can be removed after each stage.

## Desktop applications

Running Qt GUIs in a container requires the `gui` extra, Qt platform libraries, and X11 forwarding. For example, with an image built using `.[training,gui]`:

```bash
docker run --rm --entrypoint animalposetracker \
    -e DISPLAY=$DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    animalposetracker
```

In practice, running the desktop workspace, annotator, and inferencer natively on the host is simpler than forwarding a display socket.

## Troubleshooting

**`no matching manifest for linux/arm64`.** Use an ARM-compatible base image and install PyTorch from the matching index URL.

**`CUDA driver version is insufficient`.** Use a PyTorch base tag compiled for a CUDA version supported by the host driver, or upgrade the host driver.

**Root-owned output files.** Containers run as root by default. Pass `--user $(id -u):$(id -g)` and ensure the mounted directories are writable by that UID/GID.
