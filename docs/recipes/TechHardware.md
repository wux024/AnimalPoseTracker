# Hardware and environment tips

Practical guidance for choosing compute resources, avoiding memory issues, and profiling runs.

## Sizing for training vs. inference

- **Training**: GPU throughput dominates wall-clock time. A CUDA GPU with 8+ GB VRAM handles `AnimalRTPose-N`/`S` comfortably at `640 x 640`; larger scales and `AnimalViTPose-L`/`H` benefit from 16 to 24+ GB VRAM or `--amp`.
- **Inference**: exported artifacts run efficiently across CPUs, integrated GPUs, NPUs, discrete GPUs, and edge devices depending on the runtime backend.

## Avoiding out-of-memory errors

- Reduce `--batch-size` (global batch size across GPUs) or use `--batch-size auto` on CUDA.
- Reduce `--image-size` for `AnimalRTPose`.
- Enable mixed precision with `--amp true` (probes `fp16` / `bf16` / `fp32`).
- Use `--cache disk` instead of `--cache true` (RAM) on memory-constrained hosts with large datasets.

## Camera enumeration on desktop

- **Windows**: uses `PyCameraList` (installed with the `gui` extra).
- **Linux**: scans `/dev/video*`.
- **macOS**: probes sequential camera indices.

## OpenCV dependency

`pyproject.toml` installs `opencv-contrib-python>=4.10,<5` (required for `cv2.aruco` ChArUco calibration). On headless Linux servers or containers, ensure `libgl1` and `libglib2.0-0` are installed. See [Installing AnimalPoseTracker](../installation.md) for the full extras table.

## Quick profiling commands

Measure inference stage averages (requires an exported model and a video file):

```bash
animalpose-cli infer --poser-weights engine/export/best.onnx \
    --source path/to/video.mp4 --max-frames 100
```

Log per-epoch training duration by passing `--profile` to `animalpose-cli train`, then inspect `train_profile/epoch_ms` events inside `engine/train/training.jsonl` (note that the final line of `training.jsonl` is the `finished` event).
