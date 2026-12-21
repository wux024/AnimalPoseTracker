# Performance benchmarks

This page reports inference latency measurements and reproduction steps. Accuracy tables are in the README and [Benchmarking and evaluation](pytorch/benchmarking.md).

## Measurement types

| Measurement | Tool | Notes |
|---|---|---|
| Inference latency | `animalpose-cli infer` on a video clip | Per-stage averages printed at exit |
| Training epoch time | `training.jsonl` (`train_profile/epoch_ms`) | Recorded only when `--profile` is enabled |
| Pose accuracy | `animalpose-cli val` | Written to `engine/val/metrics.json` |
| Stream throughput | `animalpose-cli infer` with a live camera | Includes camera I/O and decoding |

## Published latency

`AnimalRTPose` on NVIDIA GPUs (ms, from Wu et al., 2025):

| Model | RTX 2080 Ti | RTX 3090 | A800 |
|---|---|---|---|
| N | 2.1 | 1.3 | 0.9 |
| S | 3.6 | 2.5 | 1.3 |
| M | 7.5 | 4.9 | 2.4 |
| L | 11.3 | 7.5 | 3.7 |
| X | 17.1 | 11.9 | 5.6 |

`AnimalRTPose` on edge devices (ms, from Wu et al., 2025):

| Model | Jetson AGX Orin | Raspberry Pi 5 + AI HAT+ | Atlas 200I |
|---|---|---|---|
| N | 5.1 | 13.0 | 15.6 |
| S | 5.0 | 22.0 | 26.5 |
| M | 6.3 | 33.2 | 53.2 |
| L | 7.5 | 49.3 | 105.7 |
| X | 9.1 | 74.1 | 162.6 |

Cross-platform `AnimalRTPose` workstation measurements on a 640 x 480 mouse video (host-specific runtimes, provided as order-of-magnitude context):

| Machine | Compute unit | Inference |
|---|---|---|
| Workstation 1 | RTX 4090 | 6.0 ms |
| Workstation 1 | Intel integrated GPU | 10.0 ms |
| Workstation 1 | Intel NPU | 25.5 ms |
| Workstation 1 | CPU only | 18.2 ms |
| Workstation 2 | RTX 4080 | 2.6 ms |
| Workstation 2 | CPU only | 14.2 ms |

The full cross-platform list (including laptops, Mac Mini, Jetson AGX Orin, and Atlas 200I DK A2) is in [Hardware considerations](installation.md#hardware-considerations).

## Reproducing measurements

1. Export the desired model scale with an explicit input resolution and precision (`--bits`).
2. Run `animalpose-cli infer` on a clip long enough to amortize startup warmup (the pipeline runs one un-timed warmup pass before collecting stage averages).
3. Compare the printed `Stage averages: preprocess | inference | postprocess | total` summary.

Expect variance across drivers, power limits, and thermal conditions.

## Limitations

- **Preprocessing and postprocessing**: GPU/edge tables report network forward latency; host preprocessing, decoding, and video encoding add overhead (and often dominate on CPU).
- **Multi-camera throughput**: each stream incurs independent decode and inference cost.
- **Training speed**: depends heavily on disk I/O, caching (`--cache`), and CPU augmentation workers; enable `--profile` to log `train_profile/epoch_ms` in `training.jsonl`.
