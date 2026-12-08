# Benchmarking and evaluation

This page covers what the numbers mean, how to produce them on your own split, and what
"reproducing a published row" actually requires.

## What is measured

Two things, separately:

- **Accuracy** — how close the predicted keypoints are, scored against the labels.
- **Latency** — how long one forward pass takes on a given device.

They are measured by different tools and are not interchangeable: a fast model that is
inaccurate is not better than a slow one that works. `val` reports per-stage forward timing
(`speed/preprocess_ms`, `speed/inference_ms`, `speed/postprocess_ms`, CUDA-synchronized, per
crop for AnimalViTPose and per image for AnimalRTPose), but that is a forward micro-benchmark,
not end-to-end latency — decoding, letterboxing, tracking and writing frames live outside it.

## Metrics

| Metric | Definition | Sensitive to |
|---|---|---|
| `COCO/AP` (or `YOLO/AP`) | mean average precision over OKS thresholds 0.50:0.95 (`AP50` and `AP75` are also reported) | everything; the headline number |
| `COCO/AR` | mean average recall over the same thresholds | missed instances |
| `PCK` | fraction of keypoints within a distance threshold, normalized by instance scale | coarse localization |
| `AUC` | area under the PCK curve across thresholds | the shape of the error distribution |
| `EPE` | end-point error in pixels (alongside `RMSE` and `EPE-p50`–`EPE-p99` percentiles) | absolute localization, per keypoint |
| `speed/preprocess_ms`, `speed/inference_ms`, `speed/postprocess_ms` | per-stage forward timing (per crop top-down, per image one-stage); plus `images` and `instances` counts | hardware and batch; not end-to-end latency |

AP is the one to compare across models; EPE is the one to look at when a single landmark is
off.

### OKS sigmas

AP needs one positive sigma per keypoint, set as `kpt_oks_sigmas` in the dataset descriptor.
The sigmas encode how tolerant the metric is for each landmark — a wrist and an eye do not
deserve the same tolerance.

If the key is omitted, the trainer warns and falls back to a uniform `1 / K`. That keeps AP
computable but makes it incomparable with published numbers, which use per-keypoint sigmas.

## Running a benchmark

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt \
    --output-dir engine/val-benchmark
```

The run writes `metrics.json` with the aggregate numbers and the per-keypoint breakdown. What
determines whether the number is comparable:

1. **the same split** — `val` scores the configured validation split; `--split train`/`val`/`test`
   scores another one, and `metrics.json` records which ran. Keep it identical across runs;
2. **the same sigmas** — from the dataset descriptor;
3. **the same decoder** — the shipped decoder, not a separate evaluation harness.

Change any of the three and the number moves for reasons that have nothing to do with the
model.

## Comparing runs

Because the split, the sigmas and the decoder are fixed by the project, two `val` runs on the
same project are directly comparable — different checkpoints, different scales, different
augmentation settings.

```bash
animalpose-cli val --config configs/engine.yaml --weights runA/best.pt --output-dir engine/valA
animalpose-cli val --config configs/engine.yaml --weights runB/best.pt --output-dir engine/valB
```

To compare across model families, create both projects from the same dataset descriptor. The
top-down family will additionally need boxes at validation time; those come from the split's
annotations, so the comparison stays fair.

## Published numbers

The README carries five tables, measured once on fixed hardware:

- AnimalRTPose accuracy on AnimalPose at 640×640, per scale;
- inference latency on NVIDIA GPUs, per scale;
- latency on edge devices, per scale;
- AnimalViTPose accuracy on AP10K at 256×256, per variant;
- AnimalPoseTracker inference time per tested machine and compute unit.

They are measurements, not a benchmark framework: there is no script that regenerates the
tables, and the hardware is named because latency without a device is meaningless.

## Reproducing a row

To reproduce an accuracy row:

1. `create` a project on the same dataset descriptor (`animalpose` or `ap10k`);
2. train with the published scale and input size;
3. run `val` and read `COCO/AP` (or `YOLO/AP`, matching `best_metric`).

Expect small differences: the split files, the augmentation schedule and the random seed all
move the last decimal. A number within a point of the table means you reproduced it; a number
several points off usually means a different split or a missing `kpt_oks_sigmas`.

To reproduce a latency row, export the artifact for that device and time a forward pass with
the same input size and precision. The `speed/*` keys in `metrics.json` cover only the forward
stages — end-to-end latency needs the deployment path (`infer` prints stage averages plus total
FPS at the end of a run).
