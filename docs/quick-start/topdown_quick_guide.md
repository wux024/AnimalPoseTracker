# Top-down AnimalViTPose at a glance

The second model family crops each instance from a box, so overlapping animals stop
competing for the same pixels. This page is the shortest path through it; the shared parts of
the workflow are in the [User guide](../main-workflows/user-guide.md).

## When to use the top-down family

| | AnimalRTPose | AnimalViTPose |
|---|---|---|
| Stage | one | two (box, then crop) |
| Needs a detector | no | for unannotated videos (`pose2d`) and live inference (`infer`) |
| Boxes at train/val/`predict --split` | predicted internally | read from the split's annotations |
| Scales | N / S / M / L / X | Small / Base / Large / Huge (`S` / `B` / `L` / `H`) |
| Input | the full frame | one padded crop per instance |
| Best at | real-time, separated animals | overlapping instances, box-accurate data |

Choose top-down when you already trust your boxes: the model then spends its capacity on
keypoints inside a tight crop rather than on separating instances.

## Workflow

### 1. Create the project

```bash
animalpose-cli create --dataset trimouse --workspace projects --name vit --worker me \
    --model AnimalViTPose --scale B --date demo
cd projects/vit-me-AnimalViTPose-B-demo
```

The model family is written into `project.yaml` at creation; it flattens the matching profile from
`cfg/defaults/engine.yaml` into `configs/engine.yaml` and cannot be changed by editing a runtime key.

### 2. Check the boxes

Training, validation, and split prediction read boxes from the split annotations:

```bash
animalpose-cli load .
```

The summary reports the instances per split. An image with no box is invisible to training —
for this family, an unlabeled animal is not "learned as background"; it is simply skipped.

How the crop is built, and where to tune it:

| Setting | Meaning | Lives in |
|---|---|---|
| `preprocessing.bbox_padding` | padding around the box before resizing (default 1.25) | `configs/model.yaml` |
| `image_size` | the square the crop is resized to | `configs/engine.yaml` (`train.training`) |
| `simcc.split_ratio` | SimCC binning granularity (default 2.0) | `configs/model.yaml` |

### 3. Train

```bash
animalpose-cli train --config configs/engine.yaml --epochs 100 --batch-size 16 --device 0
```

The profile defaults to `AdamW` (`auto` also selects `AdamW` for this family). Training reads the boxes from the labels and applies the
same crop-and-normalize path that deployment uses, so what you validate is what you serve.

### 4. Validate

```bash
animalpose-cli val --config configs/engine.yaml \
    --weights engine/train/weights/best.pt
```

Flip test-time augmentation is **off** by default here, so the reported AP matches the
shipped SimCC decoder. Set `pose2d.flip_tta: true` in `configs/analysis.yaml` (in analysis projects) to enable it and expect higher numbers
than the deployment path produces.

### 5. Predict

```bash
animalpose-cli predict --config configs/engine.yaml --split test
```

Split prediction takes each instance box from the selected split's COCO annotations, crops it, runs the ViT, and
maps the SimCC points back to the source frame, writing `engine/predict/coco.json` and rendered images under `engine/predict/images/`. (For project videos in an `--analysis` project, run `animalpose-cli pose2d --detector-weights <detector.pt>`.)

### 6. Compare with the one-stage family

Run both families on the same dataset descriptor and split, then compare `metrics.json`:

```bash
animalpose-cli val --config configs/engine.yaml --weights engine/train/weights/best.pt
```

The numbers are directly comparable: same split, same OKS sigmas, same evaluation code. What
differs is the box source — AnimalRTPose predicts its own, AnimalViTPose is handed the
annotated ones. On clean boxes the top-down family usually wins on accuracy; on deployment
data without boxes, the one-stage family is the only one that runs unaided.

### 7. Deploy with a detector

Live inference is the one place the top-down family needs boxes it does not have:

```bash
animalpose-cli infer --config infer.yaml --detector-weights detector.onnx
```

Without `--detector-weights`, the inferencer refuses a SimCC artifact and names the flag. With
it, the stream becomes: detector → box → crop → ViT → points mapped back.

Export the pose model first; the detector is any artifact that emits boxes:

```bash
animalpose-cli export --config configs/engine.yaml \
    --weights engine/train/weights/best.pt --format onnx --dynamic --opset 17
```

The sidecar records the SimCC head, so the inferencer knows which decoder to apply.
