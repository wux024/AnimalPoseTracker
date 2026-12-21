# Pretrained weights and public benchmark datasets

AnimalPoseTracker packages two resources: pretrained initialization checkpoints (fetched into `<project>/pretrained/`) and 27 public benchmark dataset descriptors (schema YAMLs without images). It does not host datasets or a collection of species-specific trained checkpoints.

## Pretrained checkpoints

- **`animalposetracker/cfg/models/animalrtpose.yaml`**: `pretrained_urls` lists one full pose checkpoint URL per scale (`n`, `s`, `m`, `l`, `x`). Expected local filename: `pretrained/animalrtpose-<scale>.pt`.
- **`animalposetracker/cfg/models/animalvitpose.yaml`**: `model_variants` lists MAE ViT backbone initialization URLs for `small`, `base`, `large`, and `huge`. Expected local filename: `pretrained/mae_pretrain_vit_<variant>_20230913.pth`.

### Download behavior

Nothing is downloaded during `pip install` or `animalpose-cli create`:

- **AnimalViTPose**: both CLI `train` and GUI/`project.train()` automatically download the MAE backbone checkpoint into `<project>/pretrained/` on first use.
- **AnimalRTPose**: GUI and `project.train()` automatically download `animalrtpose-<scale>.pt` into `<project>/pretrained/` on first use. On CLI `train`, place the checkpoint at `<project>/pretrained/animalrtpose-<scale>.pt`, pass `--pretrained /path/to/checkpoint.pt`, or pass `--no-pretrained` to train from scratch.

## Public benchmark descriptors

`animalposetracker/cfg/datasets/` contains 27 registered YAML descriptors resolved by `create --dataset <name>`. Each descriptor begins with the dataset source URL and license note where available.

| Category | Examples |
|---|---|
| Multi-species benchmarks | `animalpose`, `ap10k`, `apt36k`, `atrw`, `horse10` |
| Single-species datasets | `trimouse`, `topviewmouse`, `fish`, `fly`, `locust` |
| Human pose | `coco-pose`, `lsp` |

Descriptors contain keypoint layouts, skeletons, OKS sigmas (where published), and split folder names. They do not include images or annotations.

### Training on a benchmark descriptor

```bash
animalpose-cli create --dataset ap10k --workspace projects --name ap10k --worker me \
    --model AnimalRTPose --scale S --date run1
# Place AP10K images and annotations in datasets/ (or update path: in configs/dataset.yaml)
animalpose-cli train --config projects/ap10k-me-AnimalRTPose-S-run1/configs/engine.yaml \
    --no-pretrained
animalpose-cli val --config projects/ap10k-me-AnimalRTPose-S-run1/configs/engine.yaml \
    --weights projects/ap10k-me-AnimalRTPose-S-run1/engine/train/weights/best.pt
```

To fine-tune from a local checkpoint instead of training from scratch, pass `--pretrained pretrained/best.pt --freeze 10` for `AnimalRTPose` (or `--freeze 1` for `AnimalViTPose`). See [Fine-tuning](recipes/fine_tuning.md).

## Scope limits

- No task-specific or species-specific model zoo is hosted by this repository.
- No multi-species generalist checkpoint is bundled.
- No dataset files are mirrored; download datasets from their original hosts.

## Common issues

| Symptom | Cause and fix |
|---|---|
| `create` cannot resolve a dataset name | Not one of the 27 packaged descriptors; pass a YAML path or inline `--keypoints`/`--classes` |
| Download stalls during training | Checkpoint host unreachable; download manually into `<project>/pretrained/` or pass `--no-pretrained` |
| AP far below published tables | Different split, resolution, `oks_area_mode`, or missing `kpt_oks_sigmas` |
