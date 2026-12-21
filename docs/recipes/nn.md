# Editing model graphs

Model architectures are defined in `configs/model.yaml` as ordered lists of `[from, repeats, module, args]` rows under `backbone` and `head`.

## Row format

- `from`: previous layer (`-1`), layer index, or list of layer indices (for `Concat` or multi-input heads).
- `repeats`: integer repeat count (`1` for single modules).
- `module`: registered class name in `animalposetracker/engine/nn/registry.py`.
- `args`: positional argument list processed by the module's registry rule. Only `ViT` accepts trailing keyword configuration dicts (`patch_cfg`, `vit_options`).

## Changing model scale

For `AnimalRTPose`, compound scaling constants (`[depth, width, max_channels]`) are stored under `scales:`. For `AnimalViTPose`, variants (`small`, `base`, `large`, `huge`) are stored under `model_variants:`. Choose the scale at project creation with `animalpose-cli create --scale <scale>` (stored in `project.yaml:model_scale`).

## Dry-run validation without PyTorch

`animalposetracker/engine/nn/spec.py` parses a model YAML and infers channel counts and per-layer spatial ratios without importing PyTorch (`builder.py` computes actual head strides with a dummy forward pass). Validate edits before training with:

```bash
python -m animalposetracker.engine.nn configs/model.yaml -s n
```

Note that `animalpose-cli create` does not invoke `spec.parse`.
