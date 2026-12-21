# PyTorch guides

Technical documentation for the training, configuration, architecture, and evaluation stack built on PyTorch. Intended for developers modifying models, loss functions, or training recipes.

| Page | Covers |
|---|---|
| [Training and evaluation guide](user_guide.md) | Training loop, optimizer selection, EMA, AMP, DDP, outputs |
| [Configuration reference](pytorch_config.md) | Full key registry generated from `animalposetracker/config/schema.py` |
| [Model architectures](architectures.md) | YAML graph format, `AnimalRTPose`, `AnimalViTPose`, module registry |
| [Benchmarking and evaluation](benchmarking.md) | Metrics (`YOLO/AP`, `COCO/AP`, `PCK`, `AUC`, `EPE`, `RMSE`), OKS sigmas |

## Design overview

Two model families share a single training loop, CLI, evaluator, and export pipeline:

- **AnimalRTPose**: single-stage CSPNeXt backbone with a multi-scale `YOLOPoseHead`.
- **AnimalViTPose**: top-down `ViT` backbone with a `SimCCHead`.

Adding a model variant involves registering modules in `animalposetracker/engine/nn/registry.py` and defining the graph in a model YAML file.

For day-to-day CLI usage, start with the [User guide](../main-workflows/user-guide.md) and use [Configuration reference](pytorch_config.md) for key lookups.
