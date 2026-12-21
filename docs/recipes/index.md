# Recipes

Short, task-focused references for common commands, configuration keys, and Python APIs.

## Recipe index

| Recipe | Covers |
|---|---|
| [Public API map](HelperFunctions.md) | Key classes and functions by package |
| [Bringing your own dataset](OtherData.md) | Custom dataset descriptors and directory layouts |
| [Inputs and outputs](io.md) | Files read and written by each CLI stage |
| [Editing model graphs](nn.md) | Modifying YAML backbones and heads |
| [Pose analysis workflow](post.md) | Tracking, temporal filtering, and triangulation Python APIs |
| [Batch and multi-camera runs](BatchProcessing.md) | Running predictions across folders and multiple cameras |
| [3D association and rendering](three_d_association.md) | `index` vs. `epipolar` association and render commands |
| [Export formats and the inference runtime](DeploymentFormats.md) | Export targets, pip extras, precision support, and calibration sets |
| [Fine-tuning](fine_tuning.md) | Freezing layers and adapting checkpoints to new layouts |
| [Augmentation and flip tables](flip_and_rotate.md) | Per-family augmentations and `flip_idx` setup |
| [model.yaml breakdown](pose_cfg_file_breakdown.md) | Keys inside `configs/model.yaml` |
| [Hardware and environment tips](TechHardware.md) | GPU/CPU sizing and quick profiling checks |
| [Utility scripts](../utils/index.md) | Scripts under `tools/` |

For full step-by-step workflows, see the [User guide](../main-workflows/user-guide.md).

## Contributing a recipe

Keep new recipes focused on one task, show the minimal working command or Python call, and list exact output paths.
