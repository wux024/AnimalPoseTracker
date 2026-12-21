# Model architectures

Models are defined as declarative YAML graphs under `animalposetracker/cfg/models/`, parsed by `animalposetracker/engine/nn/spec.py` (torch-free), and instantiated by `animalposetracker/engine/nn/builder.py`.

## Graph YAML structure

Each model YAML specifies:

- `nc`: class count (`1` for class-agnostic top-down `AnimalViTPose`).
- `kpt_shape`: `[K, D]` (number of keypoints and dimensions per keypoint, typically `3` for `(x, y, visibility)`).
- `backbone`: list of layer rows `[from, repeats, module, args]`.
- `head`: list of layer rows ending with `YOLOPoseHead` or `SimCCHead`.

## AnimalRTPose

File: `animalposetracker/cfg/models/animalrtpose.yaml`

- **Architecture**: CSPNeXt backbone (`STEM`, `Conv`, `CSPNeXtBlock`), PAN/FPN neck (`nn.Upsample`, `Concat`, `CSPNeXtBlock`), and a three-scale `YOLOPoseHead` at strides 8, 16, and 32.
- **Scales**: `scales` defines `[depth, width, max_channels]` compound scaling factors for `n`, `s`, `m`, `l`, and `x`.
- **Pretrained weights**: `pretrained_urls` lists one full pose checkpoint URL per scale. GUI and `project.train()` download them automatically into `<project>/pretrained/animalrtpose-<scale>.pt`; CLI `train` expects that file locally (or `--pretrained <path>` / `--no-pretrained`).

## AnimalViTPose

File: `animalposetracker/cfg/models/animalvitpose.yaml`

- **Architecture**: two-layer graph consisting of a single `ViT` backbone (positional argument list) followed by `SimCCHead`.
- **Variants**: `model_variants` defines `embed_dims`, `num_layers`, `num_heads`, `feedforward_channels`, `drop_path_rate`, and `pretrained_url` (MAE ViT backbone) for `small`, `base`, `large`, and `huge`.
- **Dynamic sizing**: at build time, `input_size` and `in_featuremap_size` (`image_size // patch_size`) are derived from `image_size` and the ViT patch size. `simcc.split_ratio` (default `2.0`) is a fixed configuration parameter.
- **Preprocessing**: `preprocessing` stores `pixel_mean`, `pixel_std`, and `bbox_padding` (`1.25`), copied into exported sidecar metadata for deployment inference.

## Row grammar and registry rules

Each YAML row has four elements:

```yaml
- [from, repeats, module, args]
```

- `from`: `-1` for the previous layer output, an integer layer index, or a list of indices (for example `[-1, 6]` in `Concat`, or `[[14, 17, 20]]` in `YOLOPoseHead`).
- `repeats`: repeat count for blocks such as `CSPNeXtBlock` (default `1`).
- `module`: module name registered in `animalposetracker/engine/nn/registry.py`.
- `args`: positional argument list. Note that registry rule functions transform these arguments (for example, prepending input channels, applying width scaling, inserting head channel lists, or packing trailing config dicts for `ViT`).

Because `spec.py` is torch-free, you can validate a model YAML without PyTorch using:

```bash
python -m animalposetracker.engine.nn path/to/model.yaml -s n
```

(This dry-run validator is separate from `animalpose-cli create`, which copies the built-in model YAML.)

## Output decoders and unimplemented families

- `animalposetracker/postprocessing/output_decoders.py` defines deployment decoders for `ultralytics_yolo_pose_raw`, `ultralytics_yolo_pose_nms`, `ultralytics_yolo_pose_end2end`, `mmpose_simcc`, and the reserved `mmpose_rtmo_mmdeploy` schema.
- **RTMO is not implemented on this branch**: there is no RTMO model YAML, backbone registration, assigner, or loss in `animalposetracker/`. Only the reserved `mmpose_rtmo_mmdeploy` output decoder schema exists for deployment compatibility.
