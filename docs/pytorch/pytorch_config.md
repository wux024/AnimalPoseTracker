# Configuration file reference

AnimalPoseTracker reads configuration from three layers. Every value has one
home, and the layers only decide "default vs project vs this command":

1. **Package defaults** — shipped with the package and not edited in normal use:
   `animalposetracker/cfg/defaults/engine.yaml` (`common.device`, `train`, `metrics`, `export`) and
   `animalposetracker/cfg/defaults/analysis.yaml` (`common.filtered_2d`/`filtered_3d`, `pose2d`, `pose3d`, `calibrate`, `render`, `filter_2d`, `filter_3d`, `angles`, `pipeline`).
2. **The project's files** — carried by each project and edited freely:
   - `project.yaml` — identity (`project_name`, `worker`, `model_type`, `model_scale`, `date`, `sources`, `analysis`, `public_dataset`).
   - `configs/dataset.yaml` — the data and its shape (classes, keypoints,
     skeleton, flip table, OKS sigmas). The shape's single home.
   - `configs/model.yaml` — the model's architecture graph.
   - `configs/engine.yaml` — the project's engine parameters, sectioned by
     flow (`common`, `train`, `metrics`, `export`). Starts as a flattened snapshot of the
     selected model profile plus every explicit override a run has recorded, so
     the file always reflects what the project actually used.
   - `configs/analysis.yaml` — offline analysis parameters (present in analysis projects only: `common.filtered_2d`/`filtered_3d`, `pose2d`, `pose3d`, `calibrate`, `render`, `filter_2d`, `filter_3d`, `angles`, `pipeline`).
   - `configs/cameras.yaml` — calibrated multi-camera rig (present in analysis projects only).
3. **This run** — command-line flags (or the GUI's own controls) override
   everything and are recorded back into `configs/engine.yaml` (or `configs/analysis.yaml` for analysis scopes); the same key
   name is used at every layer. Run-level keys (`--project`, `--name`,
   `--no-overwrite`, `--device`) describe the run, not the project, and are never
   written back.

The `infer` pipeline is deliberately independent: it reads no project files,
only command-line arguments and the artifact's sidecar metadata, so an
exported model can be taken to any machine as-is.

Resolution and its rules live in `animalposetracker/config/` (registry,
defaults, resolver, writer); nothing else reads or writes the project YAMLs.

## Adding or changing a key

1. Register it in `animalposetracker/config/schema.py` (name, scope, group,
   type, apply level, GUI visibility, one-line note) and list the configure
   forms it belongs to in `views` (`train` / `evaluate` / `infer` / `export`)
   -- the GUI's parameter trees are generated from that annotation, so a key
   with `views` shows up on those forms with no other change.
2. Give it a default in `animalposetracker/cfg/defaults/engine.yaml` or `animalposetracker/cfg/defaults/analysis.yaml`.
3. Run the tests (`tests/test_config_schema.py` checks the two stay aligned)
   and refresh this document:
   `python -m animalposetracker.config.docs --write docs/pytorch/pytorch_config.md`.

New projects receive the key automatically; existing test-stage projects are
rebuilt rather than migrated (see the refactor plan, 2026-10-14).

## Reference

<!-- BEGIN GENERATED REFERENCE -->

This reference mirrors the key registry (`animalposetracker/config/schema.py`) and the defaults files (`animalposetracker/cfg/defaults/engine.yaml`, `animalposetracker/cfg/defaults/analysis.yaml`). Run `python -m animalposetracker.config.docs --write docs/pytorch/pytorch_config.md` after changing the registry.

### Scope `train`

**`train.run`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `model` | str | — | build | hidden | Model graph path (derived from the project layout, not persisted) |
| `data` | str | — | build | hidden | Dataset path (derived from the project layout, not persisted) |
| `num_workers` | int | 8 | build | form | Data loading worker count |
| `time_hours` | float | `null` | build | advanced | Training time cap in hours; overrides epochs when set |
| `cache` | bool / str | True | build | form | Data cache: false / true (ram) / ram / disk |
| `fraction` | float | 1.0 | build | form | Fraction of the training set to use |
| `profile` | bool | False | build | advanced | Per-stage timing profile |
| `plots` | bool | True | build | form | Save training curve plots |
| `validation_enabled` | bool | True | build | form | Run validation during training |
| `seed` | int | 0 | build | form | Random seed; ViTPose projects start at 21 |
| `deterministic` | bool | True | build | advanced | Deterministic algorithms |
| `save` | bool | True | build | form | Save checkpoints |
| `save_period` | int | 0 | build | advanced | Save an epoch checkpoint every N epochs; 0 = off |
| `pretrained` | bool | True | build | form | Start from pretrained weights |
| `pretrained_weights` | str | `null` | build | advanced | Explicit pretrained weights path |
| `verbose` | bool | True | build | advanced | Verbose logging |
| `resume` | bool / str | False | build | form | Resume from the latest checkpoint |
| `resume_from` | str | `null` | build | hidden | Resume from a specific full checkpoint |
| `channels_last` | bool | `null` | build | advanced | Explicit channels_last switch; null = auto |

**`train.training`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `gradient_accumulation_steps` | int | `null` / 1 (RTPose / ViTPose) | build | advanced | Gradient accumulation steps |
| `gradient_clip_norm` | float | 10.0 / 1.0 (RTPose / ViTPose) | build | advanced | Gradient clipping norm; null = off |
| `lr_milestones` | list | `null` / `[460, 490]` (RTPose / ViTPose) | build | advanced | MultiStep learning-rate milestones |
| `validation_interval` | int | 1 / 10 (RTPose / ViTPose) | build | advanced | Run validation every N epochs |
| `log_interval` | int | 1 / 50 (RTPose / ViTPose) | build | advanced | Log every N batches |
| `epochs` | int | 1000 / 500 (RTPose / ViTPose) | build | form | Training epochs |
| `batch_size` | int | 16 / 64 (RTPose / ViTPose) | build | form | Training batch size ('auto' on the training CLI probes powers of two from 512 down to 8, keeps the largest that fits 60% of the GPU memory, and never exceeds the training image count) |
| `validation_batch_size` | int | `null` / 32 (RTPose / ViTPose) | build | advanced | Validation batch size |
| `image_size` | int | 640 / 256 (RTPose / ViTPose) | build | form | Model input size (a model property; follows the model recipe) |
| `optimizer` | str | `auto` / `AdamW` (RTPose / ViTPose) | build | form | Optimizer (auto, or a concrete name) |
| `learning_rate` | float | 0.01 / 0.0005 (RTPose / ViTPose) | build | form | Initial learning rate |
| `final_lr_factor` | float | 0.01 / — (RTPose / ViTPose) | build | form | Final learning-rate factor |
| `momentum` | float | 0.937 / 0.9 (RTPose / ViTPose) | build | form | SGD momentum / Adam beta1 |
| `weight_decay` | float | 0.0005 / 0.1 (RTPose / ViTPose) | build | form | Weight decay |
| `warmup_epochs` | float | 3.0 / — (RTPose / ViTPose) | build | form | Warmup epochs |
| `warmup_iters` | int | — / 500 (RTPose / ViTPose) | build | advanced | Warmup iterations (alternative to warmup_epochs) |
| `warmup_start_factor` | float | — / 0.001 (RTPose / ViTPose) | build | advanced | Warmup start learning-rate factor |
| `warmup_momentum` | float | 0.8 / — (RTPose / ViTPose) | build | advanced | Warmup start momentum |
| `warmup_bias_lr` | float | 0.1 / — (RTPose / ViTPose) | build | advanced | Warmup learning rate for the bias group |
| `nominal_batch_size` | int | 64 / — (RTPose / ViTPose) | build | advanced | Nominal batch size (used to scale the learning rate) |
| `cosine_schedule` | bool | False / — (RTPose / ViTPose) | build | form | Cosine learning-rate schedule |
| `amp` | bool / str | True / False (RTPose / ViTPose) | build | form | Mixed-precision training: false, true, or a precision name (fp16/bf16/fp32). 'true' probes fp16 -> bf16 -> fp32 with a synthetic forward at startup and takes the first that stays finite; falling back to fp32 halves the batch and doubles the gradient accumulation |
| `ema` | bool | True / False (RTPose / ViTPose) | build | form | Exponential moving average |
| `close_mosaic` | int | 10 / — (RTPose / ViTPose) | build | form | Disable mosaic for the last N epochs |
| `layer_decay_rate` | float | `null` / per-scale (`0.8`/`0.75`/`0.8`/`0.85`) (RTPose / ViTPose) | build | advanced | ViT layer decay rate (`layer_decay_rate_by_scale` in defaults) |

**`train.schedule`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `lr_gamma` | float | 0.1 | build | advanced | Learning-rate decay at milestones |
| `best_metric` | str | `YOLO/AP` | build | advanced | Best-checkpoint metric (COCO/AP or YOLO/AP) |
| `best_metric_mode` | str | `max` | build | advanced | Selection direction: max / min |
| `early_stopping_patience` | int | 300 | build | form | Early-stopping patience in epochs |
| `single_cls` | bool | False | build | advanced | Train multi-class data as a single class |
| `multi_scale` | float | 0.0 | build | advanced | Multi-scale jitter half-width (0 disables; 0.2 means image_size * (1 +/- 0.2)) |
| `freeze` | int / list | `null` | build | advanced | Freeze the first n layers, or explicit layer indices |

**`train.loss`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `box_loss_weight` | float | 7.5 / — (RTPose / ViTPose) | build | form | Box regression loss weight |
| `class_loss_weight` | float | 0.5 / — (RTPose / ViTPose) | build | form | Classification loss weight |
| `distribution_loss_weight` | float | 1.5 / — (RTPose / ViTPose) | build | form | DFL distribution loss weight |
| `keypoint_loss_weight` | float | 12.0 / — (RTPose / ViTPose) | build | form | Keypoint loss weight |
| `visibility_loss_weight` | float | 1.0 / — (RTPose / ViTPose) | build | form | Visibility loss weight |
| `label_sigma` | float | — / 6.0 (RTPose / ViTPose) | build | advanced | SimCC label Gaussian sigma |
| `kl_beta` | float | — / 1.0 (RTPose / ViTPose) | build | advanced | SimCC KL loss beta |

**`train.augmentation`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `hsv_h` | float | 0.015 / — (RTPose / ViTPose) | build | advanced | Hue augmentation gain |
| `hsv_s` | float | 0.7 / — (RTPose / ViTPose) | build | advanced | Saturation augmentation gain |
| `hsv_v` | float | 0.4 / — (RTPose / ViTPose) | build | advanced | Value augmentation gain |
| `degrees` | float | 0.0 / — (RTPose / ViTPose) | build | advanced | Rotation augmentation (+/- degrees) |
| `translate` | float | 0.1 / — (RTPose / ViTPose) | build | advanced | Translation augmentation fraction |
| `scale` | float | 0.5 / — (RTPose / ViTPose) | build | advanced | Scale augmentation gain |
| `shear` | float | 0.0 / — (RTPose / ViTPose) | build | advanced | Shear augmentation (+/- degrees) |
| `perspective` | float | 0.0 / — (RTPose / ViTPose) | build | advanced | Perspective augmentation |
| `flipud` | float | 0.0 / — (RTPose / ViTPose) | build | advanced | Vertical flip probability |
| `fliplr` | float | 0.5 / — (RTPose / ViTPose) | build | advanced | Horizontal flip probability |
| `bgr` | float | 0.0 / — (RTPose / ViTPose) | build | advanced | BGR channel-swap probability |
| `mosaic` | float | 1.0 / — (RTPose / ViTPose) | build | advanced | Mosaic probability |
| `mixup` | float | 0.0 / — (RTPose / ViTPose) | build | advanced | MixUp probability |
| `horizontal_flip_probability` | float | — / 0.5 (RTPose / ViTPose) | build | advanced | Horizontal flip probability |
| `half_body_probability` | float | — / 0.3 (RTPose / ViTPose) | build | advanced | Half-body crop probability |
| `half_body_upper_probability` | float | — / 0.7 (RTPose / ViTPose) | build | advanced | Probability that a half-body crop keeps the upper body |
| `half_body_scale_factor` | float | — / 1.5 (RTPose / ViTPose) | build | advanced | Half-body crop scale factor |
| `bbox_shift_probability` | float | — / 0.3 (RTPose / ViTPose) | build | advanced | Box shift probability |
| `bbox_shift_factor` | float | — / 0.16 (RTPose / ViTPose) | build | advanced | Box shift factor |
| `bbox_scale_factor` | float | — / 0.5 (RTPose / ViTPose) | build | advanced | Box scale factor |
| `bbox_rotation_probability` | float | — / 0.6 (RTPose / ViTPose) | build | advanced | Box rotation probability |
| `bbox_rotation_factor` | float | — / 80.0 (RTPose / ViTPose) | build | advanced | Box rotation factor (degrees) |

### Scope `common`

**`common`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `device` | str | `auto` | build | form | Device (auto, or a concrete device name) |
| `filtered_2d` | bool | False | build | advanced | Analysis reads the smoothed 2D tables |
| `filtered_3d` | bool | False | build | advanced | Analysis reads the smoothed 3D tables |

### Scope `pose2d`

**`pose2d`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `oks_nms_threshold` | float | 0.9 | build | advanced | OKS-NMS threshold for pose NMS |
| `keypoint_score_threshold` | float | 0.2 | build | advanced | AnimalViTPose validation keypoint filter threshold |
| `flip_tta` | bool | False | build | advanced | AnimalViTPose validation flip TTA |
| `source` | str | `null` | build | form | Default input source (image / video / directory / glob) |
| `split` | str | `auto` | build | advanced | Dataset split used when no source is given: auto / train / val / test |
| `confidence` | float | 0.25 | live | form | Prediction confidence threshold |
| `iou` | float | 0.7 | live | form | Prediction NMS IoU |
| `max_det` | int | 300 | live | form | Max detections per image |
| `agnostic_nms` | bool | False | live | form | Class-agnostic NMS |
| `keypoint_confidence` | float | 0.25 | live | form | Keypoint draw/filter threshold |
| `show_labels` | bool | True | live | form | Draw class labels |
| `show_conf` | bool | True | live | form | Draw confidence |
| `show_boxes` | bool | True | live | form | Draw detection boxes |
| `show_keypoints` | bool | True | live | form | Draw keypoints |
| `show_skeletons` | bool | False | live | form | Draw skeleton lines |
| `line_width` | int | 2 | live | form | Box/skeleton line width |
| `point_radius` | int | 4 | live | form | Keypoint radius |
| `video_batch` | int | 8 | build | advanced | Frames per forward pass when predicting project videos; 1 disables batching |

### Scope `export`

**`export`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `format` | str | `null` | build | form | Export format (onnx / engine / rknn / ...) |
| `bits` | str | `fp32` | build | form | Export precision: fp32 / fp16 / int8 |
| `dynamic` | bool | False | build | advanced | Dynamic axes / dynamic batch |
| `simplify` | bool | True | build | advanced | ONNX graph simplification (onnxslim) |
| `opset` | int | 17 | build | advanced | ONNX opset version |
| `workspace` | float | 4.0 | build | advanced | TensorRT workspace (GiB) |
| `rknn_target` | str | `rk3588` | build | advanced | Rockchip NPU target (e.g. rk3588) |
| `optimize` | bool | False | build | advanced | TorchScript mobile optimization |
| `keras` | bool | False | build | hidden | Keras export (errors when unsupported) |
| `nms` | bool | False | build | hidden | Embed NMS into the graph (errors when unsupported) |

### Scope `metrics`

**`metrics`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `oks_area_mode` | str | `bbox` | build | advanced | OKS area basis: annotation / bbox |
| `pck_threshold` | float | 0.05 | build | advanced | PCK threshold (as a fraction of the normalized distance) |
| `auc_norm_factor` | float | 30.0 | build | advanced | AUC normalization factor |
| `auc_thresholds` | int | 20 | build | advanced | AUC threshold sample count |
| `coco_max_detections` | int | 20 | build | advanced | COCO evaluation max detections per image |

### Scope `pipeline`

**`pipeline`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `angles` | bool | True | build | advanced | Run angles after pose3d |

### Scope `pose3d`

**`pose3d`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `association` | str | `index` | build | form | Cross-camera association: index or epipolar |
| `max_sampson` | float | 25.0 | build | form | Epipolar association: reject pairings beyond this median Sampson distance |
| `backend` | str | `numpy` | build | form | Batched solver backend: auto / numpy / numba / jax-gpu |
| `refine` | bool | True | build | form | Per-joint least-squares polish after the batched solve |
| `confidence_threshold` | float | 0.05 | build | form | Drop 2D points below this confidence before triangulation |
| `reprojection_threshold` | float | 8.0 | build | form | Drop triangulated points above this reprojection error |
| `min_views` | int | 2 | build | form | Minimum camera views for a 3D point |

### Scope `calibrate`

**`calibrate`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `board_squares` | str | `10x7` | build | form | ChArUco board squares, e.g. 10x7 |
| `square_size` | float | 22.0 | build | form | Square side in millimetres |
| `marker_size` | float | 16.5 | build | form | ArUco marker side in millimetres |
| `dictionary` | str | `DICT_4X4_50` | build | form | ArUco dictionary name |
| `frame_step` | int | 0 | build | form | Sample every n-th frame; 0 = auto |
| `max_frames` | int | 300 | build | form | Maximum sampled frames per view |
| `min_corners` | int | 12 | build | form | Minimum corners per usable frame |
| `intrinsic_frames` | int | 60 | build | form | Frames used for the intrinsic solve |
| `holdout` | float | 0.2 | build | form | Fraction of frames held out for validation |
| `skip_joint` | bool | False | build | form | Use the PnP median without bundle adjustment |
| `world_unit` | str | `mm` | build | form | World unit: mm / cm / m |
| `sync` | str | `hardware` | build | form | Capture sync: hardware / software / unknown |

### Scope `render`

**`render`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `fps` | float | 30.0 | build | form | Output frame rate |
| `stride` | int | 1 | build | form | Keep every n-th frame |
| `width` | int | 960 | build | form | 3D view width |
| `height` | int | 720 | build | form | 3D view height |
| `max_width` | int | 640 | build | form | 2D source panel width |
| `zoom` | float | 0.85 | build | form | 3D camera zoom |
| `revolve` | bool | False | build | form | Revolve the 3D view once over the clip |
| `azimuth` | float | 0.0 | build | form | Fixed azimuth when not revolving |
| `elevation` | float | 0.0 | build | form | Fixed elevation when not revolving |

### Scope `filter_2d`

**`filter_2d`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `method` | str | `savgol` | build | form | Smoothing method: median or savgol |
| `window` | int | 5 | build | form | Smoothing window length |
| `polyorder` | int | 2 | build | form | Savitzky-Golay polynomial order |
| `workers` | int | 0 | build | form | Worker processes (`0` = one per table capped at CPU count; `1` = single process) |

### Scope `filter_3d`

**`filter_3d`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `method` | str | `savgol` | build | form | Smoothing method: median or savgol |
| `window` | int | 5 | build | form | Smoothing window length |
| `polyorder` | int | 2 | build | form | Savitzky-Golay polynomial order |
| `workers` | int | 0 | build | form | Worker processes (`0` = one per table capped at CPU count; `1` = single process) |

### Scope `angles`

**`angles`**

| key | type | default | apply | visibility | notes |
|---|---|---|---|---|---|
| `joints` | list | `[]` | build | form | Angle triples: [[a, b, c], ...], names or indices |

<!-- END GENERATED REFERENCE -->
