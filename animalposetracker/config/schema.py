"""The configuration schema: one registry entry per configuration key.

This module is the single place where a configuration key is *defined* -- its
canonical name, which scope and group it lives in, its type, when it takes
effect and whether the GUI shows it. Default *values* live in the defaults
files under ``cfg/defaults/`` (``engine.yaml``, ``analysis.yaml``); this registry
describes the keys those files and the project's ``engine.yaml`` / ``analysis.yaml`` may carry.

The registry is data, not code: the resolver, the CLI builders, the GUI and
the generated documentation all read it, so none of them can drift from the
others (a key renamed here is renamed everywhere).

Terminology (mirrors the W0 concept dictionary, 2026-10-14):

- ``scope``: which flow group the key belongs to -- ``train`` (training and
  its validation mode), ``common`` (shared across flows), ``metrics``
  (scoring conventions, used by evaluate and predict alike), ``export``,
  and the analysis scopes in ``analysis.yaml`` (``pose2d``, ``pose3d``,
  ``calibrate``, ``render``, ``filter_2d``, ``filter_3d``, ``angles``,
  ``pipeline``). The ``infer`` pipeline deliberately has no scope: it reads
  no project files (see the refactor plan, section 2.3).
- ``group``: the sub-section inside a scope. Train keys live under
  ``run`` / ``schedule`` / ``training`` / ``loss`` / ``augmentation`` (the
  project stores them flat; the bundled recipe keeps the per-model profiles).
  Other scopes mostly sit at the top of their section.
- ``apply``: when a change takes effect for a live run -- ``build`` (session
  must be rebuilt), ``live`` (read fresh every frame), ``run_end`` (applied
  when the run finishes).
- ``visibility``: where the GUI shows the key -- ``form`` (regular),
  ``advanced`` (advanced/collapsed), ``hidden`` (the GUI does not show it).
- ``views``: the configure forms the key appears in -- ``train`` / ``evaluate`` /
  ``infer`` / ``export``. The GUI's parameter trees are generated from these
  annotations; a key without views stays off the forms.
  NOT used for compatibility reads (old files are rejected); used to turn a
  stray old spelling into a helpful error message.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

__all__ = [
    "Field",
    "FIELDS",
    "SCOPES",
    "APPLY_MODES",
    "VISIBILITIES",
    "TRAIN_GROUPS",
    "fields",
    "field_for",
    "to_cli_name",
    "display_path",
]


SCOPES: Tuple[str, ...] = (
    "train", "common", "pose2d", "export", "metrics", "pipeline",
    "pose3d", "calibrate", "render", "filter_2d", "filter_3d", "angles",
)
APPLY_MODES: Tuple[str, ...] = ("build", "live", "run_end")
VISIBILITIES: Tuple[str, ...] = ("form", "advanced", "hidden")

TRAIN_GROUPS: Tuple[str, ...] = (
    "run",
    "schedule",
    "training",
    "loss",
    "augmentation",
)


@dataclass(frozen=True)
class Field:
    """One configuration key.

    ``type`` accepts a single type or a tuple of accepted types; ``None``
    (null) is always accepted in addition (a key that is simply not set).
    """

    key: str
    scope: str
    group: str
    type: Any
    note: str
    apply: str = "build"
    visibility: str = "form"
    views: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.type, type):
            object.__setattr__(self, "type", (self.type,))

    def accepts(self, value: Any) -> bool:
        """Whether ``value`` is acceptable for this key (``None`` always is)."""
        if value is None:
            return True
        for expected in self.type:
            if expected is float and isinstance(value, bool):
                continue  # bool is an int in Python; a float key does not take it
            if expected is int and isinstance(value, bool):
                continue
            if isinstance(value, expected):
                return True
        return False

    @property
    def path(self) -> str:
        """Human-readable location, e.g. ``train.models.training.batch_size``."""
        return display_path(self)


def _f(
    key: str,
    scope: str,
    group: str,
    type: Any,
    note: str,
    apply: str = "build",
    visibility: str = "form",
    views: Sequence[str] = (),
) -> Field:
    return Field(key, scope, group, type, note, apply, visibility, tuple(views))


# ---------------------------------------------------------------------------
# train -- runtime (data loading and run control)
# ---------------------------------------------------------------------------

FIELDS: Tuple[Field, ...] = (
    _f("model", "train", "run", str, "Model graph path (derived from the project layout, not persisted)", visibility="hidden", views=("train",)),
    _f("data", "train", "run", str, "Dataset path (derived from the project layout, not persisted)", visibility="hidden", views=("train", "evaluate", "export")),
    _f("num_workers", "train", "run", int, "Data loading worker count", visibility="form", views=("train", "evaluate")),
    _f("time_hours", "train", "run", float, "Training time cap in hours; overrides epochs when set", visibility="advanced", views=("train",)),
    _f("cache", "train", "run", (bool, str), "Data cache: false / true (ram) / ram / disk", visibility="form", views=("train",)),
    _f("fraction", "train", "run", float, "Fraction of the training set to use", visibility="form", views=("train", "export")),
    _f("profile", "train", "run", bool, "Per-stage timing profile", visibility="advanced", views=("train", "evaluate")),
    _f("plots", "train", "run", bool, "Save training curve plots", visibility="form", views=("train", "evaluate")),
    _f("validation_enabled", "train", "run", bool, "Run validation during training", visibility="form", views=("train",)),
    _f("seed", "train", "run", int, "Random seed; ViTPose projects start at 21", visibility="form", views=("train",)),
    _f("deterministic", "train", "run", bool, "Deterministic algorithms", visibility="advanced"),
    _f("save", "train", "run", bool, "Save checkpoints", visibility="form", views=("train", "infer")),
    _f("save_period", "train", "run", int, "Save an epoch checkpoint every N epochs; 0 = off", visibility="advanced", views=("train",)),
    _f("pretrained", "train", "run", bool, "Start from pretrained weights", visibility="form", views=("train",)),
    _f("pretrained_weights", "train", "run", str, "Explicit pretrained weights path", visibility="advanced"),
    _f("verbose", "train", "run", bool, "Verbose logging", visibility="advanced", views=("evaluate", "infer")),
    _f("resume", "train", "run", (bool, str), "Resume from the latest checkpoint", visibility="form", views=("train",)),
    _f("resume_from", "train", "run", str, "Resume from a specific full checkpoint", visibility="hidden"),
    _f("channels_last", "train", "run", bool, "Explicit channels_last switch; null = auto", visibility="advanced"),
    _f("gradient_accumulation_steps", "train", "training", int, "Gradient accumulation steps", visibility="advanced"),
    _f("gradient_clip_norm", "train", "training", float, "Gradient clipping norm; null = off", visibility="advanced"),
    _f("lr_milestones", "train", "training", list, "MultiStep learning-rate milestones", visibility="advanced"),
    _f("lr_gamma", "train", "schedule", float, "Learning-rate decay at milestones", visibility="advanced"),
    _f("validation_interval", "train", "training", int, "Run validation every N epochs", visibility="advanced"),
    _f("log_interval", "train", "training", int, "Log every N batches", visibility="advanced"),
    _f("best_metric", "train", "schedule", str, "Best-checkpoint metric (COCO/AP or YOLO/AP)", visibility="advanced"),
    _f("best_metric_mode", "train", "schedule", str, "Selection direction: max / min", visibility="advanced"),
    _f("early_stopping_patience", "train", "schedule", int, "Early-stopping patience in epochs", visibility="form", views=("train",)),

    # train -- schedule (stopping, saving, weight selection)
    _f("single_cls", "train", "schedule", bool, "Train multi-class data as a single class", visibility="advanced", views=("evaluate",)),
    _f("multi_scale", "train", "schedule", float, "Multi-scale jitter half-width (0 disables; 0.2 means image_size * (1 +/- 0.2))", visibility="advanced"),
    _f("freeze", "train", "schedule", (int, list), "Freeze the first n layers, or explicit layer indices", visibility="advanced"),

    # train -- models.training (the per-model recipe)
    _f("epochs", "train", "training", int, "Training epochs", visibility="form", views=("train",)),
    _f("batch_size", "train", "training", int, "Training batch size ('auto' on the training CLI probes powers of two from 512 down to 8, keeps the largest that fits 60% of the GPU memory, and never exceeds the training image count)", visibility="form", views=("train", "evaluate", "infer", "export")),
    _f("validation_batch_size", "train", "training", int, "Validation batch size", visibility="advanced"),
    _f("image_size", "train", "training", int, "Model input size (a model property; follows the model recipe)", visibility="form", views=("train", "evaluate", "infer", "export")),
    _f("optimizer", "train", "training", str, "Optimizer (auto, or a concrete name)", visibility="form", views=("train",)),
    _f("learning_rate", "train", "training", float, "Initial learning rate", visibility="form", views=("train",)),
    _f("final_lr_factor", "train", "training", float, "Final learning-rate factor", visibility="form", views=("train",)),
    _f("momentum", "train", "training", float, "SGD momentum / Adam beta1", visibility="form", views=("train",)),
    _f("weight_decay", "train", "training", float, "Weight decay", visibility="form", views=("train",)),
    _f("warmup_epochs", "train", "training", float, "Warmup epochs", visibility="form", views=("train",)),
    _f("warmup_iters", "train", "training", int, "Warmup iterations (alternative to warmup_epochs)", visibility="advanced"),
    _f("warmup_start_factor", "train", "training", float, "Warmup start learning-rate factor", visibility="advanced"),
    _f("warmup_momentum", "train", "training", float, "Warmup start momentum", visibility="advanced", views=("train",)),
    _f("warmup_bias_lr", "train", "training", float, "Warmup learning rate for the bias group", visibility="advanced", views=("train",)),
    _f("nominal_batch_size", "train", "training", int, "Nominal batch size; scales gradient accumulation and weight decay", visibility="advanced", views=("train",)),
    _f("cosine_schedule", "train", "training", bool, "Cosine learning-rate schedule", visibility="form", views=("train",)),
    _f("amp", "train", "training", (bool, str), "Mixed-precision training: false, true, or a precision name (fp16/bf16/fp32). 'true' probes fp16 -> bf16 -> fp32 with a synthetic forward at startup and takes the first that stays finite; falling back to fp32 halves the batch and doubles the gradient accumulation", visibility="form", views=("train",)),
    _f("ema", "train", "training", bool, "Exponential moving average", visibility="form"),
    _f("close_mosaic", "train", "training", int, "Disable mosaic for the last N epochs", visibility="form", views=("train",)),
    _f("layer_decay_rate", "train", "training", float, "ViT layer decay rate (ViTPose defaults by scale: small 0.8, base 0.75, large 0.8, huge 0.85 via layer_decay_rate_by_scale)", visibility="advanced"),

    # train -- models.loss
    _f("box_loss_weight", "train", "loss", float, "Box regression loss weight", visibility="form", views=("train",)),
    _f("class_loss_weight", "train", "loss", float, "Classification loss weight", visibility="form", views=("train",)),
    _f("distribution_loss_weight", "train", "loss", float, "DFL distribution loss weight", visibility="form", views=("train",)),
    _f("keypoint_loss_weight", "train", "loss", float, "Keypoint loss weight", visibility="form", views=("train",)),
    _f("visibility_loss_weight", "train", "loss", float, "Visibility loss weight", visibility="form", views=("train",)),
    _f("label_sigma", "train", "loss", float, "SimCC label Gaussian sigma", visibility="advanced"),
    _f("kl_beta", "train", "loss", float, "SimCC KL loss beta", visibility="advanced"),

    # train -- models.augmentation (the 13 AnimalRTPose entries)
    _f("hsv_h", "train", "augmentation", float, "Hue augmentation gain", visibility="advanced"),
    _f("hsv_s", "train", "augmentation", float, "Saturation augmentation gain", visibility="advanced"),
    _f("hsv_v", "train", "augmentation", float, "Value augmentation gain", visibility="advanced"),
    _f("degrees", "train", "augmentation", float, "Rotation augmentation (+/- degrees)", visibility="advanced"),
    _f("translate", "train", "augmentation", float, "Translation augmentation fraction", visibility="advanced"),
    _f("scale", "train", "augmentation", float, "Scale augmentation gain", visibility="advanced"),
    _f("shear", "train", "augmentation", float, "Shear augmentation (+/- degrees)", visibility="advanced"),
    _f("perspective", "train", "augmentation", float, "Perspective augmentation", visibility="advanced"),
    _f("flipud", "train", "augmentation", float, "Vertical flip probability", visibility="advanced"),
    _f("fliplr", "train", "augmentation", float, "Horizontal flip probability", visibility="advanced"),
    _f("bgr", "train", "augmentation", float, "BGR channel-swap probability", visibility="advanced"),
    _f("mosaic", "train", "augmentation", float, "Mosaic probability", visibility="advanced"),
    _f("mixup", "train", "augmentation", float, "MixUp probability", visibility="advanced"),
    # train -- models.augmentation (the 9 AnimalViTPose entries)
    _f("horizontal_flip_probability", "train", "augmentation", float, "Horizontal flip probability", visibility="advanced"),
    _f("half_body_probability", "train", "augmentation", float, "Half-body crop probability", visibility="advanced"),
    _f("half_body_upper_probability", "train", "augmentation", float, "Probability that a half-body crop keeps the upper body", visibility="advanced"),
    _f("half_body_scale_factor", "train", "augmentation", float, "Half-body crop scale factor", visibility="advanced"),
    _f("bbox_shift_probability", "train", "augmentation", float, "Box shift probability", visibility="advanced"),
    _f("bbox_shift_factor", "train", "augmentation", float, "Box shift factor", visibility="advanced"),
    _f("bbox_scale_factor", "train", "augmentation", float, "Box scale factor", visibility="advanced"),
    _f("bbox_rotation_probability", "train", "augmentation", float, "Box rotation probability", visibility="advanced"),
    _f("bbox_rotation_factor", "train", "augmentation", float, "Box rotation factor (degrees)", visibility="advanced"),


    # pipeline -- which optional stages `pipeline` runs
    _f("angles", "pipeline", "", bool,
       "Run angles after pose3d", visibility="advanced"),

    # metrics -- scoring conventions shared by evaluate and predict
    _f("oks_area_mode", "metrics", "", str, "OKS area basis: annotation / bbox", visibility="advanced"),
    _f("pck_threshold", "metrics", "", float, "PCK threshold (as a fraction of the normalized distance)", visibility="advanced"),
    _f("auc_norm_factor", "metrics", "", float, "AUC normalization factor", visibility="advanced"),
    _f("auc_thresholds", "metrics", "", int, "AUC threshold sample count", visibility="advanced"),
    _f("coco_max_detections", "metrics", "", int, "COCO evaluation max detections per image", visibility="advanced"),
    _f("oks_nms_threshold", "metrics", "", float, "OKS-NMS threshold for pose NMS", visibility="advanced"),
    _f("keypoint_score_threshold", "metrics", "", float, "AnimalViTPose validation keypoint filter threshold", visibility="advanced"),
    _f("flip_tta", "metrics", "", bool, "AnimalViTPose validation flip TTA", visibility="advanced"),

    # ------------------------------------------------------------------
    # common
    # ------------------------------------------------------------------
    _f("device", "common", "", str, "Device (auto, or a concrete device name)", visibility="form", views=("train", "evaluate", "infer", "export")),
    # common -- the analysis state every later stage reads to pick its one table
    _f("filtered_2d", "common", "", bool,
       "Analysis reads the smoothed 2D tables", visibility="advanced"),
    _f("filtered_3d", "common", "", bool,
       "Analysis reads the smoothed 3D tables", visibility="advanced"),

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------
    _f("source", "pose2d", "", str, "Default input source (image / video / directory / glob)", visibility="form", views=("infer",)),
    _f("split", "pose2d", "", str, "Dataset split used when no source is given: auto / train / val / test", visibility="advanced"),
    _f("confidence", "pose2d", "", float, "Prediction confidence threshold", apply="live", visibility="form", views=("infer", "evaluate")),
    _f("iou", "pose2d", "", float, "Prediction NMS IoU", apply="live", visibility="form", views=("infer", "evaluate")),
    _f("max_det", "pose2d", "", int, "Max detections per image", apply="live", visibility="form", views=("infer", "evaluate")),
    _f("agnostic_nms", "pose2d", "", bool, "Class-agnostic NMS", apply="live", visibility="form", views=("infer", "evaluate")),
    _f("keypoint_confidence", "pose2d", "", float, "Keypoint draw/filter threshold", apply="live", visibility="form"),
    _f("show_labels", "pose2d", "", bool, "Draw class labels", apply="live", visibility="form"),
    _f("show_conf", "pose2d", "", bool, "Draw confidence", apply="live", visibility="form", views=("infer",)),
    _f("show_boxes", "pose2d", "", bool, "Draw detection boxes", apply="live", visibility="form", views=("infer",)),
    _f("show_keypoints", "pose2d", "", bool, "Draw keypoints", apply="live", visibility="form"),
    _f("show_skeletons", "pose2d", "", bool, "Draw skeleton lines", apply="live", visibility="form", views=("infer",)),
    _f("line_width", "pose2d", "", int, "Box/skeleton line width", apply="live", visibility="form", views=("infer",)),
    _f("point_radius", "pose2d", "", int, "Keypoint radius", apply="live", visibility="form", views=("infer",)),
    _f("video_batch", "pose2d", "", int, "Frames per forward pass when predicting project videos; 1 disables batching", visibility="advanced"),

    # ------------------------------------------------------------------
    # export
    # ------------------------------------------------------------------
    _f("format", "export", "", str, "Export format (onnx / engine / rknn / ...)", visibility="form", views=("export",)),    _f("bits", "export", "", str, "Export precision: fp32 / fp16 / int8", visibility="form", views=("export",)),
    _f("dynamic", "export", "", bool, "Dynamic axes / dynamic batch", visibility="advanced", views=("export",)),
    _f("simplify", "export", "", bool, "ONNX graph simplification (onnxsim)", visibility="advanced", views=("export",)),
    _f("opset", "export", "", int, "ONNX opset version", visibility="advanced", views=("export",)),
    _f("workspace", "export", "", float, "TensorRT workspace (GiB)", visibility="advanced", views=("export",)),
    _f("rknn_target", "export", "", str, "Rockchip NPU target (e.g. rk3588)", visibility="advanced"),
    _f("optimize", "export", "", bool, "TorchScript mobile optimization", visibility="advanced", views=("export",)),    _f("keras", "export", "", bool, "Keras export (errors when unsupported)", visibility="hidden", views=("export",)),
    _f("nms", "export", "", bool, "Embed NMS into the graph (errors when unsupported)", visibility="hidden", views=("export",)),
)
# ---------------------------------------------------------------------------
# pose3d / calibrate / render / filter -- the analysis stages
# ---------------------------------------------------------------------------

ANALYSIS_STAGE_FIELDS: Tuple[Field, ...] = (
    _f("association", "pose3d", "", str, "Cross-camera association: index or epipolar"),
    _f("max_sampson", "pose3d", "", float, "Epipolar association: reject pairings beyond this median Sampson distance"),
    _f("backend", "pose3d", "", str, "Batched solver backend: auto / numpy / numba / jax-gpu"),
    _f("refine", "pose3d", "", bool, "Per-joint least-squares polish after the batched solve"),
    _f("confidence_threshold", "pose3d", "", float, "Drop 2D points below this confidence before triangulation"),
    _f("reprojection_threshold", "pose3d", "", float, "Drop triangulated points above this reprojection error"),
    _f("min_views", "pose3d", "", int, "Minimum camera views for a 3D point"),
    _f("board_squares", "calibrate", "", str, "ChArUco board squares, e.g. 10x7"),
    _f("square_size", "calibrate", "", float, "Square side in millimetres"),
    _f("marker_size", "calibrate", "", float, "ArUco marker side in millimetres"),
    _f("dictionary", "calibrate", "", str, "ArUco dictionary name"),
    _f("frame_step", "calibrate", "", int, "Sample every n-th frame; 0 = auto"),
    _f("max_frames", "calibrate", "", int, "Maximum sampled frames per view"),
    _f("min_corners", "calibrate", "", int, "Minimum corners per usable frame"),
    _f("intrinsic_frames", "calibrate", "", int, "Frames used for the intrinsic solve"),
    _f("holdout", "calibrate", "", float, "Fraction of frames held out for validation"),
    _f("skip_joint", "calibrate", "", bool, "Use the PnP median without bundle adjustment"),
    _f("world_unit", "calibrate", "", str, "World unit: mm / cm / m"),
    _f("sync", "calibrate", "", str, "Capture sync: hardware / software / unknown"),
    _f("fps", "render", "", float, "Output frame rate"),
    _f("stride", "render", "", int, "Keep every n-th frame"),
    _f("width", "render", "", int, "3D view width"),
    _f("height", "render", "", int, "3D view height"),
    _f("max_width", "render", "", int, "2D source panel width"),
    _f("zoom", "render", "", float, "3D camera zoom"),
    _f("revolve", "render", "", bool, "Revolve the 3D view once over the clip"),
    _f("azimuth", "render", "", float, "Fixed azimuth when not revolving"),
    _f("elevation", "render", "", float, "Fixed elevation when not revolving"),

    # filter_2d / filter_3d -- one smoothing recipe per stage; the two never share numbers
    _f("method", "filter_2d", "", str, "Smoothing method: median or savgol"),
    _f("window", "filter_2d", "", int, "Smoothing window length"),
    _f("polyorder", "filter_2d", "", int, "Savitzky-Golay polynomial order"),
    _f("workers", "filter_2d", "", int, "Worker processes; 0 = one per table up to the CPU count, 1 = single process"),
    _f("method", "filter_3d", "", str, "Smoothing method: median or savgol"),
    _f("window", "filter_3d", "", int, "Smoothing window length"),
    _f("polyorder", "filter_3d", "", int, "Savitzky-Golay polynomial order"),
    _f("workers", "filter_3d", "", int, "Worker processes; 0 = one per table up to the CPU count, 1 = single process"),

    # angles -- which triples to measure; an empty list means the stage has nothing to do
    _f("joints", "angles", "", list, "Angle triples: [[a, b, c], ...], names or indices"),
)

FIELDS = FIELDS + ANALYSIS_STAGE_FIELDS




# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def fields(scope: Optional[str] = None, group: Optional[str] = None) -> Tuple[Field, ...]:
    """All fields, optionally filtered by scope and/or group."""
    return tuple(
        field
        for field in FIELDS
        if (scope is None or field.scope == scope)
        and (group is None or field.group == group)
    )


def field_for(key: str, scope: str, group: str = "") -> Optional[Field]:
    """The field registered under ``(key, scope, group)``, or None."""
    for field in FIELDS:
        if field.key == key and field.scope == scope and field.group == group:
            return field
    return None


def to_cli_name(key: str) -> str:
    """The canonical CLI flag for a key: ``batch_size`` -> ``--batch-size``."""
    return "--" + key.replace("_", "-")


def display_path(field: Field) -> str:
    """Human-readable location used in docs, errors and the GUI."""
    if field.group:
        return f"{field.scope}.{field.group}.{field.key}"
    return f"{field.scope}.{field.key}"

