"""Native PyTorch export worker for project pose models."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from tqdm import tqdm

from animalposetracker.engine.nn.head import SimCCHead, YOLOPoseHead
from animalposetracker.artifacts import EXPORT_FORMATS
from animalposetracker.config import default_subtree, persist_overrides, resolve_scopes
from animalposetracker.config.resolver import project_dir_from
from animalposetracker.engine.export.backends import export_with_backend
from animalposetracker.project.model_context import (
    load_project_runtime_model,
    unique_output_directory,
)


class _ExportAdapter(torch.nn.Module):
    """Expose only decoded pose outputs, excluding training-only auxiliary tensors."""

    def __init__(self, model, head_name: str):
        super().__init__()
        self.model = model
        self.head_name = head_name

    def forward(self, images):
        outputs = self.model(images)
        if self.head_name == "YOLOPoseHead":
            return outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        if self.head_name == "SimCCHead":
            if not isinstance(outputs, (tuple, list)) or len(outputs) != 2:
                raise TypeError("SimCC export expects two outputs: x and y distributions")
            return outputs[0], outputs[1]
        raise NotImplementedError(f"No export adapter exists for {self.head_name}")


def _make_argument_parser():
    parser = argparse.ArgumentParser(
        prog="animalpose-cli export",
        description="Export AnimalPoseTracker checkpoints without the YOLO CLI.",
    )
    parser.add_argument(
        "--config",
        default="project.yaml",
        help="Project directory or its project.yaml",
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output-dir", help="Override the export directory")
    parser.add_argument("--project", help="Run output root, relative to the project directory")
    parser.add_argument("--name", help="Export run name inside the output root")
    parser.add_argument(
        "--format",
        help="Explicit deployment format; may also be set as export.format in configs/engine.yaml",
    )
    parser.add_argument("--device", help="Export device; defaults to the project setting")
    parser.add_argument("--imgsz", "--image-size", dest="image_size", type=int,
                        help="YOLO pose export input size; defaults to the project setting")
    parser.add_argument("--opset", type=int, help="ONNX opset version")
    parser.add_argument("--workspace", type=float, help="TensorRT workspace size in GiB")
    parser.add_argument("--rknn-target", dest="rknn_target", help="Rockchip NPU target (for example rk3588)")
    # Precision is one choice: fp32, fp16 or int8. Every target declares the precisions
    # it can actually produce; an unsupported choice is rejected instead of silently
    # falling back to fp32.
    parser.add_argument(
        "--bits",
        choices=["FP32", "FP16", "INT8"],
        default=None,
        help="Export precision: fp32, fp16 or int8 (default: the project's export.bits)",
    )
    for option in ("dynamic", "simplify", "optimize", "nms", "keras"):
        dest = option.replace("-", "_")
        # Bare switch: present turns it on, absent leaves the project setting in charge.
        # `simplify` is the only one whose project default is on, so it is also the only one
        # that needs a way to turn it off for a single run.
        parser.add_argument(f"--{option}", dest=dest, action="store_true", default=None)
        if option == "simplify":
            parser.add_argument(f"--no-{option}", dest=dest, action="store_false", default=None)
    parser.add_argument("--no-overwrite", dest="exist_ok", action="store_false", default=argparse.SUPPRESS,
                        help="Keep an existing export directory and write this run beside it (default: overwrite).")
    return parser


def _export_onnx(adapter, dummy, path, context, values):
    try:
        import onnx
    except ImportError as exc:
        raise ImportError("ONNX export requires the optional `animalposetracker[export]` dependencies") from exc

    head_name = context["head_name"]
    dynamic = bool(values.get("dynamic", False))
    batch_axis = {0: "batch"}
    dynamic_axes = {"images": dict(batch_axis)}
    if head_name == "YOLOPoseHead" and dynamic:
        dynamic_axes["images"].update({2: "height", 3: "width"})
        dynamic_axes["predictions"] = {0: "batch", 2: "anchors"}
    elif head_name == "SimCCHead" and dynamic:
        dynamic_axes["simcc_x"] = dict(batch_axis)
        dynamic_axes["simcc_y"] = dict(batch_axis)

    output_names = ["predictions"] if head_name == "YOLOPoseHead" else ["simcc_x", "simcc_y"]
    torch.onnx.export(
        adapter,
        dummy,
        str(path),
        input_names=["images"],
        output_names=output_names,
        dynamic_axes=dynamic_axes if dynamic else None,
        opset_version=int(values.get("opset") or default_subtree("export").get("opset", 17)),
        do_constant_folding=True,
    )

    onnx_model = onnx.load(str(path))
    onnx.checker.check_model(onnx_model)
    if bool(values.get("simplify", False)):
        try:
            from onnxsim import simplify
        except ImportError as exc:
            raise ImportError(
                "ONNX simplification requires the optional `animalposetracker[export]` dependencies"
            ) from exc
        simplified, valid = simplify(onnx_model)
        if not valid:
            raise RuntimeError("onnxsim reported that the simplified model is invalid")
        onnx.save(simplified, str(path))


def _quantize_onnx(source: Path, calibration_images, image_size: int) -> Path:
    """Static INT8 quantization (QDQ): weights and activations both become int8.

    Calibration tensors come from ``preprocess_live_frame``, the same function the
    inference path uses. Re-implementing the resize here would shift the measured
    activation ranges and the quantized accuracy would drop for a reason that is very
    hard to spot later.
    """
    try:
        from onnxruntime.quantization import (
            CalibrationDataReader,
            QuantFormat,
            QuantType,
            quantize_static,
        )
    except ImportError as exc:
        raise ImportError(
            "ONNX INT8 calibration requires onnxruntime; install the `export` extra"
        ) from exc

    from animalposetracker.engine.export.calibration import calibrated_tensor

    class _FrameReader(CalibrationDataReader):
        def __init__(self, paths, width, height):
            self._paths = list(paths)
            self._index = 0
            self._width = width
            self._height = height
            # onnxruntime drives this reader itself, so the bar lives in here: it is the
            # only place that sees one image at a time.
            self._bar = tqdm(total=len(self._paths), desc="calibrate int8",
                             unit="image", dynamic_ncols=True)

        def get_next(self):
            if self._index >= len(self._paths):
                self._bar.close()
                return None
            path = self._paths[self._index]
            self._index += 1
            self._bar.update(1)
            return {"images": calibrated_tensor(path, self._width, self._height)}

    target = source.with_name(f"{source.stem}_int8{source.suffix}")
    quantize_static(
        str(source),
        str(target),
        _FrameReader(calibration_images, image_size, image_size),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )
    if not target.is_file():
        raise RuntimeError(f"quantize_static produced no file at {target}")
    return target


def _resolve_export_format(requested, configured):
    """Resolve an explicitly selected export format without an implicit default."""
    value = requested if requested is not None else configured
    if value is None or not str(value).strip():
        raise ValueError(
            "No export format selected. Pass --format <format> or set export.format "
            "in configs/engine.yaml. Training checkpoints are already saved as .pt."
        )
    return str(value).strip().lower()


def run(argv=None) -> int:
    args = _make_argument_parser().parse_args(argv)
    project_dir = project_dir_from(args.config)
    # Explicit command-line values become the resolver's top layer, so every
    # final value can say whether it came from the defaults, the project file
    # or this command.
    overrides = {}
    if args.format is not None:
        overrides["export.format"] = args.format
    if args.device is not None:
        overrides["common.device"] = args.device
    for name in (
        "opset", "workspace", "rknn_target", "dynamic", "simplify",
        "optimize", "nms", "keras",
    ):
        value = getattr(args, name)
        if value is not None:
            overrides[f"export.{name}"] = value
    # --bits is the config key itself; no translation needed any more.
    bits = str(getattr(args, "bits", "") or "").upper()
    if bits:
        overrides["export.bits"] = bits.lower()
    # ``exist_ok`` only decides whether an existing output directory may be reused.
    # It is not part of the resolved configuration, so it must not go through the
    # override table -- doing that raised "export.exist_ok is not a registered key".
    resolved = resolve_scopes(project_dir, ("common", "train", "export"), overrides=overrides)
    # This project treats its configuration as an argument record: what the command line
    # spelled out last time is what the next run starts from. Device stays out of it --
    # it describes the machine, not the project.
    persist_overrides(project_dir, overrides, skip=("common.device",))
    model, config, context = load_project_runtime_model(project_dir, args.weights, resolved)
    context["dataset_config_path"] = config.data
    values = dict(context["runtime"])
    if args.image_size is not None:
        requested_size = int(args.image_size)
        head_name = context["head_name"]
        if head_name == "SimCCHead" and tuple(map(int, model.model[-1].input_size)) != (
            requested_size, requested_size
        ):
            raise ValueError(
                "--imgsz cannot change the fixed AnimalViTPose SimCC input size; "
                "change the model configuration instead"
            )
        config.image_size = requested_size
    export_format = _resolve_export_format(args.format, values.get("format"))
    if export_format in {"tensorrt", "trt"}:
        export_format = "engine"
    if export_format not in EXPORT_FORMATS:
        raise NotImplementedError(
            f"Native export does not recognize {export_format!r}; supported targets: "
            f"{', '.join(EXPORT_FORMATS)}"
        )
    if bool(values.get("nms", False)):
        raise NotImplementedError("Embedding NMS in the exported graph is not implemented")
    format_options = {
        "torchscript": {"bits", "optimize"},
        "onnx": {"dynamic", "bits", "opset", "simplify"},
        "openvino": {"dynamic", "bits", "opset", "simplify"},
        "engine": {"dynamic", "bits", "opset", "simplify", "workspace"},
        "coreml": {"bits"},
        "saved_model": {"opset", "simplify"},
        "pb": {"opset", "simplify"},
        "tflite": {"bits", "opset", "simplify"},
        "edgetpu": {"opset", "simplify", "bits"},
        "tfjs": {"bits", "opset", "simplify"},
        "paddle": set(),
        "mnn": {"bits", "opset", "simplify"},
        "ncnn": {"bits"},
        "imx": {"bits", "opset", "simplify"},
        "rknn": {"opset", "simplify"},
    }
    # The precisions each target can really produce. fp32 is always accepted; anything
    # else outside the set would be a silent no-op downstream, so it is refused here.
    format_precisions = {
        "torchscript": {"fp32"},
        "onnx": {"fp32", "fp16", "int8"},
        "openvino": {"fp32", "fp16", "int8"},
        "engine": {"fp32", "fp16", "int8"},
        "coreml": {"fp32", "fp16"},
        "saved_model": {"fp32"},
        "pb": {"fp32"},
        "tflite": {"fp32", "fp16", "int8"},
        "edgetpu": {"fp32", "int8"},
        "tfjs": {"fp32", "fp16"},
        "paddle": {"fp32"},
        "mnn": {"fp32", "fp16", "int8"},
        "ncnn": {"fp32", "fp16"},
        "imx": {"fp32", "int8"},
        "rknn": {"fp32"},
    }
    for option in ("dynamic", "optimize"):
        if bool(values.get(option, False)) and option not in format_options[export_format]:
            raise ValueError(f"{option} is not supported for {export_format} export")
    if bool(values.get("keras", False)):
        raise NotImplementedError("Keras SavedModel export is not implemented; use format=saved_model")
    # An option whose value equals the package default was never chosen by
    # anyone -- the defaults must not trip the "this option does not apply"
    # guards (opset/workspace now carry real defaults; the old file spelled
    # them as null/0, which the guards read as "unset" by accident).
    export_defaults = default_subtree("export")
    opset_value = values.get("opset")
    if (
        opset_value is not None
        and opset_value != export_defaults.get("opset")
        and "opset" not in format_options[export_format]
    ):
        raise ValueError(f"opset does not apply to {export_format} export")
    workspace_value = values.get("workspace")
    if (
        bool(workspace_value)
        and workspace_value != export_defaults.get("workspace")
        and "workspace" not in format_options[export_format]
    ):
        raise ValueError("workspace is only meaningful for TensorRT export")
    if export_format in {"torchscript", "coreml", "paddle", "ncnn"} and bool(values.get("simplify", False)):
        print(f"Note: simplify applies to ONNX graph conversion; {export_format} exports directly from PyTorch/TorchScript.")

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser()
        config.output_dir = (
            output_dir if output_dir.is_absolute()
            else context["project_dir"] / output_dir
        ).resolve()
    elif args.project or args.name:
        output_root = Path(args.project or "engine").expanduser()
        if not output_root.is_absolute():
            output_root = context["project_dir"] / output_root
        config.output_dir = output_root / (args.name or "export")
    else:
        # Export runs get their own namespace instead of inheriting the
        # stage directory (engine/train) from the project layout.
        config.output_dir = context["project_dir"] / "engine" / "export"
    config.output_dir = unique_output_directory(
        config.output_dir,
        exist_ok=bool(getattr(args, "exist_ok", True)),
    )
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = context["weights"].stem
    path_suffixes = {
        "torchscript": f"{stem}.torchscript",
        "onnx": f"{stem}.onnx",
        "openvino": f"{stem}_openvino_model",
        "engine": f"{stem}.engine",
        "coreml": f"{stem}.mlpackage",
        "saved_model": f"{stem}_saved_model",
        "pb": f"{stem}.pb",
        "tflite": f"{stem}.tflite",
        "edgetpu": f"{stem}_edgetpu.tflite",
        "tfjs": f"{stem}_web_model",
        "paddle": f"{stem}_paddle_model",
        "mnn": f"{stem}.mnn",
        "ncnn": f"{stem}_ncnn_model",
        "imx": f"{stem}_imx_model",
        "rknn": f"{stem}_rknn_model",
    }
    output_path = output_dir / path_suffixes[export_format]

    if sys.stdout.isatty():
        from animalposetracker.console import environment_line, format_summary_block

        project = context.get("project") or {}
        model_type = str(project.get("model_type") or "model")
        model_scale = str(project.get("model_scale") or "")
        rows = [
            ("Model", f"{model_type}-{model_scale}".rstrip("-")),
            ("Weights", str(context["weights"])),
            ("Format", export_format),
            ("Device", str(context["device"])),
            ("Output", str(output_path)),
        ]
        cli_values = resolved.cli_overrides()
        if cli_values:
            rows.append((
                "Overrides",
                ", ".join(
                    f"{path.split('.', 1)[-1]}={value}"
                    for path, value in sorted(cli_values.items())
                ),
            ))
        print()
        print(environment_line())
        print()
        print(format_summary_block(rows))
        print()

    bits_value = str(values.get("bits") or "fp32").lower()
    if bits_value not in {"fp32", "fp16", "int8"}:
        raise ValueError(f"unknown export precision {bits_value!r}; expected fp32, fp16 or int8")
    if bits_value not in format_precisions[export_format]:
        supported = ", ".join(sorted(format_precisions[export_format]))
        raise ValueError(
            f"{export_format} export does not support precision {bits_value!r}; "
            f"supported: {supported}"
        )
    half = bits_value == "fp16"
    int8 = bits_value == "int8"
    if export_format == "imx" and half:
        raise ValueError("Sony IMX500 export uses an INT8 quantized graph; half=true does not apply")
    if half and context["device"].type != "cuda" and export_format in {"torchscript", "onnx"}:
        raise ValueError(f"half=true requires a CUDA export device for {export_format}")
    # Only the ONNX artifact itself can carry a half-precision graph. Engine formats get
    # their FP16 from TensorRT's build flags, so their intermediate ONNX stays float32 --
    # tracing a half-precision graph trips over tensors that have no half-precision CPU
    # kernel ("tensor does not have a device") for no benefit.
    dtype = (
        torch.float16
        if half and export_format == "onnx" and context["device"].type == "cuda"
        else torch.float32
    )
    model = model.to(device=context["device"], dtype=dtype).eval()
    # Fold Conv + BatchNorm before tracing, exactly as ultralytics' Exporter does, so the
    # exported graph carries no BN nodes. Numerically identical (BN folding is exact up to
    # float rounding) but fewer nodes, and backends that do not fold BN themselves --
    # ncnn / rknn / tflite -- see the improvement directly.
    model.fuse()
    head = model.model[-1]
    if isinstance(head, YOLOPoseHead):
        head.export = True
        head.format = export_format
        head.dynamic = bool(values.get("dynamic", False))
    elif not isinstance(head, SimCCHead):
        raise NotImplementedError(f"Native export does not support head {type(head).__name__}")

    adapter = _ExportAdapter(model, context["head_name"]).eval()
    size = int(config.image_size)
    dummy = torch.zeros(
        1,
        3,
        size,
        size,
        device=context["device"],
        dtype=dtype,
    )

    metadata = {
        "format": export_format,
        "model_type": context["project"].get("model_type"),
        "model_scale": context["scale"],
        "head": context["head_name"],
        "input_size": [size, size],
        "dynamic": bool(values.get("dynamic", False)),
        "input_name": "images",
        "input_tensor": "images:0",
        "input_layout": "NCHW",
        "input_dtype": "float32" if dtype == torch.float32 else "float16",
        "color_order": "RGB",
        "kpt_shape": list(model.kpt_shape),
        "weights": str(context["weights"]),
        "outputs": ["predictions"] if context["head_name"] == "YOLOPoseHead" else ["simcc_x", "simcc_y"],
    }
    if context["head_name"] == "SimCCHead":
        model_preprocessing = context["model_spec"].get("preprocessing") or {}
        metadata.update({
            "simcc_split_ratio": float(model.model[-1].simcc_split_ratio),
            "bbox_padding": float(model_preprocessing.get("bbox_padding", 1.25)),
            "pixel_mean": model_preprocessing.get("pixel_mean", [123.675, 116.28, 103.53]),
            "pixel_std": model_preprocessing.get("pixel_std", [58.395, 57.12, 57.375]),
        })

    if export_format == "torchscript":
        with torch.inference_mode():
            exported = torch.jit.trace(adapter, dummy, strict=False, check_trace=False)
            if bool(values.get("optimize", False)):
                exported = torch.jit.optimize_for_inference(exported)
            exported.save(str(output_path))
        output_path.with_suffix(output_path.suffix + ".json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    elif export_format == "onnx":
        _export_onnx(adapter, dummy, output_path, context, values)
        if int8:
            from animalposetracker.engine.export.calibration import calibration_images

            calibration = calibration_images(config.data, limit=200)
            quantized = _quantize_onnx(output_path, calibration, size)
            # The FP32 graph is an intermediate, not a deliverable.
            output_path.unlink()
            output_path = quantized
            metadata["quantization"] = "int8_static_qdq"
            metadata["calibration_images"] = len(calibration)
        output_path.with_suffix(output_path.suffix + ".json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        if export_format == "engine" and context["device"].type != "cuda":
            raise ValueError("TensorRT export requires device=cuda")
        if export_format == "ncnn":
            with torch.inference_mode():
                torch.jit.trace(adapter, dummy, strict=False, check_trace=False).save(
                    str(output_dir / f"{stem}.torchscript")
                )
            torchscript_path = output_dir / f"{stem}.torchscript"
        else:
            torchscript_path = output_dir / f"{stem}.torchscript"
        with tempfile.TemporaryDirectory(prefix="animalpose-export-") as temporary:
            if export_format == "ncnn":
                torchscript_path = Path(temporary) / f"{stem}.torchscript"
                with torch.inference_mode():
                    torch.jit.trace(adapter, dummy, strict=False, check_trace=False).save(
                        str(torchscript_path)
                    )
            onnx_path = Path(temporary) / f"{stem}.onnx"
            if export_format not in {"coreml", "paddle", "ncnn"}:
                _export_onnx(adapter, dummy, onnx_path, context, values)
            result_path = export_with_backend(
                export_format,
                onnx_path=onnx_path,
                torchscript_path=torchscript_path,
                adapter=adapter,
                dummy=dummy,
                output_path=output_path,
                metadata=metadata,
                values=values,
                context=context,
            )
        output_path = Path(result_path)

    print(f"Export complete: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
