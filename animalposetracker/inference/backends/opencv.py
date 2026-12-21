"""The OpenCV DNN runtime: one graph, one forward pass, output names by layer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from animalposetracker.inference.constant import ENGINEtoBackend, OpenCV_TARGETS

from animalposetracker.inference.backends.base import static_shape


def load(engine) -> None:
    backend, target = _backend_and_target(engine)
    engine.model = _read_model(engine)
    _apply_input_size(engine)
    engine._runtime_output_names = tuple(
        str(name) for name in engine.model.getUnconnectedOutLayersNames()
    )
    engine._runtime_output_shapes = probe_output_shapes(engine)
    engine.model.setPreferableBackend(backend)
    engine.model.setPreferableTarget(target)


def infer(engine, inputs, names) -> Tuple[Any, Dict[str, Tuple[int, ...]]]:
    engine.model.setInput(inputs)
    layer_names = list(names or engine._runtime_output_names)
    if len(layer_names) > 1:
        raw_outputs = engine.model.forward(layer_names)
    elif layer_names:
        raw_outputs = engine.model.forward(layer_names[0])
    else:
        raw_outputs = engine.model.forward()
    # The probe is best-effort, so a graph that refused it has no shapes yet. The forward
    # pass just produced them; hand them back (keyed the way the decoder will see them) so
    # the resolver has a mapping from the second frame on instead of never.
    if engine._runtime_output_shapes:
        shapes = {}
    else:
        from animalposetracker.postprocessing.output_decoders import normalize_output_tensors

        shapes = {
            str(name): tuple(int(dimension) for dimension in np.asarray(array).shape)
            for name, array in normalize_output_tensors(raw_outputs, layer_names).items()
        }
    return raw_outputs, shapes


def probe_output_shapes(engine) -> Dict[str, Tuple[int, ...]]:
    """Ask the OpenCV DNN graph for its output shapes before any inference.

    ``getLayersShapes`` runs a full shape-inference pass over the network,
    which is not free, and it is not available on every build/target. It is
    therefore best-effort: on any failure the mapping stays empty and the
    shapes are backfilled from the first real forward pass instead.
    An empty mapping is a normal outcome, not an error -- callers that need
    shapes before the first frame must supply the schema through configuration.
    """
    try:
        input_shape = (1, 3, int(engine._input_height), int(engine._input_width))
        _, _, layer_shapes = engine.model.getLayersShapes(input_shape)
        probed: Dict[str, Tuple[int, ...]] = {}
        for name in engine._runtime_output_names:
            layer_id = int(engine.model.getLayerId(name))
            if layer_id < 0:
                continue
            outputs = layer_shapes[layer_id]
            if not outputs:
                continue
            probed[name] = static_shape(outputs[0])
        return probed
    except Exception:
        # Shape probing is optional; the decoder validates shapes itself, so a missing
        # probe only costs the automatic schema detection path.
        return {}


def _apply_input_size(engine) -> None:
    """Resolve the graph's input size.

    A size chosen by the caller (``--imgsz`` or the sidecar metadata) wins and needs no
    extra package; only an unknown ONNX input size falls back to probing the file with
    onnxruntime, because OpenCV's own ONNX reader cannot report it.
    """
    weights_path = Path(engine._weights_path)
    explicit = bool(getattr(engine, "_input_size_explicit", False))
    has_size = bool(engine._input_width) and bool(engine._input_height)
    if weights_path.suffix == ".onnx":
        if explicit and has_size:
            return
        try:
            import onnxruntime as ort

            model = ort.InferenceSession(str(engine._weights_path))
            input_shape = model.get_inputs()[0].shape
        except ImportError as exc:
            if has_size:
                return
            raise ImportError(
                "Cannot read the input size of this ONNX model without onnxruntime; "
                "install onnxruntime or pass the input size with --imgsz."
            ) from exc
        if isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
            engine._input_width = input_shape[2]
            engine._input_height = input_shape[3]
    elif (
        weights_path.suffix == ".xml"
        and weights_path.with_suffix(".bin").exists()
        and engine._device in ["Intel GPU", "Intel NPU"]
    ):
        if not has_size:
            raise ValueError(
                "OpenCV XML+BIN models need an explicit input size; pass --imgsz or "
                "set input_width / input_height in the inference config."
            )
    elif weights_path.suffix == ".om":
        pass
    else:
        raise ValueError(
            "Invalid weights file format. Please provide either an ONNX or an XML+BIN file."
        )


def _backend_and_target(engine):
    """Pick the OpenCV backend/target pair for the configured device."""
    cv2_backends = ENGINEtoBackend["OpenCV"]
    try:
        if "CPU" in engine._device:
            backend = cv2_backends.get("CPU")
        else:
            backend = cv2_backends.get(engine._device)
    except KeyError:
        raise ValueError(
            f"Invalid device {engine._device}. Please choose from {cv2_backends.keys()}"
        )

    if len(cv2.dnn.getAvailableTargets(backend)) == 0:
        if "Intel GPU" in engine._device:
            print("You could build opencv from source with OpenVINO support to "
                  "use Intel GPU as device. We will use default OpenCV backend instead.")
            backend = cv2.dnn.DNN_BACKEND_OPENCV
            config_path = Path.cwd() / "OCL4DNN_CONFIG_CACHE"
            config_path.mkdir(exist_ok=True)
            os.environ["OPENCV_OCL4DNN_CONFIG_PATH"] = str(config_path)
            if engine._model_bits == "FP16":
                target = cv2.dnn.DNN_TARGET_OPENCL_FP16
            else:
                target = cv2.dnn.DNN_TARGET_OPENCL
            return backend, target
        for device, requirement in (
            ("NVIDIA GPU", "CUDA"),
            ("Intel NPU", "OpenVINO"),
            ("Ascend NPU", "CANN"),
            ("Metal", "Metal"),
        ):
            if device in engine._device:
                raise ValueError(
                    f"You could build opencv from source with {requirement} support to "
                    f"use {device} as device."
                )
        target_key = f"{engine._device} FP16"
    else:
        target_key = engine._device
    return backend, OpenCV_TARGETS.get(target_key)


def _read_model(engine):
    """Load the graph from whichever container the file is."""
    path = Path(engine._weights_path)
    if path.suffix == ".onnx":
        return cv2.dnn.readNetFromONNX(str(engine._weights_path))
    if (
        path.suffix == ".xml"
        and path.with_suffix(".bin").exists()
        and engine._device in ["Intel GPU", "Intel NPU"]
    ):
        return cv2.dnn.readNetFromModelOptimizer(
            str(path), str(path.with_suffix(".bin"))
        )
    if path.suffix == ".om":
        return cv2.dnn.readNet(str(engine._weights_path))
    raise ValueError(
        "Invalid weights file format. Please provide either an ONNX or an XML+BIN file."
    )


__all__ = ["load", "infer", "probe_output_shapes"]
