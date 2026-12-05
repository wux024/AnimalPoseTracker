"""The OpenVINO backend: read an IR or an ONNX graph, compile it for the device."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from animalposetracker.inference.constant import ENGINEtoBackend

from animalposetracker.inference.backends.base import partial_shape_to_static


def load(engine) -> None:
    try:
        from openvino import Core

        core = Core()
        path = Path(engine._weights_path)
        if path.suffix == ".onnx":
            model = core.read_model(str(engine._weights_path))
        elif path.suffix == ".xml" and path.with_suffix(".bin").exists():
            model = core.read_model(
                model=str(path), weights=str(path.with_suffix(".bin"))
            )
        else:
            raise ValueError(
                "Invalid weights file format. Please provide either an ONNX or an XML+BIN file."
            )
        engine.model = core.compile_model(
            model=model, device_name=ENGINEtoBackend["OpenVINO"].get(engine._device)
        )

        for input_layer in engine.model.inputs:
            input_shape = input_layer.shape
            if len(input_shape) >= 4 and isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
                engine._input_width = input_shape[2]
                engine._input_height = input_shape[3]

        engine._runtime_output_names = tuple(
            output.get_any_name() for output in engine.model.outputs
        )
        # Compiled-model outputs always expose a partial shape, so unlike OpenCV this
        # probe cannot fail; dynamic dims become -1.
        engine._runtime_output_shapes = {
            output.get_any_name(): partial_shape_to_static(output.get_partial_shape())
            for output in engine.model.outputs
        }
    except ImportError:
        raise ImportError("Please install openvino to use OpenVINO engine.")


def infer(engine, inputs, names) -> Tuple[Any, Dict[str, Tuple[int, ...]]]:
    return engine.model([inputs]), {}


__all__ = ["load", "infer"]
