"""Format → backend module, so adding a runtime is one file and one line here.

The map is the only place that names a runtime. ``InferenceEngine`` asks it for a module
and calls the same two functions every module provides (see ``base``), which is why the
six ``if engine == ...`` chains that used to live in the engine are gone.
"""

from __future__ import annotations

from animalposetracker.inference.backends import cann, coreml, onnx, opencv, openvino, tensorrt

BACKENDS = {
    "OpenCV": opencv,
    "ONNX": onnx,
    "OpenVINO": openvino,
    "TensorRT": tensorrt,
    "CoreML": coreml,
    "CANN": cann,
}


def backend_for(engine_name: str):
    """The module that knows this runtime."""
    try:
        return BACKENDS[engine_name]
    except KeyError:
        raise ValueError(f"Unsupported inference engine: {engine_name!r}")


__all__ = ["BACKENDS", "backend_for"]
