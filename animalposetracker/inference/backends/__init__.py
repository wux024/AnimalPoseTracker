"""Runtime backends, one module per deployment format.

Every module answers the same two calls -- ``load(engine)`` and ``infer(engine, inputs,
names)`` -- and none of them imports its deployment runtime (onnxruntime, TensorRT,
OpenVINO, coremltools, ais_bench) until ``load`` runs, which is what lets the engine
import on a machine that has only one runtime installed.

The engine keeps the state (``model``, ``input_name``, TensorRT's context and buffers);
a backend module only knows how to fill it in and how to run it. ``registry`` is the one
place that maps a format name onto a module.
"""

from __future__ import annotations

from animalposetracker.inference.backends.base import partial_shape_to_static, static_shape
from animalposetracker.inference.backends.registry import BACKENDS, backend_for

__all__ = [
    "BACKENDS",
    "backend_for",
    "partial_shape_to_static",
    "static_shape",
]
