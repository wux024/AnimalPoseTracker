"""The two functions every runtime module provides, and the shape helpers they share.

A backend module is not a class: the state it works on (``model``, ``input_name``,
TensorRT's context and bindings) already lives on :class:`InferenceEngine`, and moving it
into six small objects would change where every attribute lives without changing what any
of them does. What a backend owns is the answer to two questions:

``load(engine)``
    build the runtime object and fill in ``engine.model``, ``engine.input_name`` and the
    output names/shapes the runtime can report.

``infer(engine, inputs, names)``
    run one preprocessed batch and return ``(raw_outputs, shapes)``; ``shapes`` is only
    filled by a runtime whose output shapes could not be read before the first forward
    pass (OpenCV), and is empty otherwise.

Nothing here imports a runtime package at module level, and nothing here imports torch:
that is what lets the engine load on a machine that has only one deployment runtime
installed.
"""

from __future__ import annotations

import operator
from typing import Tuple


def static_shape(shape) -> Tuple[int, ...]:
    """Normalise a backend-reported tensor shape to plain ints.

    Only static, non-negative dimensions survive; anything else (ONNX Runtime's
    symbolic dimension names, OpenVINO's dynamic markers, ``None``, negative
    sentinels) becomes ``-1``. Consumers treat ``-1`` as "unknown, skip me" --
    see ``inference.cli._resolve_num_classes`` and
    ``inference.schema_resolution.resolve_output_schema`` -- so the sentinel has
    to be uniform across engines rather than each backend's own convention.

    Dimensions are converted through ``operator.index`` rather than ``int()`` so
    that integer-like scalars a backend may hand back (``numpy.int64`` from a
    descriptor, for instance) count as static. ``bool`` is rejected explicitly
    because it is integer-like but is not a dimension.
    """
    normalised = []
    for dimension in shape:
        try:
            value = operator.index(dimension) if not isinstance(dimension, bool) else None
        except TypeError:
            value = None
        normalised.append(value if value is not None and value >= 0 else -1)
    return tuple(normalised)


def partial_shape_to_static(partial) -> Tuple[int, ...]:
    """Convert an OpenVINO partial shape into static ints, ``-1`` per dynamic dim.

    Duck-typed on purpose: the caller passes whatever ``Output.get_partial_shape()``
    returned, and this module never imports OpenVINO at import time. Returns an
    empty tuple when the rank itself is dynamic, which callers read as "unknown".
    """
    try:
        if not partial.rank.is_static:
            return ()
        return tuple(
            int(dimension.get_length()) if dimension.is_static else -1
            for dimension in partial
        )
    except Exception:
        return ()


__all__ = ["static_shape", "partial_shape_to_static"]
