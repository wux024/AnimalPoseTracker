"""The Ascend (CANN) backend, driven through ``ais_bench``."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from animalposetracker.inference.backends.base import static_shape


def load(engine) -> None:
    try:
        from ais_bench.infer.interface import InferSession

        engine.model = InferSession(0, engine._weights_path)
    except ImportError:
        raise ImportError("Please install ais_bench to use CANN engine.")
    probe_output_shapes(engine)


def infer(engine, inputs, names) -> Tuple[Any, Dict[str, Tuple[int, ...]]]:
    return engine.model.infer([inputs]), {}


def probe_output_shapes(engine) -> None:
    """Best-effort output probe for the Ascend backend.

    ``ais_bench``'s session API differs between releases, and a missing probe
    only costs the automatic schema-detection path -- the decoder validates
    shapes itself at decode time -- so every failure is swallowed.

    Names are recorded too, but only when nothing was configured: the
    ``output_names`` property prefers the artifact metadata, so a sidecar
    mapping still wins. Without this, an artifact that carries no sidecar
    would leave the decoder looking for its default tensor name in a mapping
    keyed by whatever the backend calls it.
    """
    try:
        outputs = list(engine.model.get_outputs())
    except Exception:
        return
    shapes: Dict[str, Tuple[int, ...]] = {}
    names = []
    for index, output in enumerate(outputs):
        name = getattr(output, "name", None) or f"output_{index}"
        names.append(str(name))
        shape = getattr(output, "shape", None)
        if shape is not None:
            shapes[str(name)] = static_shape(shape)
    if shapes:
        engine._runtime_output_shapes = shapes
    if names and not engine._configured_output_names:
        engine._runtime_output_names = tuple(names)


__all__ = ["load", "infer", "probe_output_shapes"]
