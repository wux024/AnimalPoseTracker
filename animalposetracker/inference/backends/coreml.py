"""The CoreML backend: an ``.mlpackage`` compiled for Apple silicon."""

from __future__ import annotations

from typing import Any, Dict, Tuple


def load(engine) -> None:
    try:
        import coremltools as ct

        engine.model = ct.models.MLModel(engine._weights_path)
        description = engine.model.get_spec().description
        engine.input_name = description.input[0].name
        engine._runtime_output_names = tuple(
            output.name for output in description.output
        )
        engine._runtime_output_shapes = {}
        for output in description.output:
            multi_array = getattr(output.type, "multiArrayType", None)
            if multi_array is None or not multi_array.shape:
                continue
            engine._runtime_output_shapes[output.name] = tuple(
                int(dimension) for dimension in multi_array.shape
            )
        input_type = description.input[0].type
        if hasattr(input_type, "imageType"):
            shape = input_type.imageType
            engine._input_width = shape.width
            engine._input_height = shape.height
    except ImportError:
        raise ImportError("Please install coremltools to use CoreML engine.")


def infer(engine, inputs, names) -> Tuple[Any, Dict[str, Tuple[int, ...]]]:
    return engine.model.predict({engine.input_name: inputs}), {}


__all__ = ["load", "infer"]
