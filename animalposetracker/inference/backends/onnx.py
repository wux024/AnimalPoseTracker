"""The ONNX Runtime backend: execution providers, session options, output metadata."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from animalposetracker.inference.constant import ENGINEtoBackend

from animalposetracker.inference.backends.base import static_shape


def load(engine) -> None:
    """Initialise an ONNX Runtime session with the providers this device wants."""
    try:
        import onnxruntime as ort

        providers_list = ENGINEtoBackend["ONNX"][engine._device]
        providers_available = ort.get_available_providers()
        providers_used = [
            provider for provider in providers_list if provider in providers_available
        ]
        print(f"Initializing ONNX with providers: {providers_used}")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        engine.model = ort.InferenceSession(
            engine._weights_path,
            sess_options=sess_options,
            providers=providers_used,
        )

        engine.input_name = engine.model.get_inputs()[0].name
        outputs = engine.model.get_outputs()
        engine._runtime_output_names = tuple(output.name for output in outputs)
        engine.output_name = engine._runtime_output_names[0]
        # ONNX Runtime reports a symbolic dimension as a str, which static_shape turns
        # into -1; the schema resolver then skips it.
        engine._runtime_output_shapes = {
            output.name: static_shape(output.shape) for output in outputs
        }

        input_shape = engine.model.get_inputs()[0].shape
        if isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
            engine._input_width = input_shape[2]
            engine._input_height = input_shape[3]

        print(f"ONNX session successfully initialized with provider: {engine.model.get_providers()[0]}")
    except ImportError:
        raise ImportError("Please install onnxruntime to use ONNX engine.")
    except Exception as error:
        raise RuntimeError(f"Failed to initialize ONNX Runtime session: {error}")


def infer(engine, inputs, names) -> Tuple[Any, Dict[str, Tuple[int, ...]]]:
    raw_outputs = engine.model.run(list(names) or None, {engine.input_name: inputs})
    return raw_outputs, {}


__all__ = ["load", "infer"]
