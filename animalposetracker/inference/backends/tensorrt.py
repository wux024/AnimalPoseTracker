"""The TensorRT backend: build or load a plan, bind buffers, run the CUDA stream."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


def load(engine) -> None:
    try:
        import tensorrt as trt

        from animalposetracker.inference.utils import allocate_buffers

        logger = trt.Logger(trt.Logger.WARNING)
        if Path(engine._weights_path).suffix == ".onnx":
            engine.model = _build_from_onnx(engine, logger)
        else:
            engine.model = _load_plan(engine, logger)
        engine.context = engine.model.create_execution_context()
        engine.inputs, engine.outputs, engine.bindings, engine.stream = allocate_buffers(
            engine.model
        )

        output_names = []
        output_shapes = {}
        for index in range(engine.model.num_io_tensors):
            tensor_name = engine.model.get_tensor_name(index)
            if engine.model.get_tensor_mode(tensor_name) == trt.TensorIOMode.OUTPUT:
                output_names.append(tensor_name)
                output_shapes[tensor_name] = tuple(
                    int(dimension)
                    for dimension in engine.model.get_tensor_shape(tensor_name)
                )
        engine._runtime_output_names = tuple(output_names)
        engine._runtime_output_shapes = output_shapes

        input_layer_shape = engine.model.get_tensor_shape(engine.model.get_tensor_name(0))
        engine._input_width = input_layer_shape[2]
        engine._input_height = input_layer_shape[3]
    except ImportError:
        raise ImportError("Please install tensorrt and cuda-python to use TensorRT engine.")
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file {engine._weights_path} not found.")
    except Exception as error:
        raise RuntimeError(f"TensorRT initialization failed: {error}")


def infer(engine, inputs, names) -> Tuple[Any, Dict[str, Tuple[int, ...]]]:
    from animalposetracker.inference.utils import do_inference

    engine.inputs[0].host = inputs
    raw_outputs = do_inference(
        context=engine.context,
        engine=engine.model,
        bindings=engine.bindings,
        inputs=engine.inputs,
        outputs=engine.outputs,
        stream=engine.stream,
    )
    # TensorRT hands back flat buffers; reshape with the shapes read at load time so the
    # decoder sees the same layout the other backends report.
    shaped = []
    for index, output in enumerate(raw_outputs):
        name = names[index] if index < len(names) else None
        shape = engine._runtime_output_shapes.get(name)
        array = np.asarray(output)
        if shape and all(dimension >= 0 for dimension in shape):
            if array.size == int(np.prod(shape)):
                array = array.reshape(shape)
        shaped.append(array)
    return shaped, {}


def _build_from_onnx(engine, logger):
    """Build a TensorRT engine from an ONNX file (TensorRT 10.x API)."""
    try:
        import tensorrt as trt

        with trt.Builder(logger) as builder, builder.create_network(0) as network, \
                builder.create_builder_config() as config, trt.OnnxParser(network, logger) as parser, \
                trt.Runtime(logger) as runtime:
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
            with open(engine._weights_path, "rb") as model:
                print("Beginning ONNX file parsing")
                if not parser.parse(model.read()):
                    print("ERROR: Failed to parse the ONNX file.")
                    for index in range(parser.num_errors):
                        print(parser.get_error(index))
            plan = builder.build_serialized_network(network, config)
            return runtime.deserialize_cuda_engine(plan)
    except ImportError:
        raise ImportError("Please install tensorrt and cuda-python to use TensorRT engine.")
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file {engine._weights_path} not found.")
    except Exception as error:
        raise RuntimeError(f"TensorRT engine build failed: {error}")


def _load_plan(engine, logger):
    """Load a pre-built TensorRT engine."""
    try:
        import tensorrt as trt

        with open(engine._weights_path, "rb") as stream, trt.Runtime(logger) as runtime:
            return runtime.deserialize_cuda_engine(stream.read())
    except ImportError:
        raise ImportError("Please install tensorrt and cuda-python to use TensorRT engine.")
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file {engine._weights_path} not found.")
    except Exception as error:
        raise RuntimeError(f"TensorRT engine load failed: {error}")


__all__ = ["load", "infer"]
