# Device and precision

The inferencer picks a device from the runtime it finds, and a precision from the artifact. Both
can be overridden, and knowing which is which avoids the common "it runs but slowly" case.

## Device strings

Live inference (`animalpose-cli infer --device` and the **Inference Device** dropdown) uses platform- and backend-keyed device names (`animalposetracker/inference/device_resolution.py`):

| String | Means | Available when |
|---|---|---|
| *(omitted)* | first device the selected engine offers on the detected CPU platform | always |
| `CPU` | generic alias resolved to `Intel CPU`, `AMD CPU`, or `ARM CPU` | always |
| `Intel CPU` / `AMD CPU` / `ARM CPU` | explicit CPU execution | matching host platform |
| `NVIDIA GPU` / `NVIDIA GPU TensorRT` | CUDA or TensorRT execution | NVIDIA GPU + matching runtime (`onnxruntime-gpu`, `tensorrt`, or CUDA OpenCV) |
| `Intel GPU` / `Intel NPU` / `AMD GPU` | integrated/discrete GPU or Intel NPU | OpenVINO, ONNX Runtime, or matching OpenCV build |
| `Metal` | Apple Silicon GPU / CoreML | macOS on ARM (`CoreML`, `ONNX`, `OpenCV`) |
| `Ascend NPU` | Huawei Ascend accelerator | ARM Linux with CANN (`CANN`, `ONNX`, `OpenCV`) |

The GUI lists only the devices detected for the installed runtime and host hardware.

## Precision

| Setting | Effect | Where it helps |
|---|---|---|
| `FP32` | full precision (default) | correctness checks, CPU |
| `FP16` | half precision | GPU and NPU, usually with minimal accuracy cost |
| `INT8` | quantized | edge devices; requires a calibrated artifact |

Precision is a property of the **artifact**, not only of the runtime: an FP32 ONNX file will not
run as INT8 just because `--bits INT8` was passed. Export with the precision you intend to deploy.

## Fallbacks

When the requested device or precision is unavailable, the run does not silently downgrade:

- an unavailable device fails at startup with an error naming the unsupported selection;
- an artifact whose precision the runtime cannot execute fails before the first frame.

That is deliberate — a run that silently falls back to the CPU is worse than one that says it
cannot use the GPU, because the first looks like it works.

## Checking what a run uses

The inferencer logs the selected engine, device, and execution provider at startup (and displays timing overlays in the GUI). If they
are not what you expected, check the engine/device selection rather than the model weights.
