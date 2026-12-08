# Inferencer GUI

`animalpose-inferencer` runs an exported artifact — no project, no checkpoint — on a camera or a
video file (use `animalpose-cli infer --source <url>` for RTSP/HTTP streams). It is the deployment window: what it loads is what you ship.

## What the window is for

- Read an ONNX, OpenVINO, TensorRT, CoreML, CANN, or OpenCV artifact.
- Run either one-stage models or two-stage SimCC models paired with an ONNX detector.
- Preview a camera or video file before starting.
- Draw and track poses live (including optional ONNX ReID).
- Write per-frame JSON-lines records and an optional rendered video.

It does not train or evaluate; the workspace does that.

## Launch and load

```bash
animalpose-inferencer
```

Pick the configuration file and the poser weights. The available engines and devices appear
automatically, filtered by what the artifact can run on.

https://github.com/user-attachments/assets/db726dd8-a092-40e3-94ea-e3d423973a03

The configuration file describes the classes and keypoints. Either style is accepted: a
project YAML (`classes_name` / `keypoint_names` / `skeleton`) or a dataset YAML (`names` /
`kpt_shape` / `skeleton`). These keys are not only labels — their counts tell the decoder how
the output tensor is laid out, so a configuration that disagrees with the artifact shifts the
keypoint block and decodes nonsense.

## Choosing a source

- **Use Video** — pick any video file OpenCV can decode.
- **Use Camera** — select a detected camera; set Width, Height, and FPS before starting, and make sure the
  camera supports them.
- *(For RTSP or HTTP stream URLs, use `animalpose-cli infer --source <url>`.)*

https://github.com/user-attachments/assets/007caeb6-b5b2-48a8-9873-58ff9db002b7

## Engine and device

The engine is implied by the artifact format; the device list comes from the runtime. A CPU
device always works, a GPU device needs the matching build (CUDA for ONNX Runtime GPU and
TensorRT, the Intel runtime for OpenVINO, and so on).

The full matrix, with the extra each engine needs, is in
[Installing AnimalPoseTracker](../../installation.md).

## Starting a run

Set the thresholds, then click **Start**:

| Control | Effect |
|---|---|
| **Poser Conf** / **Detector Conf** | pose confidence threshold (one-stage) or detector confidence threshold (two-stage) |
| **NMS IoU** | overlap threshold for suppression (one-stage) |
| **Track** / **ReID** | enables multi-object tracking (`bytetrack`, `botsort`, `ocsort`, `deepocsort`, `fasttrack`, `tracktrack`) and optional ONNX appearance ReID |
| visualization toggles | boxes, keypoints, skeleton, class labels, background mode, and timing overlays |

https://github.com/user-attachments/assets/0b57bba6-9ed6-47b1-9f4f-1d449762c784

## Records and output

Every run writes `engine/inference/records.json` as JSON-lines (one `{"frame": ..., "predictions": [...]}` object per line, matching `animalpose-cli infer --records`), with `track_id` on every
detection when **Track** is enabled. There is no switch for it: the records are always written when frames are processed.

**Save Video** writes the rendered frames to `engine/inference/output.avi`.

## Two-stage artifacts

To run a SimCC artifact (`AnimalViTPose`), switch the mode button to **Mode: Two-stage**, select an ONNX detector with **Select Detector**, and select the SimCC poser artifact with **Select Poser** (or run `animalpose-cli infer --detector-weights <detector.onnx>` from the terminal). One-stage mode accepts one-stage layouts only.
