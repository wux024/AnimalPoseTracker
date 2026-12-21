# Extra walkthroughs

Focused guides covering export formats, live streaming, multi-camera 3D pipelines, and the Python API.

| Guide | Covers |
|---|---|
| [Export format matrix](extra/01_export_matrix.md) | Exporting checkpoints, sidecar metadata, precision flags, and runtime validation |
| [Live stream inference](extra/02_live_stream.md) | Running exported models on cameras, files, and RTSP/HTTP streams without PyTorch |
| [Three-D pipeline](extra/03_three_d_pipeline.md) | End-to-end ChArUco calibration, triangulation, filtering, and rendering |
| [Python API](extra/04_python_api.md) | Driving projects and offline analysis stages directly from Python |

## Before you start

- Verify `animalpose-cli --version` works in your active environment.
- Install the optional extra matching your target format or runtime (see [Installing AnimalPoseTracker](../installation.md)).
- For live inference (`02_live_stream.md`), PyTorch is not required.
