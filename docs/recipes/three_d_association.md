# 3D association and rendering

## Index vs epipolar

- `index` pairs the n-th instance across cameras; correct only for one animal
- `epipolar` matches by the Sampson distance, capped by `--max-sampson`
- epipolar needs a calibrated rig; a bad calibration fails every match

## Rendering commands and state selection

- `render-2d` draws 2D skeletons onto each camera video (`analysis/pose2d/<state>/videos/<clip>_<cam>.mp4`)
- `render-3d` renders the 3D view (`analysis/pose3d/2d-<state>/3d-<state>/videos/<clip>.mp4`; pass `--revolve` to rotate the camera or `--plot <path.png>` for a trajectory plot)
- `render-combined` stacks the rendered 2D camera row above the 3D view (`<clip>-combined.mp4`)
- `common.filtered_2d` and `common.filtered_3d` in `configs/analysis.yaml` choose whether unfiltered or filtered tables are read

## Reading the report

- `<clip>-report.json` records per-frame match counts under `association_stats`
- `view_indices` in the `reconstruct_project()` result payload shows which camera detection was chosen per instance
- a falling average view count indicates that cross-camera association is failing
