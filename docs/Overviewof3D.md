# 3D AnimalPoseTracker

Two or more synchronized cameras make a third dimension reachable: the same keypoint seen
by each view intersects at one world point. This page covers the stage end to end — creating
a 3D project, calibrating the rig, triangulating the 2D records, and rendering the result.

## **ATTENTION: this stage assumes:**

- **At least two synchronized cameras.** The stage triangulates across views; one camera
  cannot produce a 3D point.
- **A project created with `--analysis`.** The flag lives in `project.yaml` (`analysis: true`) and enables
  `configs/analysis.yaml`, `configs/cameras.yaml`, the `sources/` and `analysis/` directories, and the **Pose Analysis Pipeline** GUI tab.
- **A ChArUco board you can print.** The square and marker sizes set the world scale, so
  measure the printed board rather than trusting the nominal size.
- **One prediction table per camera.** The triangulator scans `analysis/pose2d/<state>/` and groups
  the tables by clip: `analysis/pose2d/unfiltered/hand_0_camA.csv`, `analysis/pose2d/unfiltered/hand_0_camB.csv`, and `analysis/pose2d/unfiltered/hand_0_camC.csv` become one
  recording named `hand_0`.

Public-benchmark projects are refused: they ship no multi-camera capture, so there is nothing
to calibrate against.

### **If you need more than two cameras**

Nothing in the stage is limited to two. `calibrate` takes one `--view` per camera and fits a
joint bundle adjustment across all of them; the association and the triangulation scale the
same way. More cameras buy robustness — a joint seen by four views survives one bad view.

## Jump in with direct multi-camera support:

The five steps below produce a 3D sequence from a calibrated rig and the 2D predictions you
already have.

### (1) Create a New 3D Project

Pass `--analysis` at creation time (using custom keypoint arguments or your own dataset YAML; packaged public benchmarks cannot use `--analysis`):

```bash
animalpose-cli create --keypoints 21 --classes 1 --class-names hand \
    --workspace projects --name demo3d --worker me \
    --model AnimalRTPose --scale N --date demo --analysis
```

The project gains two extra configuration files and the source/analysis directories:

```text
projects/demo3d-me-AnimalRTPose-N-demo/
├── configs/
│   ├── analysis.yaml       pose2d, calibrate, pose3d, filter, angles, render, and pipeline settings
│   └── cameras.yaml        written by `calibrate`, read by `pose3d`
├── sources/                images/, videos/, extracted/
└── analysis/
    ├── pose2d/             unfiltered/ and filtered/ 2D CSV tables and videos/
    └── pose3d/             2d-<state>/3d-<state>/<clip>.csv, <clip>-report.json, angles/, videos/
```

An existing custom model-only project can enable this stage later from **Tools → Enable pose analysis for this
project**, which sets `analysis: true` in `project.yaml`, writes `configs/analysis.yaml` and an empty `configs/cameras.yaml`, and creates `sources/` and `analysis/`
without touching anything else. The flag is one-way, and public-benchmark projects remain locked
out.

### (2) ChArUco calibration

`calibrate` takes one ChArUco view per camera — an image folder or a video — fits one
constrained lens model per camera, and writes `configs/cameras.yaml`:

```bash
animalpose-cli calibrate \
    --view camA=frames/camA --view camB=frames/camB --view camC=frames/camC \
    --board-squares 10x7 --square-size 22 --marker-size 16.5 \
    --output configs/cameras.yaml
```

| Option | Meaning |
|---|---|
| `--view camera=path` | Repeat once per camera; accepts an image directory or a video |
| `--board-squares 10x7` | ChArUco squares, columns × rows |
| `--square-size` / `--marker-size` | Millimeters; these set the world scale, so measure the printed board |
| `--dictionary` | ArUco dictionary, default `DICT_4X4_50` |
| `--frame-step` / `--max-frames` | Video sampling stride and per-view frame cap |
| `--min-corners` | Minimum ChArUco corners per usable frame (default 12) |
| `--intrinsic-frames` | Frames used for the lens fit, default 60 — OpenCV slows down sharply past this |
| `--intrinsic-model` | Lens model: `brown` for an ordinary lens (default), `fisheye` for a fisheye rig, `none` for a distortion-free pinhole. `auto` guesses from the 2D reprojection RMS and is only for an unknown lens — that number says nothing about how the views agree in 3D |
| `--intrinsics-from` | Reuse the lens model and distortion of an existing calibration |
| `--anchor` | Camera whose pose defines the world origin (default: first `--view`) |
| `--world-unit mm\|cm\|m` | World coordinate unit (default `mm`) |
| `--sync hardware\|software\|unknown` | Recorded in the rig and reported by `pose3d --check-sync` |
| `--report` | Optional path to write a per-camera intrinsics/extrinsics CSV summary |
| `--force` | Overwrite an existing `cameras.yaml` |

The fit uses a bundle adjustment over all views; `--skip-joint` falls back to the PnP median.
`--holdout` (default 0.2) keeps frames back for the reported error.

Shoot the board from the angles the animals will occupy: a board that only ever appears
flat-on gives a well-conditioned intrinsic fit and a poorly constrained extrinsic one.

### (3) Check calibration

Two checks catch most mistakes before triangulation:

**Reprojection error of the held-out frames.** `calibrate` prints the reprojection summary (and writes per-camera RMS when `--report` is passed); a per-camera error an order of magnitude above the others usually
means a mis-detected board or a wrong square size.

```bash
animalpose-cli calibrate --view camA=frames/camA --view camB=frames/camB \
    --board-squares 10x7 --square-size 22 --marker-size 16.5 \
    --output configs/cameras.yaml --force
```

**Temporal alignment.** `pose3d --check-sync` compares the reprojection residual over time
across views; a drift means the cameras are not synchronized.

```bash
animalpose-cli pose3d --config configs/analysis.yaml --check-sync
```

The decisive check is visual and comes after triangulation: inspect the rendered views in step (5) (`render-2d`, `render-3d`, and `render-combined`) to verify that the reconstructed 3D pose agrees with the camera footage across views.

### (4) Triangulate

`pose3d` scans `analysis/pose2d/<state>/` (choosing `unfiltered` or `filtered` from `common.filtered_2d` in `configs/analysis.yaml`), groups the tables by clip, and writes one set per clip
into `analysis/pose3d/2d-<state>/`:

| Path | Contents |
|---|---|
| `3d-unfiltered/<clip>.csv` | Every frame and instance with per-keypoint `x`, `y`, `z`, `err` (reprojection error), and `conf` columns (rejected points are left empty) |
| `3d-unfiltered/<clip>-report.json` | Calibration snapshot, thresholds, sync check, and association statistics |
| `3d-filtered/<clip>.csv` | Smoothed 3D keypoints, written by `filter-3d` (or automatically when `common.filtered_3d: true`) |

```bash
animalpose-cli pose3d                                  # every clip under analysis/pose2d/<state>
animalpose-cli pose3d --clips hand_0 hand_1            # specific clips only
animalpose-cli pose3d --render-3d                      # also write the 3D video
animalpose-cli pose3d --association epipolar
animalpose-cli pose3d --check-sync --no-refine
```

Every frame is solved in blocks: one batched call per block of 2048 frames instead of one
SVD per joint. `numpy` is the default and needs nothing extra; `numba` and `jax-gpu` need
their respective extras and only pay off past roughly 60k points per block. There is no per-joint
RANSAC — the whole camera set is solved first, any view that reprojects past
`--reprojection-threshold` is dropped, and the joint is solved again from the remaining views.
`--no-refine` skips the per-joint least-squares polish. On 200 frames of 17 keypoints, a
block takes 4.6 s, or 0.9 s with `--no-refine`; `<clip>-report.json` records the settings under
`triangulation`.

In the Python API (`reconstruct_project`), `views={camera: path}` can override individual camera tables, while on the CLI no explicit paths are needed: `pose2d` writes `analysis/pose2d/unfiltered/<clip>_<camera>.csv`, and the filename alone
tells `pose3d` which clip and camera it belongs to:

```bash
animalpose-cli pose2d                        # every video under sources/videos
animalpose-cli pose2d --clips hand_0         # one recording
animalpose-cli pose2d --render-2d            # also draw the keypoints back onto the source
```

#### Associating instances across cameras

`--association` decides which detection in one camera belongs to which in another:

- `index` (default) pairs the n-th instance of every camera. It is only valid with a single
  animal per frame.
- `epipolar` matches by the epipolar constraint, so detection order, a dropped detection,
  or two animals crossing cannot swap identities. Cost is the Sampson distance, capped by
  `--max-sampson` (default 25 px).

Each triangulated instance in the `reconstruct_project()` payload records the chosen instance per camera (`view_indices`), while `<clip>.csv` writes `frame`, `instance`, and per-keypoint `x`/`y`/`z`/`err`/`conf` columns, and
`<clip>-report.json` carries the match counts under `association_stats`.

### (5) Visualize

`render-2d`, `render-3d`, and `render-combined` turn the sequence into videos, and
`angles` writes the joint-angle table (when `angles.joints` is configured in `configs/analysis.yaml`):

```bash
animalpose-cli render-2d --config configs/analysis.yaml
animalpose-cli render-3d --config configs/analysis.yaml --plot analysis/pose3d/trajectory.png
animalpose-cli render-combined --config configs/analysis.yaml
animalpose-cli angles --config configs/analysis.yaml
```

| Output | Command | Path |
|---|---|---|
| 2D overlay video per camera | `render-2d` | `analysis/pose2d/<2d_state>/videos/<clip>_<cam>.mp4` |
| 3D view video | `render-3d` | `analysis/pose3d/2d-<2d_state>/3d-<3d_state>/videos/<clip>.mp4` |
| Combined camera row + 3D view | `render-combined` | `analysis/pose3d/2d-<2d_state>/3d-<3d_state>/videos/<clip>-combined.mp4` |
| Trajectory PNG for one instance | `render-3d --plot` | path passed to `--plot` |
| Joint angles, one row per frame | `angles` | `analysis/pose3d/angles/2d-<2d_state>/3d-<3d_state>/<clip>.csv` |

`common.filtered_2d` and `common.filtered_3d` in `configs/analysis.yaml` select which state (`unfiltered` or `filtered`) every downstream command reads and writes alongside. `--stride` keeps every n-th frame; `--fps` sets the output frame rate; `--revolve` rotates the 3D camera around the subject; `--azimuth`, `--elevation`, `--view-camera`, and `--zoom` control the 3D viewpoint.

`render-2d` replays the source video recorded in each `pose2d` CSV table and draws the 2D skeleton; `render-combined` stacks the rendered camera tiles across the top above the `render-3d` view (run `render-2d` and `render-3d` first), making it straightforward to inspect each frame alongside its 3D reconstruction.

#### The same stage in the GUI

The **Pose Analysis Pipeline** tab appears only for projects with `analysis: true`. It
lists the cameras, lets you double-click a cell to pick that camera's calibration folder or
video and its predictions file, and provides five stage buttons (`Run calibration`, `2D`, `Run 3D reconstruction`, `Render`, and `Run` for `pipeline` — right-click any button for its stage options) with
live output on the page. The commands it runs are the CLI's own; the page simply collects the
paths and parameters.

### If you use this code

Cite the toolbox and the paper the 3D formulation comes from — [Wu et al. 2022](https://doi.org/10.1016/j.engappai.2022.104667)
for the motion-parameter formulation and [Wu et al. 2024](https://doi.org/10.1109/JSEN.2024.3374236)
for the tracked-keypoint perception system. See [Citation](citation.md).
