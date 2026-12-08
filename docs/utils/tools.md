# tools/ reference

## anipose_toml_to_cameras.py

Converts an Anipose `calibration.toml` (Rodrigues rotation vectors and OpenCV `(k1, k2, p1, p2)` distortion) into AnimalPoseTracker's `cameras.yaml` (`3×3` rotation matrix and `brown` distortion).

```bash
python tools/anipose_toml_to_cameras.py \
    --toml calibration.toml --out configs/cameras.yaml \
    --image-size 1280x1024 --names camA,camB,camC --world-unit mm
```

## convert_coco_to_yolo_det.py

Converts a COCO keypoint dataset (`annotations/{train,val,test}.json`) into a single-class YOLO bounding-box detection dataset (`images/`, `labels/`, and `data.yaml`) for training top-down detectors.

```bash
python tools/convert_coco_to_yolo_det.py \
    --dataset /path/to/coco_dataset --out /path/to/yolo_det --class-name hand
```

## convert_dlc_to_dataset.py

Converts a DeepLabCut project (`config.yaml` and `labeled-data/*/CollectedData_*.csv`) into AnimalPoseTracker's COCO pose dataset layout (`images/{train,val,test}/`, `annotations/{train,val,test}.json`, and `dataset.yaml`).

```bash
python tools/convert_dlc_to_dataset.py \
    --project /path/to/dlc_project --out /path/to/dataset \
    --class-name koi --split 8:1:1 --seed 0 --flip eye_l-eye_r
```

## convert_legacy_checkpoint.py

Reads a legacy object-serialized `.pt` checkpoint and writes a plain `weights_only=True`-compatible checkpoint without changing the weights. If `output` is omitted, it writes `<stem>-weights.pt` next to the source.

```bash
python tools/convert_legacy_checkpoint.py old.pt new.pt
```

## migrate_legacy_configs.py

Splits legacy projects still carrying a single `configs/runtime.yaml` into `configs/engine.yaml` and `configs/analysis.yaml`, reporting any unrecognized keys that were not carried over. Copies the original file to `runtime.yaml.bak` unless `--no-backup` is passed, and skips projects that already have `configs/engine.yaml`.

```bash
python tools/migrate_legacy_configs.py --root projects --dry-run
python tools/migrate_legacy_configs.py --root projects
```

## demo_clips.py

Renders stacked 2D-video and 3D-skeleton demonstration GIFs (`hand`, `koi`) via `ffmpeg`. Accepts optional clip names plus `--frames`, `--stride` (default `2`), and `--fps` (default `15`). Requires the local source footage, which is not in the repository.

## screenshots.py

Renders the desktop workspace screenshots offscreen (`QT_QPA_PLATFORM=offscreen`) using a temporary three-camera project in light theme and writes the PNGs into `docs/assets/screenshots/` without touching saved user settings:

```bash
QT_QPA_PLATFORM=offscreen QT_QPA_FONTDIR="C:/Windows/Fonts" python -m tools.screenshots
```

## chimpact_tracking_eval.py

CLEAR-MOT (MOTA/MOTP) and IDF1 for ChimpACT, scored video by video. ChimpACT ships one
label file per clip covering every tenth frame; the tracker still runs on every frame so
its motion model sees the whole sequence, but only the annotated frames are scored. Ground-truth
identities come from `bbox_id_ori`. Progress is printed per clip with running MOTA/IDF1.

```bash
python tools/chimpact_tracking_eval.py \
    --weights engine/export/onnx/l/best.onnx \
    --config projects/<project>/configs/dataset.yaml \
    --labels /path/to/ChimpACT_release_v1/labels \
    --videos /path/to/ChimpACT_release_v1/videos_full \
    --tracker bytetrack --output engine/tracking_eval/bytetrack
```

Output: `tracking_metrics.json` and `tracking_summary.csv`. The protocol is
`loose-all-clips` — every clip is evaluated, including clips whose frames took part in
training, so the numbers are optimistic; the JSON records this. `--iou` sets the match
threshold (0.5), `--max-clips` / `--max-frames` trim a smoke run, `--self-check` validates
the scorer on synthetic tracks. This script replaces the earlier `tools/tracking_eval.py`.

## dlc_benchmark.py

Writes the data half of a DeepLabCut multi-animal benchmark submission (Lauer et al.,
*Nature Methods* 2022): one JSON object keyed by image name, one instance list per image.
The loader class itself belongs in the benchmark repository, not here.

```bash
python tools/dlc_benchmark.py --predictions results/predict/predictions.json \
    --dataset-yaml configs/dataset.yaml --output trimouse-predictions.json
```

Image names default to `<folder>_<file>`, matching the benchmark's flat
`<video>_<frame>.png` indexing; pass `--keep-basename` for an already-flat layout.
Keypoint names come from `keypoint_names` in `--dataset-yaml` (or comma-separated `--keypoint-names`) and fall back to `kpt_<i>`;
`--min-score` drops low-confidence instances.

## reid_export.py

Wraps a standard backbone into the contract the ReID encoder expects: input
`(N, 3, H, W)` in `0..1`, output a single `(N, D)` vector. `torchvision` and `torch.hub`
backbones do not honor that shape on their own — they expect ImageNet normalization, and some
return a 4-D map or a dict — so this tool bakes the difference into the graph
once, offline.

```bash
python tools/reid_export.py --backbone dinov2_vits14 --output dinov2.onnx
```

`--backbone` picks from the table in the script: `dinov2_vits14`, `dinov2_vitb14`,
`resnet50`, `convnext_tiny`. Adding another is one entry (how to load it, how it
normalizes, how its output becomes a vector) rather than new logic; there is no
architecture guessing. The batch axis stays dynamic so one call can encode every box of a
frame, while the spatial axes stay fixed so the encoder can read its crop size off the
graph.

The result plugs straight into `--track-model`, and a purpose-trained ReID model exports
the same way — the wrapper only has to produce the same `(N, D)` shape.

## Adding a tool

A script belongs in `tools/` when it is for maintainers: it is not part of the installed
package, and it may depend on things the runtime does not.
