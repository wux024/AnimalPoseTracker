"""Turn a COCO keypoint dataset into a YOLO detection dataset (boxes only).

The top-down pose model needs a detector to supply the crop at inference time. The
boxes here are the same ones the pose dataset carries, derived from the keypoints,
so a detector trained on them produces crops with the same framing the pose model
was trained on -- swapping in hand-drawn object outlines would shift that framing.

Output layout::

    <out>/
      images/{train,val,test}/<name>   symlinks to the source images
      labels/{train,val,test}/<name>.txt   "class cx cy w h", normalised
      data.yaml                        path / train / val / test / names

Example:

    python tools/convert_coco_to_yolo_det.py \
        --dataset /root/wux024/datasets/HandPose --out /root/wux024/datasets/HandPose_det
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

SPLITS = ("train", "val", "test")


def clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def convert_split(dataset: Path, out: Path, split: str, class_index: int) -> int:
    annotation_path = dataset / "annotations" / f"{split}.json"
    if not annotation_path.is_file():
        return 0
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))

    sizes = {image["id"]: (int(image["width"]), int(image["height"]), image["file_name"])
             for image in payload["images"]}
    grouped: dict = {}
    for annotation in payload["annotations"]:
        entry = sizes.get(annotation["image_id"])
        if entry is None:
            continue
        grouped.setdefault(annotation["image_id"], []).append(annotation)

    image_dir = out / "images" / split
    label_dir = out / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for image_id, annotations in grouped.items():
        width, height, file_name = sizes[image_id]
        if width <= 0 or height <= 0:
            continue
        source = dataset / file_name
        if not source.is_file():
            continue
        link = image_dir / Path(file_name).name
        if not link.exists():
            link.symlink_to(source.resolve())

        lines: List[str] = []
        for annotation in annotations:
            x, y, w, h = annotation["bbox"]
            cx = clamp((x + w / 2) / width)
            cy = clamp((y + h / 2) / height)
            nw = clamp(w / width)
            nh = clamp(h / height)
            if nw <= 0 or nh <= 0:
                continue
            lines.append(f"{class_index} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        if not lines:
            continue
        (label_dir / f"{Path(file_name).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True, help="COCO keypoint dataset directory")
    parser.add_argument("--out", type=Path, required=True, help="YOLO detection dataset directory")
    parser.add_argument("--class-name", required=True, help="Single class name, e.g. hand")
    args = parser.parse_args()

    counts = {}
    for split in SPLITS:
        counts[split] = convert_split(args.dataset, args.out, split, 0)

    lines = [
        "# Boxes derived from the COCO keypoint annotations of the pose dataset.",
        f"path: {args.out.resolve()}",
    ]
    for split in SPLITS:
        lines.append(f"{split}: images/{split}" if counts[split] else f"# {split}: no images")
    lines += ["names:", f"  0: {args.class_name}"]
    (args.out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"train {counts['train']}, val {counts['val']}, test {counts['test']}")
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
