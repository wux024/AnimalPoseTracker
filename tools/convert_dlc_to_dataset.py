"""Convert a DeepLabCut project into the standard dataset layout.

Output matches the layout the tracker already trains on (same shape as the
ChimpACT dataset)::

    <out>/
      dataset.yaml          path / train / val / test / annotation_format: coco
      images/{train,val,test}/<session>_<frame>.png
      train.json val.json test.json

Frames are shuffled with a fixed seed and split 8:1:1 by default. File names are
prefixed with the session directory because every DLC camera names its frames
img001.png, and a flat layout would collide.

The bodypart order from config.yaml is preserved, so keypoint indices line up
with the original labelling. ``--flip`` takes the mirror pairs as ``a-b`` and
fills the rest as self-mapped, which is what ``flip_idx`` needs to keep the
horizontal-flip augmentation usable.

Example:

    python tools/convert_dlc_to_dataset.py \
        --project /root/wux024/datasets/KoiPose0512/KoiPose-Adam-2021-05-09 \
        --out /root/wux024/datasets/KoiPose_std --class-name koi \
        --flip 5-6,7-12,8-13,9-14,10-15,11-16
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from PIL import Image


def read_bodyparts_and_skeleton(config_path: Path) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Pull bodypart order and skeleton edges out of a DLC config.yaml.

    DLC rewrites this file and repeats keys, so it is not reliably valid YAML;
    the two blocks are read with regexes instead of a YAML parser.
    """
    text = config_path.read_text(encoding="utf-8", errors="ignore")

    match = re.search(r"bodyparts:\s*\[(.*?)\]", text, re.S)
    if not match:
        raise ValueError(f"{config_path} has no bodyparts block")
    bodyparts = [p.strip() for p in match.group(1).replace("\n", " ").split(",") if p.strip()]

    edges: List[Tuple[str, str]] = []
    # Take everything from "skeleton:" up to the next top-level key. The block can end
    # as "]]" on the last chain, which a bracket-pair regex would miss.
    anchor = text.find("skeleton:")
    block = ""
    if anchor != -1:
        tail = text[anchor + len("skeleton:"):]
        stop = re.search(r"\n\s*[a-z_]+:", tail)
        block = tail[: stop.start()] if stop else tail
    if block:
        for group in re.findall(r"\[([^\[\]]+)\]", block):
            names = [name.strip() for name in group.split(",") if name.strip()]
            for left, right in zip(names, names[1:]):
                if left in bodyparts and right in bodyparts:
                    edges.append((left, right))
    return bodyparts, edges


def load_collected_data(csv_path: Path) -> List[Tuple[str, Dict[str, Dict[str, float]]]]:
    """Read a DLC CSV: three header rows, then one row per labelled frame."""
    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 4:
        raise ValueError(f"{csv_path} looks too short to carry a DLC header")

    bodypart_row, coord_row = rows[1], [cell.strip().lower() for cell in rows[2]]
    columns: Dict[int, Tuple[str, str]] = {}
    for index, (name, coord) in enumerate(zip(bodypart_row, coord_row)):
        if index == 0:
            continue
        if coord in ("x", "y") and name.strip():
            columns[index] = (name.strip(), coord)

    entries: List[Tuple[str, Dict[str, Dict[str, float]]]] = []
    for row in rows[3:]:
        if not row or not row[0].strip():
            continue
        values: Dict[str, Dict[str, float]] = {}
        for index, (name, coord) in columns.items():
            if index >= len(row):
                continue
            try:
                number = float(row[index].strip())
            except ValueError:
                number = float("nan")
            values.setdefault(name, {})[coord] = number
        entries.append((row[0], values))
    return entries


def frame_to_keypoints(values: Dict[str, Dict[str, float]],
                       bodyparts: Sequence[str]) -> Tuple[List[float], int]:
    """One CSV row -> flattened [x, y, v] triples in bodypart order."""
    flat: List[float] = []
    visible = 0
    for name in bodyparts:
        pair = values.get(name) or {}
        x = pair.get("x", float("nan"))
        y = pair.get("y", float("nan"))
        if isinstance(x, float) and math.isfinite(x) and math.isfinite(y) and not (x == 0 and y == 0):
            flat.extend([x, y, 2])
            visible += 1
        else:
            flat.extend([0.0, 0.0, 0])
    return flat, visible


def bbox_from_flat(keypoints: Sequence[float], pad: float = 0.05) -> List[float]:
    xs = [keypoints[i] for i in range(0, len(keypoints), 3) if keypoints[i + 2] > 0]
    ys = [keypoints[i + 1] for i in range(0, len(keypoints), 3) if keypoints[i + 2] > 0]
    if not xs:
        return [0.0, 0.0, 1.0, 1.0]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    return [x1 - w * pad, y1 - h * pad, w * (1 + 2 * pad), h * (1 + 2 * pad)]


def parse_flip(bodyparts: Sequence[str], spec: str) -> List[int]:
    """Mirror pairs as ``a-b`` (bodypart names or indices) -> full flip_idx."""
    index = {name: i for i, name in enumerate(bodyparts)}
    flip = list(range(len(bodyparts)))

    def resolve(token: str) -> int:
        token = token.strip()
        if token.isdigit():
            return int(token)
        if token not in index:
            raise ValueError(f"unknown bodypart {token!r} in --flip")
        return index[token]

    for pair in filter(None, (p.strip() for p in spec.split(","))):
        left, right = pair.split("-")
        a, b = resolve(left), resolve(right)
        flip[a] = b
        flip[b] = a
    return flip


def collect_frames(project_dir: Path, bodyparts: Sequence[str],
                   class_name: str) -> List[dict]:
    """Every labelled frame in the project, with keypoints and box ready for COCO."""
    root = project_dir / "labeled-data"
    sets = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith("_labeled"))
    frames: List[dict] = []

    for set_dir in sets:
        csv_files = sorted(set_dir.glob("CollectedData_*.csv"))
        if not csv_files:
            continue
        for relative, values in load_collected_data(csv_files[0]):
            name = Path(str(relative).replace("\\", "/")).name
            source = set_dir / name
            if not source.is_file():
                continue
            keypoints, visible = frame_to_keypoints(values, bodyparts)
            if visible == 0:
                continue
            with Image.open(source) as handle:
                width, height = handle.size
            frames.append({
                "session": set_dir.name,
                "name": name,
                "source": source,
                "width": width,
                "height": height,
                "keypoints": [round(v, 2) for v in keypoints],
                "num_keypoints": visible,
                "bbox": [round(v, 2) for v in bbox_from_flat(keypoints)],
            })
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", type=Path, required=True, help="DLC project directory")
    parser.add_argument("--out", type=Path, required=True, help="Dataset directory to create")
    parser.add_argument("--class-name", required=True, help="Single category name, e.g. koi")
    parser.add_argument("--split", default="8:1:1", help="train:val:test ratio, default 8:1:1")
    parser.add_argument("--seed", type=int, default=0, help="Shuffle seed")
    parser.add_argument("--flip", default="", help="Mirror pairs as bodypart name or index, e.g. 5-6,7-12")
    args = parser.parse_args()

    bodyparts, edges = read_bodyparts_and_skeleton(args.project / "config.yaml")
    frames = collect_frames(args.project, bodyparts, args.class_name)
    if not frames:
        raise SystemExit("no labelled frames found")

    random.Random(args.seed).shuffle(frames)
    total = len(frames)
    ratios = [int(part) for part in args.split.split(":")]
    if len(ratios) != 3 or sum(ratios) == 0:
        raise SystemExit("--split expects train:val:test, e.g. 8:1:1")
    denominator = sum(ratios)
    n_train = round(total * ratios[0] / denominator)
    n_val = round(total * ratios[1] / denominator)
    parts = {
        "train": frames[:n_train],
        "val": frames[n_train:n_train + n_val],
        "test": frames[n_train + n_val:],
    }

    out = args.out
    categories = [{"id": 1, "name": args.class_name, "supercategory": args.class_name,
                   "keypoints": list(bodyparts), "skeleton": []}]

    for split_name, items in parts.items():
        target = out / "images" / split_name
        target.mkdir(parents=True, exist_ok=True)
        images, annotations = [], []
        for image_id, item in enumerate(items, start=1):
            bare = f"{item['session']}_{item['name']}"
            link = target / bare
            if not link.exists():
                link.symlink_to(item["source"])
            # Carry the folder in file_name: the loader resolves names with folder parts
            # against the dataset root, independent of how the split's image folder is
            # configured.
            images.append({"id": image_id, "file_name": f"images/{split_name}/{bare}",
                           "width": item["width"], "height": item["height"]})
            annotations.append({
                "id": image_id,
                "image_id": image_id,
                "category_id": 1,
                "keypoints": item["keypoints"],
                "num_keypoints": item["num_keypoints"],
                "bbox": item["bbox"],
                "area": round(item["bbox"][2] * item["bbox"][3], 2),
                "iscrowd": 0,
            })
        payload = {"images": images, "annotations": annotations, "categories": categories}
        # The loader looks for COCO JSON at a fixed <dataset>/annotations/<split>.json,
        # same as the ChimpACT dataset, so the split value in dataset.yaml is only a hint.
        (out / "annotations").mkdir(parents=True, exist_ok=True)
        (out / "annotations" / f"{split_name}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

    index = {name: i for i, name in enumerate(bodyparts)}
    skeleton = [[index[a], index[b]] for a, b in edges]
    flip = parse_flip(bodyparts, args.flip)

    lines = [
        f"# DeepLabCut project converted to COCO; {len(bodyparts)} keypoints, split {args.split} (seed {args.seed}).",
        f"path: {out}",
        "train: train.json",
        "val: val.json",
        "test: test.json",
        "annotation_format: coco",
        "kpt_shape:",
        f"  - {len(bodyparts)}",
        "  - 3",
        "flip_idx:",
    ]
    lines += [f"  - {value}" for value in flip]
    lines += ["names:", f"  0: {args.class_name}", "keypoint_names:"]
    lines += [f"  - {name}" for name in bodyparts]
    lines.append("skeleton:")
    lines += [f"  - [{a}, {b}]" for a, b in skeleton] if skeleton else ["  - []"]
    (out / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"keypoints {len(bodyparts)}, skeleton edges {len(edges)}, flip pairs applied")
    print(f"train {len(parts['train'])}, val {len(parts['val'])}, test {len(parts['test'])}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
