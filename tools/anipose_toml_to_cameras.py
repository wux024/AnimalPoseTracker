"""Convert an Anipose ``calibration.toml`` into the tracker's ``cameras.yaml``.

Two things differ beyond the file format:

* Anipose stores rotation as a Rodrigues vector; the rig expects a 3x3 matrix.
* Anipose writes OpenCV distortion as ``(k1, k2, p1, p2)``; the rig's ``brown``
  model reads ``(k1, p1, p2, k2[, k3])``.

Example:

    python tools/anipose_toml_to_cameras.py \
        --toml /root/wux024/datasets/KoiPose/reference/cameras.toml \
        --out /root/wux024/projects/KoiPose-user-AnimalRTPose-s-20261202/configs/cameras.yaml \
        --image-size 1280x1024 --names camA,camB,camC
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path
from typing import List

import cv2
import numpy as np
import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--toml", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-size", required=True, help="WIDTHxHEIGHT of the calibration frames")
    parser.add_argument("--names", default="", help="Comma-separated camera names, default cam0,cam1,...")
    parser.add_argument("--world-unit", default="mm", choices=("mm", "cm", "m"))
    args = parser.parse_args()

    payload = tomllib.loads(args.toml.read_text(encoding="utf-8"))
    blocks = sorted(k for k in payload if k.startswith("cam_"))
    if not blocks:
        raise SystemExit(f"{args.toml} has no cam_* blocks")

    width, height = (int(v) for v in args.image_size.lower().split("x"))
    names = [n.strip() for n in args.names.split(",") if n.strip()]
    if names and len(names) != len(blocks):
        raise SystemExit(f"--names has {len(names)} entries but the file has {len(blocks)} cameras")

    cameras = {}
    for index, block in enumerate(blocks):
        entry = payload[block]
        intrinsic = np.asarray(entry["matrix"], dtype=np.float64).reshape(3, 3)
        rotation_vector = np.asarray(entry["rotation"], dtype=np.float64).reshape(3, 1)
        rotation, _ = cv2.Rodrigues(rotation_vector)
        translation = np.asarray(entry["translation"], dtype=np.float64).reshape(3)

        coefficients = [float(v) for v in entry.get("distortions") or []]
        if len(coefficients) >= 4:
            # OpenCV order (k1, k2, p1, p2) -> rig order (k1, p1, p2, k2)
            k1, k2, p1, p2 = coefficients[:4]
            model, ordered = "brown", [k1, p1, p2, k2]
        else:
            model, ordered = "none", []

        name = names[index] if names else f"cam{index}"
        cameras[name] = {
            "intrinsic": intrinsic.tolist(),
            "rotation": rotation.tolist(),
            "translation": translation.tolist(),
            "image_size": [width, height],
            "distortion": {"model": model, "coefficients": ordered},
        }

    document = {
        "world_unit": args.world_unit,
        "cameras": cameras,
        "sync": {"mode": "unknown", "offsets": {}},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "# Converted from Anipose calibration.toml (rotation rvec -> matrix, distortion reordered).\n"
        + yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    print(f"cameras {len(cameras)}: {', '.join(cameras)}")
    print(f"image_size {width}x{height}, world_unit {args.world_unit}")
    for name, block in cameras.items():
        flat = [value for row in block["intrinsic"] for value in row]
        print(f"  {name}: fx={flat[0]:.2f} cx={flat[2]:.2f} cy={flat[5]:.2f} t={block['translation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
