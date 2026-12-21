"""Gather the older experiment products under one classified folder.

Everything here already lives somewhere under ``--root``; the point is to give the
scattered results one index. Each category becomes a symlink to the directory it really
lives in, so nothing is copied, moved, or renamed -- the archive costs no space and the
old paths keep working. ``INDEX.md`` records what each category is, how big it is and how
many files it holds.

    python tools/archive_results.py --root /path/to/results --out /path/to/archive
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

#: category -> (source relative to --root, one-line description)
CATEGORIES = {
    "01-chimpact-eval": (
        "results",
        "ChimpACT evaluation: RESULTS.md tables, pose_vis keypoint renders, test metrics, "
        "speed timings, tracking_eval / tracking_vis outputs",
    ),
    "02-benchmark-runs": (
        "results_bench",
        "training/evaluation runs of the datasets: one .log plus one directory per run",
    ),
    "03-benchmark-vis": (
        "results_bench_vis",
        "visualization images of the benchmark runs above",
    ),
    "04-benchmark-csv": (
        "results_bench_dlc_csv",
        "benchmark CSV predictions and logs (DeepLabCut-format comparison)",
    ),
    "05-reid": (
        "results_reid_test",
        "ReID tests: predictions.json, tracked_predictions.json, videos",
    ),
    "06-training-runs": (
        "runs",
        "ad-hoc training runs: batch_probe, chimpact_yolo26n_1000, hand_det, koi_det",
    ),
    "07-weights": (
        "weights",
        "RTPose weights for the five scales and the pretrained directory",
    ),
    "08-logs": (
        "logs",
        "training / build logs (including aptv2_yaml_backup)",
    ),
    "09-label-viz": (
        "label_viz",
        "label visualizations, one directory per date",
    ),
    "10-vis-check": (
        "vis_check",
        "render spot checks: a few HandPose / KoiPose frames",
    ),
    "11-val-prec": (
        "val_prec",
        "precision validation outputs, one directory per model scale",
    ),
}

#: Loose files at the root that belong to a category but are not a directory.
LOOSE_FILES = {
    "05-reid": ["reid_render.mp4", "reid_render2.mp4", "reid_render3.mp4",
                "reid_dinov2.mp4", "bt_noreid.mp4"],
}


def _size(path: Path) -> str:
    total = 0
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
    elif path.is_file():
        total = path.stat().st_size
    for unit in ("B", "K", "M", "G"):
        if total < 1024 or unit == "G":
            return f"{total:.0f}{unit}" if unit == "B" else f"{total:.1f}{unit}"
        total /= 1024
    return f"{total:.1f}G"


def _count(path: Path) -> int:
    if path.is_dir():
        return sum(1 for item in path.rglob("*") if item.is_file())
    return 1 if path.is_file() else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="directory holding the historical results")
    parser.add_argument("--out", required=True, help="directory where the index and symlinks go")
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Historical experiment results index",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "Every entry is a symlink to the original location; nothing is copied or moved.",
        "",
        "| Category | Description | Size | Files | Original location |",
        "|---|---|---|---|---|",
    ]

    for name, (relative, description) in CATEGORIES.items():
        source = root / relative
        if not source.exists():
            lines.append(f"| {name} | {description} | missing | - | `{relative}` |")
            continue
        link = out / name
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(source, link)
        lines.append(
            f"| {name} | {description} | {_size(source)} | {_count(source)} | `{relative}` |"
        )
        for extra in LOOSE_FILES.get(name, []):
            piece = root / extra
            if piece.is_file():
                os.symlink(piece, out / extra)

    (out / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
