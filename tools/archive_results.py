"""Gather the older experiment products under one classified folder.

Everything here already lives somewhere under ``/root/wux024``; the point is to give the
scattered results one index. Each category becomes a symlink to the directory it really
lives in, so nothing is copied, moved, or renamed -- the archive costs no space and the
old paths keep working. ``INDEX.md`` records what each category is, how big it is and how
many files it holds.

    python tools/archive_results.py --root /root/wux024 --out /root/wux024/archive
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
        "ChimpACT 评估：RESULTS.md 指标表、pose_vis 关键点可视化、test 指标、speed 测速、"
        "tracking_eval 跟踪评估、tracking_vis 跟踪可视化",
    ),
    "02-benchmark-runs": (
        "results_bench",
        "九个数据集的训练/评估结果，一组一个 .log 加目录",
    ),
    "03-benchmark-vis": (
        "results_bench_vis",
        "上面那批实验的可视化图",
    ),
    "04-benchmark-csv": (
        "results_bench_dlc_csv",
        "benchmark 的 CSV 指标与日志（DLC 格式对照）",
    ),
    "05-reid": (
        "results_reid_test",
        "ReID 测试：predictions.json、tracked_predictions.json、videos",
    ),
    "06-training-runs": (
        "runs",
        "零散训练 run：batch_probe、chimpact_yolo26n_1000、hand_det、koi_det",
    ),
    "07-weights": (
        "weights",
        "RTPose 五个尺度的权重与 pretrained 目录",
    ),
    "08-logs": (
        "logs",
        "各次训练/构建的日志（含 aptv2_yaml_backup）",
    ),
    "09-label-viz": (
        "label_viz",
        "标注可视化按日期分目录",
    ),
    "10-vis-check": (
        "vis_check",
        "渲染抽检图：HandPose / KoiPose 各几张",
    ),
    "11-val-prec": (
        "val_prec",
        "精度验证输出（按模型规模分目录）",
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
    parser.add_argument("--root", default="/root/wux024")
    parser.add_argument("--out", default="/root/wux024/archive")
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    lines = [
        "# 历史实验结果索引",
        "",
        f"生成时间：{datetime.now():%Y-%m-%d %H:%M}",
        "",
        "本目录全部是符号链接，指向原位置，不占额外空间，原路径照常可用。",
        "",
        "| 分类 | 说明 | 体积 | 文件数 | 原位置 |",
        "|---|---|---|---|---|",
    ]

    for name, (relative, description) in CATEGORIES.items():
        source = root / relative
        if not source.exists():
            lines.append(f"| {name} | {description} | 缺失 | - | `{relative}` |")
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
