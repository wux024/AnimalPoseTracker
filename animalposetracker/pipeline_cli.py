"""``animalpose-cli pipeline``: run the offline chain in order.

Anipose's ``run_all`` strings its steps together and skips the optional ones by config.
The same here, with one addition: ``--no-vis`` skips the two videos, because rendering is
far slower than the geometry and often not wanted while iterating.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _project_dir(config: str) -> Path:
    path = Path(config).expanduser().resolve()
    return path.parent.parent if path.name == "runtime.yaml" else path


def _pipeline_settings(project: Path) -> dict:
    import yaml

    path = project / "configs" / "runtime.yaml"
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = data.get("pipeline")
    return section if isinstance(section, dict) else {}


def run(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="animalpose-cli pipeline",
        description=(
            "Run pose2d, filter-2d, pose3d, filter-3d, angles and the renders in order. "
            "The filters and the renders are skipped when their switches are off."
        ),
    )
    parser.add_argument("--config", required=True,
                        help="project directory or its configs/runtime.yaml")
    parser.add_argument("--weights", help="2D pose weights (default: results/train/weights/best.pt)")
    parser.add_argument("--detector-weights", help="detector weights, required by two-stage models")
    parser.add_argument("--source", action="append", default=[],
                        help="camera=video to predict on (repeatable); omit to reuse existing 2D tables")
    parser.add_argument("--no-vis", action="store_true",
                        help="skip render-2d and render-3d")
    args = parser.parse_args(list(argv) if argv is not None else None)

    project = _project_dir(args.config)
    config_path = project / "configs" / "runtime.yaml"
    settings = _pipeline_settings(project)
    weights = Path(args.weights).expanduser() if args.weights else (
        project / "results" / "train" / "weights" / "best.pt"
    )

    steps = []

    if args.source:
        from animalposetracker.prediction.cli import run as pose2d_run

        for item in args.source:
            camera, _, source = str(item).partition("=")
            if not camera or not source:
                print(f"--source must look like camera=video, got {item!r}")
                return 1
            print(f"pose2d {camera}")
            code = pose2d_run([
                "--config", str(config_path), "--weights", str(weights),
                *(["--detector-weights", args.detector_weights] if args.detector_weights else []),
                "--source", source, "--project", "results/pose2d", "--name", camera,
            ])
            if code:
                print(f"pose2d failed for {camera}")
                return code
        steps.append("pose2d")

    if settings.get("filter_2d"):
        from animalposetracker.postprocessing.filter_cli import run as filter_run

        print("filter-2d")
        if filter_run("2d", ["--config", str(config_path)]):
            print("filter-2d failed")
            return 1
        steps.append("filter-2d")

    print("pose3d")
    from animalposetracker.pose3d.cli import run as pose3d_run

    if pose3d_run(["--config", str(config_path)]):
        print("pose3d failed")
        return 1
    steps.append("pose3d")

    if settings.get("filter_3d"):
        from animalposetracker.postprocessing.filter_cli import run as filter_run

        print("filter-3d")
        if filter_run("3d", ["--config", str(config_path)]):
            print("filter-3d failed")
            return 1
        steps.append("filter-3d")

    if settings.get("angles", True):
        from animalposetracker.pose3d.angles_cli import run as angles_run

        print("angles")
        if angles_run(["--config", str(config_path)]):
            print("angles failed")
            return 1
        steps.append("angles")

    if not args.no_vis:
        from animalposetracker.pose3d.render_cli import run as render_run

        for kind in ("2d", "3d"):
            print(f"render-{kind}")
            if render_run(kind, ["--config", str(config_path)]):
                print(f"render-{kind} failed")
                return 1
            steps.append(f"render-{kind}")

    print(f"pipeline done: {' -> '.join(steps) if steps else 'nothing to do'}")
    return 0


__all__ = ["run"]
