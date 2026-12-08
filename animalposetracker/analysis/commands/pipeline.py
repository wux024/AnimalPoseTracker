"""``animalpose-cli pipeline``: run the offline chain over every recording.

Anipose's ``run_all`` walks its sessions and calls each stage in turn. This does the same
with the project's own convention: clips are found under ``sources/videos``, each stage
picks up whatever the previous one wrote, and products are named after the clip.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _pipeline_settings(project: Path) -> dict:
    """The pipeline scope as the resolver sees it: defaults, types and project overrides."""
    from animalposetracker.config.resolver import resolve_scopes

    resolved = resolve_scopes(project, ("pipeline",))
    return dict(resolved.nested_for("pipeline"))


def run(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="animalpose-cli pipeline",
        description=(
            "Run pose2d, the optional filters, pose3d, angles and the renders in order. "
            "The filters follow the pipeline section of analysis.yaml; --no-vis skips the videos."
        ),
    )
    parser.add_argument("--config", default="project.yaml",
                        help="project directory or its project.yaml")
    parser.add_argument("--clips", nargs="+",
                        help="only these recordings, e.g. --clips hand_0 hand_1")
    parser.add_argument("--weights", help="pose weights (default: engine/train/weights/best.pt)")
    parser.add_argument("--detector-weights",
                        help="YOLO detector for a two-stage model; omit for a one-stage model")
    parser.add_argument("--no-vis", action="store_true", help="skip render-2d and render-3d")
    args = parser.parse_args(list(argv) if argv is not None else None)
    from animalposetracker.project.gate import require_analysis

    if not require_analysis(args.config, "pipeline"):
        return 1

    from animalposetracker.config.resolver import project_dir_from

    config_path = Path(args.config).expanduser().resolve()
    project = project_dir_from(config_path)
    settings = _pipeline_settings(project)
    clips = list(args.clips) if args.clips else []
    steps = []

    def stage_args(extra=()):
        values = ["--config", str(config_path), *extra]
        if clips:
            values += ["--clips", *clips]
        return values

    from animalposetracker.analysis.commands.pose2d import run as pose2d_run

    print("pose2d")
    extra = []
    if args.weights:
        extra += ["--weights", args.weights]
    if args.detector_weights:
        extra += ["--detector-weights", args.detector_weights]
    if pose2d_run(stage_args(extra)):
        print("pose2d failed")
        return 1
    steps.append("pose2d")

    # pose2d and pose3d produce the smoothed tables themselves when common.filtered_2d /
    # filtered_3d ask for them, so the pipeline never schedules a filter pass of its own.
    from animalposetracker.analysis.commands.pose3d import run as pose3d_run

    print("pose3d")
    if pose3d_run(stage_args()):
        print("pose3d failed")
        return 1
    steps.append("pose3d")

    if settings.get("angles", True):
        from animalposetracker.analysis.pose3d.angles_cli import run as angles_run

        print("angles")
        if angles_run(stage_args()):
            print("angles failed")
            return 1
        steps.append("angles")

    if not args.no_vis:
        from animalposetracker.analysis.commands.render import run as render_run

        for kind in ("2d", "3d"):
            print(f"render-{kind}")
            if render_run(kind, stage_args()):
                print(f"render-{kind} failed")
                return 1
            steps.append(f"render-{kind}")

    print(f"pipeline done: {' -> '.join(steps) if steps else 'nothing to do'}")
    return 0


__all__ = ["run"]
