"""``animalpose-cli render-2d / render-3d / render-combined``.

Anipose splits visualisation into separate commands (``label_2d``, ``label_3d``,
``label_combined``) rather than a flag on triangulation. The same split here: each command
reads the 3D table and writes one kind of video, so a re-render never re-triangulates.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _project_dir(config: str) -> Path:
    from animalposetracker.config.resolver import project_dir_from

    return project_dir_from(config)


def _build_parser(kind: str, argv=None) -> argparse.ArgumentParser:
    labels = {"2d": "2D overlay", "3d": "3D view", "combined": "2D and 3D side by side"}
    parser = argparse.ArgumentParser(
        prog=f"animalpose-cli render-{kind}",
        description=f"Render the {labels.get(kind, kind)} from the 3D table.",
    )
    from animalposetracker.analysis.scope_defaults import scope_value

    def configured(key, fallback):
        return scope_value(argv, "render", key, fallback)

    parser.add_argument("--config", default="project.yaml",
                        help="project directory or its project.yaml")
    parser.add_argument("--filtered", action="store_true",
                        help="read the smoothed tables instead of the raw ones")
    parser.add_argument("--clips", nargs="+",
                        help="only these recordings, e.g. --clips hand_0 hand_1")
    parser.add_argument("--fps", type=float, default=configured("fps", 30.0))
    parser.add_argument("--stride", type=int, default=configured("stride", 1))
    parser.add_argument("--width", type=int, default=configured("width", 960), help="3D view width")
    parser.add_argument("--height", type=int, default=configured("height", 720), help="3D view height")
    parser.add_argument("--max-width", type=int, default=configured("max_width", 640),
                        help="width of each camera tile in the overlay")
    parser.add_argument("--zoom", type=float, default=configured("zoom", 0.85),
                        help="viewport scale: smaller frames the subject larger (default 0.85)")
    parser.add_argument("--plot", help="also write a trajectory plot to this PNG")
    parser.add_argument("--revolve", action="store_true",
                        help="revolve the 3D view instead of keeping the calibrated angle")
    parser.add_argument("--view-camera", default="camA")
    parser.add_argument("--azimuth", type=float, default=configured("azimuth", 0.0))
    parser.add_argument("--elevation", type=float, default=configured("elevation", 0.0))
    return parser


def _combine_videos(overlay_path: Path, space_path: Path, output_path: Path) -> int:
    """Stack the 2D camera row above the 3D view in one frame.

    Anipose's ``label_combined`` lays it out this way: cameras side by side across the top,
    the 3D view below them, so a frame and its reconstruction are readable together.
    """
    import cv2
    import numpy as np

    top = cv2.VideoCapture(str(overlay_path))
    bottom = cv2.VideoCapture(str(space_path))
    if not (top.isOpened() and bottom.isOpened()):
        raise RuntimeError("cannot open the two videos to combine")
    top_width = int(top.get(cv2.CAP_PROP_FRAME_WIDTH))
    top_height = int(top.get(cv2.CAP_PROP_FRAME_HEIGHT))
    bottom_width = max(1, int(bottom.get(cv2.CAP_PROP_FRAME_WIDTH)))
    bottom_height = int(bottom.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(top.get(cv2.CAP_PROP_FPS) or 30.0)
    # Keep the 3D view at its own size and centre it: stretching it to the tile row's width
    # would magnify a small skeleton into a mostly empty frame.
    if bottom_width > top_width:
        scale = top_width / bottom_width
        bottom_height = max(1, round(bottom_height * scale))
        bottom_width = top_width
    canvas_height = top_height + bottom_height
    offset = max(0, (top_width - bottom_width) // 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (top_width, canvas_height))
    frames = 0
    while True:
        ok_top, frame_top = top.read()
        ok_bottom, frame_bottom = bottom.read()
        if not (ok_top and ok_bottom):
            break
        if bottom_width == top_width and frame_bottom.shape[1] != top_width:
            frame_bottom = cv2.resize(frame_bottom, (top_width, bottom_height))
        canvas = np.zeros((canvas_height, top_width, 3), dtype=np.uint8)
        canvas[:top_height] = frame_top
        canvas[top_height:, offset:offset + frame_bottom.shape[1]] = frame_bottom
        writer.write(canvas)
        frames += 1
    top.release()
    bottom.release()
    writer.release()
    return frames


def _tables(project: Path) -> list:
    """``(state, table)`` for every 3D table, one entry per filtering state."""
    from animalposetracker.analysis.layout import pose3d_states, table_paths

    return [((f2d, f3d), table)
            for f2d, f3d in pose3d_states()
            for table in table_paths(project, "pose3d", f2d, f3d)]


def run(kind: str, argv=None) -> int:
    args = _build_parser(kind, argv).parse_args(list(argv) if argv is not None else None)
    if not args.filtered:
        args.filtered = bool(scope_value(argv, "render", "filtered", False))
    if not args.revolve:
        args.revolve = bool(scope_value(argv, "render", "revolve", False))
    from animalposetracker.project.gate import require_analysis

    if not require_analysis(args.config, "render"):
        return 1

    from types import SimpleNamespace

    from animalposetracker.analysis.export import _render_videos, load_poses

    project = _project_dir(args.config)

    if kind == "2d":
        # 2D visualisation reads the pose2d tables and replays their source videos; the 3D
        # table is not involved, which is the whole point of the split.
        from animalposetracker.analysis.angles_cli import _clip_of
        from animalposetracker.rendering.video2d import load_skeleton, render_2d

        skeleton = load_skeleton(project)
        # The 2D state lives in the filename, so render-2d draws every table it finds.
        tables_2d = sorted((project / "analysis" / "pose2d").glob("*.csv"))
        if getattr(args, "clips", None):
            wanted = {str(clip) for clip in args.clips}
            tables_2d = [table for table in tables_2d
                         if _clip_of(table.stem).rsplit("_", 1)[0] in wanted]
        if not tables_2d:
            print(f"no 2D tables under {project / 'results' / 'pose2d'}; run pose2d first")
            return 1
        from animalposetracker.analysis.layout import pose2d_dir

        video_dir = pose2d_dir(project, bool(args.filtered)) / "videos"
        for table in tables_2d:
            target = render_2d(table, video_dir, skeleton, args.max_width)
            print(f"wrote {target}")
        return 0

    if kind == "combined":
        # Stack what the two earlier stages already wrote: the 2D pass drew the keypoints
        # onto the camera video, the 3D pass rendered the space view. Combining should not
        # re-render either of them.
        from animalposetracker.analysis.layout import pose2d_dir, pose3d_dir

        pair = (bool(args.filtered), False)
        pose2d_videos = pose2d_dir(project, pair[0]) / "videos"
        pose3d_videos = pose3d_dir(project, *pair) / "videos"

        clips = [table.stem for current, table in _tables(project) if current == pair]
        if getattr(args, "clips", None):
            wanted = {str(clip) for clip in args.clips}
            clips = [clip for clip in clips if clip in wanted]
        if not clips:
            print(f"no 3D tables in {pose3d_dir(project, *pair)}; run pose3d first")
            return 1
        for clip in clips:
            left = pose2d_videos / f"{clip}_camA.mp4"
            right = pose3d_videos / f"{clip}.mp4"
            if not left.is_file() or not right.is_file():
                print(f"skip {clip}: needs {left.name} and {right.name}; "
                      "run pose2d --render-2d and pose3d --render-3d first")
                continue
            target = pose3d_videos / f"{clip}-combined.mp4"
            frames = _combine_videos(left, right, target)
            print(f"wrote {target} ({frames} frames)")
        return 0

    tables = _tables(project)
    if getattr(args, "clips", None):
        from animalposetracker.analysis.angles_cli import _clip_of

        wanted = {str(clip) for clip in args.clips}
        tables = [table for table in tables if _clip_of(table.stem) in wanted]
    if not tables:
        print(f"no 3D tables under {project / 'results' / 'pose3d'}; run pose3d first")
        return 1

    video_kind = "space"
    for table in tables:
        if not table.is_file():
            print(f"skip missing {table}")
            continue
        payload = load_poses(table)
        render_args = SimpleNamespace(
            video=video_kind, filtered=bool(args.filtered), fps=args.fps,
            stride=args.stride,
            width=args.width, height=args.height, revolve=args.revolve,
            calibration=None, views=[], view_camera=args.view_camera,
            azimuth=args.azimuth, elevation=args.elevation, zoom=args.zoom,
        )
        written = _render_videos(payload, project, render_args, stem=table.stem)
        for path, frames in written:
            print(f"wrote {path} ({frames} frames)")
        if args.plot:
            from animalposetracker.analysis.export import write_plot

            write_plot(payload, Path(args.plot))
            print(f"wrote {args.plot}")
    return 0


__all__ = ["run"]
