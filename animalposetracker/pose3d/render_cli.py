"""``animalpose-cli render-2d / render-3d / render-combined``.

Anipose splits visualisation into separate commands (``label_2d``, ``label_3d``,
``label_combined``) rather than a flag on triangulation. The same split here: each command
reads the 3D table and writes one kind of video, so a re-render never re-triangulates.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _project_dir(config: str) -> Path:
    path = Path(config).expanduser().resolve()
    return path.parent.parent if path.name == "runtime.yaml" else path


def _build_parser(kind: str) -> argparse.ArgumentParser:
    labels = {"2d": "2D overlay", "3d": "3D view", "combined": "2D and 3D side by side"}
    parser = argparse.ArgumentParser(
        prog=f"animalpose-cli render-{kind}",
        description=f"Render the {labels.get(kind, kind)} from the 3D table.",
    )
    parser.add_argument("--config", default="configs/runtime.yaml",
                        help="project directory or its configs/runtime.yaml")
    parser.add_argument("--poses", help="3D table (default: results/pose3d/poses3d.csv)")
    parser.add_argument("--input-filter", choices=("raw", "filtered"), default="raw",
                        help="read the raw tables or the smoothed ones")
    parser.add_argument("--clips", nargs="+",
                        help="only these recordings, e.g. --clips hand_0 hand_1")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--width", type=int, default=960, help="3D view width")
    parser.add_argument("--height", type=int, default=720, help="3D view height")
    parser.add_argument("--max-width", type=int, default=640,
                        help="width of each camera tile in the overlay")
    parser.add_argument("--images", action="store_true", help="also keep one JPEG per frame")
    parser.add_argument("--zoom", type=float, default=0.85,
                        help="viewport scale: smaller frames the subject larger (default 0.85)")
    parser.add_argument("--plot", help="also write a trajectory plot to this PNG")
    parser.add_argument("--revolve", action="store_true",
                        help="revolve the 3D view instead of keeping the calibrated angle")
    parser.add_argument("--view-camera", default="camA")
    parser.add_argument("--azimuth", type=float, default=0.0)
    parser.add_argument("--elevation", type=float, default=0.0)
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
    """Every 3D table under results/pose3d, skipping the derived ones."""
    root = project / "results" / "pose3d"
    if not root.is_dir():
        return []
    states = ("-2d-unfiltered", "-2d-filtered", "-3d-filtered")
    tables = []
    for table in sorted(root.glob("*.csv")):
        if table.stem.endswith("-angles"):
            continue
        if not any(table.stem.endswith(state) for state in states):
            continue
        tables.append(table)
    return tables


def run(kind: str, argv=None) -> int:
    args = _build_parser(kind).parse_args(list(argv) if argv is not None else None)
    from types import SimpleNamespace

    from .export import _render_videos, load_poses

    project = _project_dir(args.config)

    if kind == "2d":
        # 2D visualisation reads the pose2d tables and replays their source videos; the 3D
        # table is not involved, which is the whole point of the split.
        from .render import load_skeleton, render_2d

        skeleton = load_skeleton(project)
        wanted_state = "-2d-filtered" if args.input_filter == "filtered" else "-2d-unfiltered"
        tables_2d = sorted((project / "results" / "pose2d").glob(f"*{wanted_state}.csv"))
        if getattr(args, "clips", None):
            wanted = {str(clip) for clip in args.clips}
            tables_2d = [table for table in tables_2d
                         if table.stem[: -len(wanted_state)].rsplit("_", 1)[0] in wanted]
        if not tables_2d:
            print(f"no 2D tables under {project / 'results' / 'pose2d'}; run pose2d first")
            return 1
        video_dir = project / "results" / "pose2d" / "videos"
        for table in tables_2d:
            target = render_2d(table, video_dir, skeleton, args.max_width)
            print(f"wrote {target}")
        return 0

    if kind == "combined":
        # Stack what the two earlier stages already wrote: the 2D pass drew the keypoints
        # onto the camera video, the 3D pass rendered the space view. Combining should not
        # re-render either of them.
        pose2d_videos = project / "results" / "pose2d" / "videos"
        pose3d_videos = project / "results" / "pose3d" / "videos"
        state = "2d-filtered" if args.input_filter == "filtered" else "2d-unfiltered"
        from .angles_cli import _clip_of

        clips = [_clip_of(table.stem)
                 for table in _tables(project) if table.stem.endswith(f"-{state}")]
        if getattr(args, "clips", None):
            wanted = {str(clip) for clip in args.clips}
            clips = [clip for clip in clips if clip in wanted]
        if not clips:
            print(f"no 3D tables under {project / 'results' / 'pose3d'}; run pose3d first")
            return 1
        for clip in clips:
            state = "2d-filtered" if args.input_filter == "filtered" else "2d-unfiltered"
            left = pose2d_videos / f"{clip}_camA-{state}.mp4"
            right = pose3d_videos / f"{clip}-{state}.mp4"
            if not left.is_file() or not right.is_file():
                print(f"skip {clip}: needs {left.name} and {right.name}; "
                      "run pose2d --render-2d and pose3d --render-3d first")
                continue
            target = pose3d_videos / f"{clip}-{state}-combined.mp4"
            frames = _combine_videos(left, right, target)
            print(f"wrote {target} ({frames} frames)")
        return 0

    tables = [Path(args.poses).expanduser()] if args.poses else _tables(project)
    if getattr(args, "clips", None):
        wanted = {str(clip) for clip in args.clips}
        tables = [table for table in tables
                  if table.stem in wanted or table.stem.rsplit("-", 1)[0] in wanted]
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
            video=video_kind, filtered=args.input_filter == "filtered", images=args.images, fps=args.fps,
            stride=args.stride, layout="horizontal", max_width=args.max_width,
            width=args.width, height=args.height, revolve=args.revolve,
            calibration=None, views=[], view_camera=args.view_camera,
            azimuth=args.azimuth, elevation=args.elevation, zoom=args.zoom,
        )
        written = _render_videos(payload, project, render_args, stem=table.stem)
        for path, frames in written:
            print(f"wrote {path} ({frames} frames)")
        if args.plot:
            from .export import write_plot

            write_plot(payload, Path(args.plot))
            print(f"wrote {args.plot}")
    return 0


__all__ = ["run"]
