"""``animalpose-cli render-2d / render-3d / render-combined``.

Anipose splits visualisation into separate commands (``label_2d``, ``label_3d``,
``label_combined``) rather than a flag on triangulation. The same split here: each command
reads the 3D table and writes one kind of video, so a re-render never re-triangulates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm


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


def _combine_videos(overlay_paths, space_path: Path, output_path: Path) -> int:
    """Stack the camera row above the 3D view in one frame.

    Every camera video of the clip goes side by side across the top and the 3D view sits
    below them, so a frame and its reconstruction are readable together. Tiles are
    normalised to one row height and the 3D view is scaled to the row width when it is
    wider; a narrower 3D view stays centred instead of being magnified.
    """
    import cv2
    import numpy as np

    top = [cv2.VideoCapture(str(path)) for path in overlay_paths]
    bottom = cv2.VideoCapture(str(space_path))
    if not top or not all(capture.isOpened() for capture in top) or not bottom.isOpened():
        for capture in top:
            capture.release()
        bottom.release()
        raise RuntimeError("cannot open the videos to combine")
    heights = [int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) for capture in top]
    widths = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) for capture in top]
    row_height = max(1, min(height for height in heights))
    tile_widths = [max(1, round(width * row_height / max(1, height)))
                   for width, height in zip(widths, heights)]
    row_width = sum(tile_widths)
    bottom_width = max(1, int(bottom.get(cv2.CAP_PROP_FRAME_WIDTH)))
    bottom_height = int(bottom.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(top[0].get(cv2.CAP_PROP_FPS) or 30.0)
    if bottom_width > row_width:
        scale = row_width / bottom_width
        bottom_height = max(1, round(bottom_height * scale))
        bottom_width = row_width
    canvas_height = row_height + bottom_height
    offset = max(0, (row_width - bottom_width) // 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (row_width, canvas_height))
    frames = 0
    total_frames = min(int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) for capture in top)
    bar = tqdm(total=total_frames or None, desc=f"combine {output_path.stem}",
               unit="frame", dynamic_ncols=True)
    while True:
        reads = [capture.read() for capture in top]
        ok_bottom, frame_bottom = bottom.read()
        if not ok_bottom or not all(ok for ok, _frame in reads):
            break
        bar.update(1)
        canvas = np.zeros((canvas_height, row_width, 3), dtype=np.uint8)
        left = 0
        for (_ok, frame), tile_width in zip(reads, tile_widths):
            if frame.shape[1] != tile_width or frame.shape[0] != row_height:
                frame = cv2.resize(frame, (tile_width, row_height))
            canvas[:row_height, left:left + tile_width] = frame
            left += tile_width
        if bottom_width == row_width and frame_bottom.shape[1] != row_width:
            frame_bottom = cv2.resize(frame_bottom, (row_width, bottom_height))
        canvas[row_height:, offset:offset + frame_bottom.shape[1]] = frame_bottom
        writer.write(canvas)
        frames += 1
    bar.close()
    for capture in top:
        capture.release()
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
    from animalposetracker.analysis.scope_defaults import analysis_state, scope_value

    args = _build_parser(kind, argv).parse_args(list(argv) if argv is not None else None)
    # The two states are project-wide, so every render reads them instead of offering
    # flags that could disagree with the rest of the chain.
    args.filtered, args.filtered_3d = analysis_state(argv)
    if not args.revolve:
        args.revolve = bool(scope_value(argv, "render", "revolve", False))
    from animalposetracker.project.gate import require_analysis

    if not require_analysis(args.config, "render"):
        return 1

    from types import SimpleNamespace

    from animalposetracker.analysis.pose3d.export import _render_videos, load_poses

    project = _project_dir(args.config)

    if kind == "2d":
        # 2D visualisation reads the pose2d tables and replays their source videos; the 3D
        # table is not involved, which is the whole point of the split.
        from animalposetracker.analysis.pose3d.angles_cli import _clip_of
        from animalposetracker.rendering.video2d import load_skeleton, render_2d

        skeleton = load_skeleton(project)
        from animalposetracker.analysis.layout import pose2d_dir

        # The 2D state is a directory, not a filename suffix, so the tables for the
        # requested state sit one level down from analysis/pose2d.
        video_dir = pose2d_dir(project, bool(args.filtered)) / "videos"
        tables_2d = sorted(pose2d_dir(project, bool(args.filtered)).glob("*.csv"))
        if getattr(args, "clips", None):
            wanted = {str(clip) for clip in args.clips}
            tables_2d = [table for table in tables_2d
                         if _clip_of(table.stem).rsplit("_", 1)[0] in wanted]
        if not tables_2d:
            print(f"no 2D tables under {pose2d_dir(project, bool(args.filtered))}; run pose2d first")
            return 1
        for table in tables_2d:
            target = render_2d(table, video_dir, skeleton, args.max_width)
            print(f"wrote {target}")
        return 0

    if kind == "combined":
        # The state pair the project selects is the only pair this stage touches: every
        # camera video of the clip across the top, its 3D view below.
        from animalposetracker.analysis.layout import pose2d_dir, pose3d_dir, table_paths

        wanted = None
        if getattr(args, "clips", None):
            wanted = {str(clip) for clip in args.clips}
        filtered_2d = bool(args.filtered)
        filtered_3d = bool(args.filtered_3d)
        pose2d_videos = pose2d_dir(project, filtered_2d) / "videos"
        pose3d_videos = pose3d_dir(project, filtered_2d, filtered_3d) / "videos"
        wrote = 0
        for table in table_paths(project, "pose3d", filtered_2d, filtered_3d):
            clip = table.stem
            if wanted is not None and clip not in wanted:
                continue
            right = pose3d_videos / f"{clip}.mp4"
            cameras = sorted(pose2d_videos.glob(f"{clip}_*.mp4"))
            if not right.is_file() or not cameras:
                continue
            target = pose3d_videos / f"{clip}-combined.mp4"
            frames = _combine_videos(cameras, right, target)
            print(f"wrote {target} ({frames} frames, {len(cameras)} cameras)")
            wrote += 1
        if not wrote:
            print(f"nothing to combine in {pose3d_dir(project, filtered_2d, filtered_3d)}; "
                  "run render-2d and render-3d first")
            return 1
        return 0

    from animalposetracker.analysis.layout import pose3d_dir, table_paths

    entries = [((bool(args.filtered), bool(args.filtered_3d)), table)
               for table in table_paths(project, "pose3d", bool(args.filtered), bool(args.filtered_3d))]
    if getattr(args, "clips", None):
        from animalposetracker.analysis.pose3d.angles_cli import _clip_of

        wanted = {str(clip) for clip in args.clips}
        entries = [(state, table) for state, table in entries if _clip_of(table.stem) in wanted]
    if not entries:
        print(f"no 3D tables under {project / 'analysis' / 'pose3d'}; run pose3d first")
        return 1

    video_kind = "space"
    for state, table in entries:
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
        # The video belongs beside the table it was drawn from, so a raw and a filtered
        # triangulation never overwrite each other's render.
        written = _render_videos(
            payload, project, render_args, stem=table.stem,
            video_dir=pose3d_dir(project, *state) / "videos",
        )
        for path, frames in written:
            print(f"wrote {path} ({frames} frames)")
        if args.plot:
            from animalposetracker.analysis.pose3d.export import write_plot

            write_plot(payload, Path(args.plot))
            print(f"wrote {args.plot}")
    return 0


__all__ = ["run"]
