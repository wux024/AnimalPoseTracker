"""Render every filter state of the analysis projects.

A project carries one pair of switches (``common.filtered_2d`` / ``common.filtered_3d``),
so one run produces one of the four combinations. This walks all four, rewrites the pair
before each pass, runs the clips in parallel, and puts the pair back to ``false``/``false``
when it is done. Products land in their own directories, so nothing overwrites anything.

    python tools/render_all_states.py --projects <dir> [<dir> ...] [--workers 4]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

_STATES = ((False, False), (False, True), (True, False), (True, True))


def _cli() -> str:
    return str(Path(sys.executable).with_name("animalpose-cli"))


def _set_state(project: Path, filtered_2d: bool, filtered_3d: bool) -> None:
    path = project / "configs" / "analysis.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    common = data.setdefault("common", {})
    common["filtered_2d"] = filtered_2d
    common["filtered_3d"] = filtered_3d
    path.write_text(yaml.safe_dump(data, indent=2, sort_keys=False), encoding="utf-8")


def _clips(project: Path, filtered_2d: bool, filtered_3d: bool | None = None) -> list:
    analysis = project / "analysis"
    if filtered_3d is None:
        directory = analysis / "pose2d" / ("filtered" if filtered_2d else "unfiltered")
        return sorted({path.stem.rsplit("_", 1)[0] for path in directory.glob("*.csv")})
    state_2d = "filtered" if filtered_2d else "unfiltered"
    state_3d = "filtered" if filtered_3d else "unfiltered"
    directory = analysis / "pose3d" / f"2d-{state_2d}" / f"3d-{state_3d}"
    return sorted(path.stem for path in directory.glob("*.csv"))


def _run_clips(stage: str, project: Path, clips: list, workers: int) -> None:
    if not clips:
        print(f"    {stage}: no tables, skipped", flush=True)
        return
    command = [_cli(), stage, "--config", str(project)]

    def one(clip: str):
        return subprocess.run(command + ["--clips", clip]).returncode

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        failures = sum(1 for code in pool.map(one, clips) if code)
    print(f"    {stage}: {len(clips) - failures}/{len(clips)} clips ok", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--projects", nargs="+", required=True, help="project directories")
    parser.add_argument("--workers", type=int, default=4, help="parallel clips per stage")
    args = parser.parse_args(argv)

    os.environ.setdefault("LD_PRELOAD", "/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
    os.environ.setdefault(
        "__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
    )
    os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")

    for name in args.projects:
        project = Path(name).expanduser().resolve()
        if not (project / "project.yaml").is_file():
            print(f"{project}: not a project, skipped")
            continue
        print(f"=== {project.name}", flush=True)
        done_2d = set()
        for filtered_2d, filtered_3d in _STATES:
            _set_state(project, filtered_2d, filtered_3d)
            label = f"2d-{'filtered' if filtered_2d else 'unfiltered'}/3d-{'filtered' if filtered_3d else 'unfiltered'}"
            if filtered_2d not in done_2d:
                # The 2D overlay depends on the 2D state alone; one pass per state is enough.
                done_2d.add(filtered_2d)
                print(f"  {label}: render-2d", flush=True)
                _run_clips("render-2d", project, _clips(project, filtered_2d), args.workers)
            print(f"  {label}: render-3d + combined", flush=True)
            clips = _clips(project, filtered_2d, filtered_3d)
            _run_clips("render-3d", project, clips, args.workers)
            _run_clips("render-combined", project, clips, args.workers)
        _set_state(project, False, False)
        print(f"=== {project.name} done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
