"""Input path resolution shared by the ``predict`` and ``pose2d`` command lines.

Both commands accept the same source spellings -- a single file, a directory, a glob, or
a text file listing paths -- and differ only in which suffixes they keep: ``predict``
wants images, ``pose2d`` wants videos.  This resolution used to live inside
``pose2d/cli.py`` and ``predict`` imported it from there, which made one entry point
depend on a private helper of the other.  It lives here so neither has to know about the
other.
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Any, Dict, List, Optional

VIDEO_SUFFIXES = {
    ".asf", ".avi", ".gif", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg",
    ".mpg", ".ts", ".wmv", ".webm",
}

IMAGE_SUFFIXES = {
    ".bmp", ".dib", ".jpeg", ".jpg", ".jfif", ".png", ".tif", ".tiff", ".webp",
}


def resolve_input_path(
    value: str,
    project_dir: Path,
    dataset: Optional[Dict[str, Any]] = None,
) -> Path:
    """Resolve one source spelling against the project and the dataset root.

    Absolute paths win outright.  A relative path is tried against the current
    directory, then the dataset root, then the project, in that order, so both
    ``hand_0_camA.mp4`` and ``sources/videos/hand_0_camA.mp4`` keep working.
    """
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path.resolve()
    if path.exists():
        return path.resolve()
    data_root_value = str((dataset or {}).get("path") or "")
    if data_root_value:
        data_root = Path(data_root_value).expanduser()
        if not data_root.is_absolute():
            data_root = project_dir / data_root
        candidate = data_root / path
        if candidate.exists():
            return candidate.resolve()
    return (project_dir / path).resolve()


def collect_sources(
    source: Any,
    project_dir: Path,
    dataset: Optional[Dict[str, Any]],
    suffixes,
) -> List[Path]:
    """Every file the source names whose suffix is in ``suffixes``.

    A directory is walked recursively; a ``.txt`` file is read as a list of paths, one
    per line, ``#`` starting a comment; a wildcard is expanded.  Anything else has to
    exist as a file.  Names that match nothing raise, because a silent empty run is
    harder to notice than an error.
    """
    values = source if isinstance(source, (list, tuple)) else [source]
    found: List[Path] = []
    for value in values:
        raw = str(value).strip()
        path = resolve_input_path(raw, project_dir, dataset)
        candidates = []
        if any(token in raw for token in ("*", "?", "[")):
            pattern = raw if Path(raw).is_absolute() else str(project_dir / raw)
            candidates = [Path(item).resolve() for item in sorted(glob.glob(pattern, recursive=True))]
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                item = line.strip()
                if item and not item.startswith("#"):
                    candidates.append(resolve_input_path(item, path.parent, dataset))
        elif path.exists():
            candidates = [path]
        if not candidates:
            raise FileNotFoundError(f"Prediction source does not exist or is unsupported: {raw}")
        for item in candidates:
            children = sorted(item.rglob("*")) if item.is_dir() else [item]
            for child in children:
                if child.is_file() and child.suffix.lower() in suffixes:
                    found.append(child.resolve())
    return found
