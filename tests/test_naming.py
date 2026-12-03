"""Every product name must record the filter state the stage consumed.

These are the rules that broke once (`<clip>.csv` written by two different inputs), so they
are pinned here rather than rediscovered by rerunning a real project.
"""

from pathlib import Path

from animalposetracker.pose3d.angles_cli import _clip_of
from animalposetracker.pose3d.angles_cli import _tables as angle_tables
from animalposetracker.pose3d.render_cli import _tables as render_tables
from animalposetracker.postprocessing.filter_cli import _default_targets
from animalposetracker.prediction.cli import _split_session_camera


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def test_pose2d_splits_clip_and_camera():
    assert _split_session_camera("hand_0_camA") == ("hand_0", "camA")
    assert _split_session_camera("koipose3_camC") == ("koipose3", "camC")
    assert _split_session_camera("clip") == ("clip", "camera")


def test_filter_2d_reads_only_unfiltered(tmp_path):
    _touch(tmp_path / "results" / "pose2d" / "hand_0_camA-2d-unfiltered.csv")
    _touch(tmp_path / "results" / "pose2d" / "hand_0_camA-2d-filtered.csv")
    names = [path.name for path in _default_targets("2d", tmp_path)]
    assert names == ["hand_0_camA-2d-unfiltered.csv"]


def test_filter_3d_covers_both_2d_states(tmp_path):
    root = tmp_path / "results" / "pose3d"
    _touch(root / "hand_0-2d-unfiltered.csv")
    _touch(root / "hand_0-2d-filtered.csv")
    _touch(root / "hand_0-2d-unfiltered-3d-filtered.csv")
    names = [path.name for path in _default_targets("3d", tmp_path)]
    assert names == ["hand_0-2d-filtered.csv", "hand_0-2d-unfiltered.csv"]


def test_angles_skip_angles_tables(tmp_path):
    root = tmp_path / "results" / "pose3d"
    _touch(root / "hand_0-2d-unfiltered.csv")
    _touch(root / "hand_0-2d-filtered.csv")
    _touch(root / "hand_0-2d-filtered-3d-filtered.csv")
    _touch(root / "hand_0-2d-unfiltered-angles.csv")
    names = sorted(path.name for path in angle_tables(tmp_path))
    assert names == [
        "hand_0-2d-filtered-3d-filtered.csv",
        "hand_0-2d-filtered.csv",
        "hand_0-2d-unfiltered.csv",
    ]


def test_clip_of_strips_every_state():
    assert _clip_of("hand_0-2d-unfiltered") == "hand_0"
    assert _clip_of("hand_0-2d-filtered") == "hand_0"
    assert _clip_of("hand_0-2d-filtered-3d-filtered") == "hand_0"
    assert _clip_of("hand_0") == "hand_0"


def test_render_tables_ignore_angles(tmp_path):
    root = tmp_path / "results" / "pose3d"
    _touch(root / "hand_0-2d-unfiltered.csv")
    _touch(root / "hand_0-2d-unfiltered-angles.csv")
    names = [path.name for path in render_tables(tmp_path)]
    assert names == ["hand_0-2d-unfiltered.csv"]
