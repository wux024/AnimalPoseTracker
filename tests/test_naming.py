"""Every product name must record the filter state the stage consumed.

These are the rules that broke once (`<clip>.csv` written by two different inputs), so they
are pinned here rather than rediscovered by rerunning a real project.
"""

from pathlib import Path

from animalposetracker.analysis.pose3d.angles_cli import _clip_of
from animalposetracker.analysis.pose3d.angles_cli import _tables as angle_tables
from animalposetracker.analysis.commands.render import _tables as render_tables
from animalposetracker.analysis.commands.filter import _default_targets
from animalposetracker.analysis.commands.pose2d import _split_session_camera


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def test_pose2d_splits_clip_and_camera():
    assert _split_session_camera("hand_0_camA") == ("hand_0", "camA")
    assert _split_session_camera("koipose3_camC") == ("koipose3", "camC")
    assert _split_session_camera("clip") == ("clip", "camera")


def test_filter_2d_reads_only_unfiltered(tmp_path):
    _touch(tmp_path / "analysis" / "pose2d" / "unfiltered" / "hand_0_camA.csv")
    _touch(tmp_path / "analysis" / "pose2d" / "filtered" / "hand_0_camA.csv")
    pairs = _default_targets("2d", tmp_path)
    assert [source.name for source, _ in pairs] == ["hand_0_camA.csv"]
    assert pairs[0][1].parent.name == "filtered"


def test_filter_3d_covers_both_2d_states(tmp_path):
    for state in ("unfiltered", "filtered"):
        _touch(tmp_path / "analysis" / "pose3d" / f"2d-{state}" / "3d-unfiltered" / "hand_0.csv")
    sources = [source for source, _ in _default_targets("3d", tmp_path)]
    assert [path.parent.parent.name for path in sources] == ["2d-unfiltered", "2d-filtered"]
    assert all(dest.parent.name == "3d-filtered" for _, dest in _default_targets("3d", tmp_path))


def test_angles_covers_every_state(tmp_path):
    for two_d in ("unfiltered", "filtered"):
        for three_d in ("unfiltered", "filtered"):
            _touch(tmp_path / "analysis" / "pose3d" / f"2d-{two_d}" / f"3d-{three_d}" / "hand_0.csv")
    states = sorted(state for state, _ in angle_tables(tmp_path))
    assert states == [(False, False), (False, True), (True, False), (True, True)]


def test_clip_of_is_the_stem_now():
    assert _clip_of("hand_0") == "hand_0"
    assert _clip_of("koipose3") == "koipose3"
    assert _clip_of("hand_0") == "hand_0"


def test_render_reads_only_pose3d_tables(tmp_path):
    _touch(tmp_path / "analysis" / "pose3d" / "2d-unfiltered" / "3d-unfiltered" / "hand_0.csv")
    _touch(tmp_path / "analysis" / "pose3d" / "angles" / "2d-unfiltered" / "3d-unfiltered" / "hand_0.csv")
    pairs = render_tables(tmp_path)
    assert [table.name for _, table in pairs] == ["hand_0.csv"]
    assert pairs[0][0] == (False, False)
