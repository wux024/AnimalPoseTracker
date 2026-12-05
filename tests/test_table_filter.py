"""``filter-2d`` / ``filter-3d``: the table rewrite must keep the table's contract.

The smoothing itself is scipy's; what these tests pin is the framing around it -- one
trajectory at a time, placeholder rows untouched, gaps restored, six decimals written.
"""

import csv
import tempfile
import unittest
from pathlib import Path

from animalposetracker.postprocessing.table_filter import filter_table

FIELDS = [
    "source", "frame", "instance",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "score",
    "kp0_x", "kp0_y", "kp0_conf",
]


def _write_table(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows)


def _read_table(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return [row for row in reader]


def _row(frame, instance, value, source="clip.avi"):
    return [source, frame, instance, 1, 1, 10, 10, 0.9, value, value, 0.8]


class TableFilterTests(unittest.TestCase):
    def test_tracks_are_smoothed_separately(self):
        rows = [_row(frame, 0, 10.0 + frame) for frame in range(8)]
        rows += [_row(frame, 1, 50.0 + frame) for frame in range(8)]
        rows[3][8] = 999.0  # a spike, in track 0 only

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "clip-2d-unfiltered.csv"
            target = Path(temporary) / "clip-2d-filtered.csv"
            _write_table(source, rows)
            written = filter_table(source, target, method="savgol", window=5, polyorder=2)
            output = _read_table(target)

        self.assertEqual(written, 16)
        self.assertEqual(len(output), 16)
        # Track 1 is a straight ramp, which a quadratic fit reproduces exactly.
        for frame in range(8):
            self.assertEqual(float(output[8 + frame][8]), 50.0 + frame)
        # The spike is gone from track 0 and did not leak into track 1.
        self.assertLess(float(output[3][8]), 999.0)

    def test_placeholder_rows_are_written_back_untouched(self):
        rows = [_row(frame, 0, 10.0) for frame in range(6)]
        rows.insert(3, ["clip.avi", 3, -1, "", "", "", "", "", "", "", ""])

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "clip-2d-unfiltered.csv"
            target = Path(temporary) / "clip-2d-filtered.csv"
            _write_table(source, rows)
            filter_table(source, target, method="median", window=5)
            output = _read_table(target)

        self.assertEqual(output[3], ["clip.avi", "3", "-1", "", "", "", "", "", "", "", ""])
        self.assertEqual(len(output), 7)

    def test_gaps_stay_empty_but_do_not_break_the_neighbours(self):
        rows = [_row(frame, 0, 10.0) for frame in range(6)]
        rows[2][8] = ""  # one missing measurement

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "clip-2d-unfiltered.csv"
            target = Path(temporary) / "clip-2d-filtered.csv"
            _write_table(source, rows)
            filter_table(source, target, method="savgol", window=5, polyorder=2)
            output = _read_table(target)

        self.assertEqual(output[2][8], "")
        self.assertEqual(float(output[0][8]), 10.0)
        self.assertEqual(float(output[5][8]), 10.0)

    def test_values_are_written_with_six_decimals(self):
        rows = [_row(frame, 0, 1.0 / 3.0) for frame in range(5)]

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "clip-2d-unfiltered.csv"
            target = Path(temporary) / "clip-2d-filtered.csv"
            _write_table(source, rows)
            filter_table(source, target, method="savgol", window=5, polyorder=2)
            output = _read_table(target)

        self.assertEqual(output[0][8], "0.333333")


class FilterSchedulingTests(unittest.TestCase):
    """Tables are independent: three cameras means three tasks, run together."""

    def test_one_table_never_starts_a_pool(self):
        from animalposetracker.analysis.commands.filter import _worker_count

        with tempfile.TemporaryDirectory() as temporary:
            single = Path(temporary) / "a.csv"
            single.write_text("x" * 5000, encoding="utf-8")
            self.assertEqual(_worker_count(0, [single]), 1)

    def test_every_table_gets_a_worker_even_when_the_tables_are_small(self):
        import os

        from animalposetracker.analysis.commands.filter import _worker_count

        with tempfile.TemporaryDirectory() as temporary:
            files = []
            for index in range(3):
                path = Path(temporary) / f"{index}.csv"
                path.write_text("x" * 1000, encoding="utf-8")
                files.append(path)
            self.assertEqual(_worker_count(0, files), min(3, os.cpu_count() or 1))

    def test_an_explicit_count_is_honoured_and_capped_by_the_table_count(self):
        from animalposetracker.analysis.commands.filter import _worker_count

        with tempfile.TemporaryDirectory() as temporary:
            files = []
            for index in range(3):
                path = Path(temporary) / f"{index}.csv"
                path.write_text("x", encoding="utf-8")
                files.append(path)
            self.assertEqual(_worker_count(8, files), 3)
            self.assertEqual(_worker_count(2, files), 2)
            self.assertEqual(_worker_count(1, files), 1)


class FilterDestinationTests(unittest.TestCase):
    def test_the_filtered_copy_sits_beside_the_table(self):
        from animalposetracker.analysis.commands.filter import _destination

        project = Path("/tmp/project")
        source = Path("/tmp/hand_0_camA.csv")
        self.assertEqual(
            _destination("2d", project, source),
            project / "analysis" / "pose2d" / "filtered" / "hand_0_camA.csv",
        )
        self.assertEqual(
            _destination("3d", project, source),
            project / "analysis" / "pose3d" / "2d-unfiltered" / "3d-filtered" / "hand_0_camA.csv",
        )

    def test_an_explicit_input_that_does_not_follow_the_name_stays_readable(self):
        from animalposetracker.analysis.commands.filter import _destination

        self.assertEqual(
            _destination("2d", Path("/tmp/project"), Path("/tmp/loose.csv")),
            Path("/tmp/project/analysis/pose2d/filtered/loose.csv"),
        )


if __name__ == "__main__":
    unittest.main()
