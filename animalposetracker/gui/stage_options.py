"""Right-click option sheets for the pipeline buttons.

Each button stands for one stage; the sheet only lists that stage's own flags, so a user
who needs something other than the defaults opens it, changes one field, and runs.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
)


# name, kind, default, label
STAGE_OPTIONS = {
    "calibrate": [
        ("force", "bool", False, "overwrite an existing cameras.yaml"),
    ],
    "pose2d": [
        ("clips", "text", "", "only these clips, space separated"),
        ("conf", "float", None, "score threshold"),
        ("iou", "float", None, "NMS IoU threshold"),
        ("image-size", "int", None, "square input size"),
        ("video-batch", "int", None, "frames per forward pass (blank: project default 8)"),
        ("device", "text", "", "inference device"),
        ("render-2d", "bool", False, "also draw the 2D video"),
        ("filter-2d", "bool", False, "smooth the 2D tables afterwards"),
    ],
    "pose3d": [
        ("association", "text", "", "index or epipolar"),
        ("max-sampson", "float", None, "epipolar threshold in pixels"),
        ("min-views", "int", None, "minimum contributing views"),
        ("check-sync", "bool", False, "refuse a frame offset mismatch"),
        ("filtered", "bool", False, "triangulate the smoothed 2D tables"),
        ("filter-3d", "bool", False, "smooth the 3D tables afterwards"),
    ],
    "render": [
        ("which", "text", "3d", "2d, 3d, combined or all"),
        ("filtered", "bool", False, "read the smoothed tables"),
        ("fps", "float", None, "output frame rate"),
        ("stride", "int", None, "keep one frame in N"),
    ],
    "pipeline": [
        ("clips", "text", "", "only these clips"),
        ("filter-2d", "bool", False, "run filter-2d in the chain"),
        ("filter-3d", "bool", False, "run filter-3d in the chain"),
        ("no-vis", "bool", False, "skip the videos"),
    ],
}


class StageOptionsDialog(QDialog):
    """A form for one stage; ``arguments()`` returns the flags to append."""

    def __init__(self, stage: str, parent=None):
        super().__init__(parent)
        self.stage = stage
        self.setWindowTitle(f"{stage} options")
        self._editors = {}
        layout = QVBoxLayout(self)
        form = QFormLayout()
        for name, kind, default, label in STAGE_OPTIONS.get(stage, []):
            editor = self._make_editor(kind, default)
            self._editors[name] = (kind, editor, default)
            form.addRow(name.replace("-", " ").title(), editor)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _make_editor(self, kind, default):
        if kind == "bool":
            editor = QCheckBox()
            editor.setChecked(bool(default))
            return editor
        if kind == "int":
            editor = QSpinBox()
            editor.setRange(0, 100000)
            editor.setSpecialValueText("")
            editor.setValue(int(default) if default is not None else 0)
            return editor
        if kind == "float":
            editor = QDoubleSpinBox()
            editor.setDecimals(4)
            editor.setRange(0.0, 100000.0)
            editor.setSpecialValueText("")
            editor.setValue(float(default) if default is not None else 0.0)
            return editor
        editor = QLineEdit()
        editor.setText(str(default or ""))
        return editor

    def arguments(self) -> list:
        """Only the fields the user actually set become flags."""
        flags = []
        for name, (kind, editor, default) in self._editors.items():
            if kind == "bool":
                if editor.isChecked():
                    flags.append(f"--{name}")
                continue
            if kind in ("int", "float"):
                value = editor.value()
                if not value:
                    continue
                flags.extend([f"--{name}", f"{value:g}"])
                continue
            text = editor.text().strip()
            if not text:
                continue
            if name == "clips":
                flags.extend(["--clips", *text.split()])
            elif name == "which":
                continue  # Handled by the caller when assembling the render subcommand
            else:
                flags.extend([f"--{name}", text])
        return flags

    def render_choice(self) -> str:
        editor = self._editors.get("which")
        if not editor:
            return "3d"
        return (editor[1].text() or "3d").strip()
