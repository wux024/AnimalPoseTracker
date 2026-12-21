"""Project projectjobs responsibilities."""

from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import json
import os
import subprocess
import sys



class ProjectJobsMixin:
    def _update_and_save_config(self, name, model=False, pretrained=False):
        """Record what the training worker reads for this run.

        The name picks the run directory; a best.pt start means pruning the
        pretrained flag. (The old model/mode fields are gone: the model path
        is derived from the project structure now.)
        """
        if model:
            pretrained = False
        self.set_runtime_value("train.run.pretrained", pretrained)
        self.save_configs("runtime")

    def _execute_command(self, cmd):
        """Execute a command using subprocess."""
        self.process = subprocess.Popen(cmd, cwd=self._project_path)
        return self.process

    def train(self) -> None:
        """Train the model with AnimalPoseTracker's own PyTorch training worker."""
        from animalposetracker.project.model_context import unique_output_directory

        pretrained = self.get_runtime_value("train.run.pretrained")
        self._update_and_save_config("train", pretrained=pretrained)
        self._detect_pretrained()
        # The stage decides where its products live; there is no run name to configure.
        run_path = self._project_path / "engine" / "train"
        run_path.mkdir(parents=True, exist_ok=True)
        self.training_event_path = run_path / "training.jsonl"
        self._training_event_offset = (
            self.training_event_path.stat().st_size if self.training_event_path.is_file() else 0
        )
        stop_marker = self._project_path / ".animalposetracker_training_stop"
        if stop_marker.exists():
            stop_marker.unlink()
        cmd = [
            sys.executable,
            "-m",
            "animalposetracker.engine.commands.train",
            "--config",
            "project.yaml",
        ]
        self._execute_command(cmd)

    def request_training_stop(self) -> None:
        """Ask the custom training worker to save its state and stop safely."""
        if self.process is not None and self.process.poll() is None:
            (self._project_path / ".animalposetracker_training_stop").touch()

    def read_training_events(self) -> List[Dict[str, Any]]:
        """Read new JSON-lines status events from the active custom training worker."""
        if self.training_event_path is None or not self.training_event_path.is_file():
            return []
        events = []
        with self.training_event_path.open("rb") as stream:
            size = stream.seek(0, 2)
            if size < self._training_event_offset:
                self._training_event_offset = 0
            stream.seek(self._training_event_offset)
            for raw_line in stream:
                # A line without its terminator is a write in progress, not an event: the offset
                # stays put so the completed line is read on the next poll. Advancing past it
                # dropped that event for good, and the GUI polls once a second while the worker
                # is writing.
                if not raw_line.endswith(b"\n"):
                    break
                try:
                    event = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    # A complete but unparseable line is skipped, not re-read forever.
                    self._training_event_offset += len(raw_line)
                    continue
                self._training_event_offset += len(raw_line)
                events.append(event)
        return events

    def stop(self) -> None:
        """Stop the current process."""
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process = None

    def evaluate(self) -> None:
        """Evaluate a project checkpoint with AnimalPoseTracker's validator."""
        from animalposetracker.project.model_context import unique_output_directory

        weights_path = self._resolve_project_weights()
        # The validator reports through the same structured events the trainer emits, so point at
        # the file it will write before launching it -- otherwise nobody can read the results.
        run_path = self._project_path / "engine" / "val"
        run_path.mkdir(parents=True, exist_ok=True)
        self.training_event_path = run_path / "training.jsonl"
        self._training_event_offset = 0
        cmd = [
            sys.executable,
            "-m",
            "animalposetracker.engine.commands.train",
            "--config",
            "project.yaml",
            "--validate-only",
            "--weights",
            str(weights_path.resolve()),
            "--output-dir",
            str(run_path),
        ]
        self._execute_command(cmd)

    def predict(self, source: Union[str, Path] = None, split: str = None) -> Path:
        """Predict keypoints on images; writes engine/predict/coco.json plus drawings.

        Images and dataset splits belong to `predict`; the project videos belong to
        `pose2d`, which the offline chain drives on its own.
        """
        self.save_configs("runtime")
        cmd = [
            sys.executable,
            "-m",
            "animalposetracker.engine.commands.predict",
            "--config",
            "project.yaml",
        ]
        if source:
            values = list(source) if isinstance(source, (list, tuple)) else [source]
            cmd.extend(["--source", *[str(value) for value in values]])
        else:
            cmd.extend(["--split", str(split or "test")])
        self.prediction_output_dir = self._project_path / "engine" / "predict"
        self._execute_command(cmd)
        return self.prediction_output_dir

    def triangulate(
        self,
        predictions_by_camera: Dict[str, Any],
        cameras: Dict[str, Any],
        identity_map: Dict[str, Dict[Any, str]] = None,
        source_by_camera: Dict[str, str] = None,
        **options,
    ):
        """Triangulate synchronized tracked 2D prediction records from camera views."""
        from animalposetracker.analysis.pose3d.bridge import triangulate_multiview_predictions

        return triangulate_multiview_predictions(
            predictions_by_camera,
            cameras,
            identity_map=identity_map,
            source_by_camera=source_by_camera,
            **options,
        )

    def resume(self, resume_path: str) -> None:
        """Resume an AnimalPoseTracker training checkpoint."""
        if not resume_path:
            resume_path = str(self.project_path / "engine" / "train" / "weights" / "last.pt")
        checkpoint_path = Path(resume_path).expanduser()
        if not checkpoint_path.is_absolute():
            # A relative path is relative to the project, not to whatever directory the
            # caller happens to be in.
            checkpoint_path = self._project_path / checkpoint_path
        checkpoint_path = checkpoint_path.resolve()
        self._update_and_save_config("train", pretrained=False)
        self.training_event_path = checkpoint_path.parent.parent / "training.jsonl"
        self._training_event_offset = (
            self.training_event_path.stat().st_size if self.training_event_path.is_file() else 0
        )
        stop_marker = self._project_path / ".animalposetracker_training_stop"
        if stop_marker.exists():
            stop_marker.unlink()
        cmd = [
            sys.executable,
            "-m",
            "animalposetracker.engine.commands.train",
            "--config",
            "project.yaml",
            "--resume",
            str(resume_path),
        ]
        self._execute_command(cmd)

    def export(self, format: Optional[str] = None) -> None:
        """Export a project checkpoint to an explicitly selected deployment format."""
        # Same reason as predict: the export CLI reads the file, so persist the form's
        # format / opset / bits edits before it starts.
        self.save_configs("runtime")
        weights_path = self._resolve_project_weights()
        cmd = [
            sys.executable,
            "-m",
            "animalposetracker.engine.commands.export",
            "--config",
            "project.yaml",
            "--weights",
            str(weights_path),
            "--output-dir",
            "engine/export",
        ]
        if format is not None:
            cmd.extend(["--format", str(format)])
        self._execute_command(cmd)
