"""Pretrained checkpoint acquisition and project weight resolution."""

import os
import tempfile
from html.parser import HTMLParser
from pathlib import Path
import yaml

class _GoogleDriveConfirmationParser(HTMLParser):
    """Read the hidden confirmation form Google Drive shows for larger files."""

    def __init__(self):
        super().__init__()
        self.forms = []
        self._current_form = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "form":
            self._current_form = {
                "action": attributes.get("action"),
                "params": {},
            }
            self.forms.append(self._current_form)
        elif tag == "input" and self._current_form is not None:
            name = attributes.get("name")
            if name:
                self._current_form["params"][name] = attributes.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self._current_form = None

def _download_google_drive_checkpoint(url, destination) -> None:
    """Download a shared Google Drive checkpoint, including its virus-scan confirmation step."""
    import requests

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    response = None
    temporary = None
    try:
        response = session.get(url, stream=True, timeout=30)
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", "").lower():
            parser = _GoogleDriveConfirmationParser()
            parser.feed(response.text)
            response.close()
            form = next(
                (
                    candidate for candidate in parser.forms
                    if candidate.get("action") and candidate.get("params")
                ),
                None,
            )
            if form is None:
                raise RuntimeError(
                    "Google Drive returned an HTML confirmation page without a download form"
                )
            response = session.get(
                form["action"],
                params=form["params"],
                stream=True,
                timeout=60,
            )
            response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", "").lower():
            raise RuntimeError("Google Drive returned a confirmation page instead of checkpoint data")

        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".download",
            dir=destination.parent,
        )
        os.close(file_descriptor)
        temporary = Path(temporary_name)
        chunks = (chunk for chunk in response.iter_content(chunk_size=1024 * 1024) if chunk)
        first_chunk = next(chunks, b"")
        if not first_chunk.startswith(b"PK\x03\x04"):
            raise RuntimeError("Google Drive response is not a PyTorch ZIP checkpoint")
        with temporary.open("wb") as stream:
            stream.write(first_chunk)
            for chunk in chunks:
                stream.write(chunk)
        os.replace(temporary, destination)
    finally:
        if response is not None:
            response.close()
        session.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)

from pathlib import Path
import os
import tempfile

from animalposetracker.cfg import MODEL_YAML_PATHS


class ProjectWeightsMixin:
    def _detect_pretrained(self):
        """
        Detects if a pre-trained model is available for the current project.
        If so, it updates the "pretrain" parameter in the "other" config.
        """
        pretrained = self.get_runtime_value("train.run.pretrained")
        if not pretrained:
            return

        pretrain_path = self._project_path / "pretrained"
        model_type = self.project_config.get("model_type")
        model_scale = self.project_config.get("model_scale")

        if model_type in ["AnimalRTPose", "AnimalViTPose"]:
            weights_name = f"{model_type}-{model_scale}.pt"
        elif model_type in ["YOLOv8-Pose", "YOLO11-Pose"]:
            weights_name = f"{model_type}{model_scale}-pose.pt"
        elif model_type in ["YOLOv8-Pose-P6"]:
            weights_name = f"{model_type}{model_scale}-pose.pt"
        elif model_type in ["YOLOv12-Pose"]:
            weights_name = f"yolov12{model_scale}.pt"
        else:
            raise ValueError(f"Invalid model name {model_type}")

        weights_name = weights_name.lower()
        weights_path = pretrain_path / weights_name
        if model_type == "AnimalViTPose" and not weights_path.exists():
            # The training profile resolves the scale-specific MAE backbone checkpoint.
            # Do not turn pretrained off just because there is no bundled full-model file.
            return
        if not weights_path.exists():
            pretrained_urls = self.model_config.get("pretrained_urls") or {}
            if not pretrained_urls:
                # Existing projects may have copied their model yaml before checkpoint
                # URLs were colocated with the model definition. Fall back to the current
                # built-in model yaml without rewriting the user's project config.
                default_model_path = MODEL_YAML_PATHS.get(model_type)
                if default_model_path is not None and Path(default_model_path).is_file():
                    with Path(default_model_path).open("r", encoding="utf-8") as stream:
                        pretrained_urls = (yaml.safe_load(stream) or {}).get("pretrained_urls", {})
            url = pretrained_urls.get(str(model_scale).lower())
            if url is None:
                self.set_runtime_value("train.run.pretrained", False)
                self.save_configs("runtime")
                return
            try:
                self._download_pretrained_checkpoint(url, weights_path)
                print(f"Downloaded pre-trained weights to {weights_path}")
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to download AnimalRTPose-{model_scale} pretrained weights from {url}: {exc}"
                ) from exc

        self.set_runtime_value("train.run.pretrained", str(weights_path))
        self.save_configs("runtime")

    @property
    def weights_dir(self) -> Path:
        """Where checkpoints live: ``engine/train/weights`` inside the project."""
        return self._project_path / "engine" / "train" / "weights"

    @property
    def weights_selection_file(self) -> Path:
        """The GUI's pick, kept next to the checkpoints instead of in the configuration.

        A path in ``engine.yaml`` outlives its meaning the moment the project moves to another
        machine; a one-line file under the weights directory moves with them.
        """
        return self._project_path / "engine" / "weights" / "selected.txt"

    def select_weights(self, path) -> None:
        """Record the checkpoint the GUI picked (accepts an absolute path or one under the project)."""
        target = self.weights_selection_file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(path), encoding="utf-8")

    def _resolve_project_weights(self) -> Path:
        """The checkpoint this project should evaluate, predict or export with."""
        selection = self.weights_selection_file
        if selection.is_file():
            text = selection.read_text(encoding="utf-8").strip()
            if text:
                chosen = Path(text).expanduser()
                if not chosen.is_absolute():
                    chosen = self._project_path / chosen
                if chosen.suffix.lower() != ".pt":
                    raise ValueError(
                        "Native project evaluation, prediction and export require a .pt checkpoint"
                    )
                if chosen.is_file():
                    return chosen.resolve()

        for name in ("best.pt", "last.pt"):
            candidate = self.weights_dir / name
            if candidate.is_file():
                return candidate.resolve()
        checkpoints = sorted(self.weights_dir.glob("*.pt")) if self.weights_dir.is_dir() else []
        if len(checkpoints) == 1:
            return checkpoints[0].resolve()
        raise FileNotFoundError(
            f"No checkpoint to use: {self.weights_selection_file} is empty and {best} does not exist"
        )

    def _resolve_project_prediction_model(self):
        """Resolve a native checkpoint or an exported model artifact for project prediction."""
        selection = self.weights_selection_file
        value = selection.read_text(encoding="utf-8").strip() if selection.is_file() else ""
        if value.startswith(("http://", "grpc://")):
            return value
        if not value:
            return self._resolve_project_weights()
        model_path = Path(value).expanduser()
        if not model_path.is_absolute():
            model_path = self._project_path / model_path
        model_path = model_path.resolve()
        if model_path.is_dir():
            return model_path
        if model_path.suffix.lower() in {"", ".yaml", ".yml"}:
            return self._resolve_project_weights()
        if not model_path.exists():
            raise FileNotFoundError(f"Configured prediction model does not exist: {model_path}")
        return model_path
