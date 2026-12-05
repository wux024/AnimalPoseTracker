"""The analysis-side gate.

A project is either a model project or a model-plus-analysis project; ``project.yaml`` says
which through ``analysis``. The analysis stages exist only in the second kind, so every one
of them asks here first -- before touching a table, a calibration file or a video, and
before printing a progress line that would suggest the work has started.
"""

from __future__ import annotations

__all__ = ["analysis_enabled", "require_analysis"]


def _read_flag(config_arg) -> bool:
    from animalposetracker.config.resolver import project_dir_from, read_project_yaml

    project_dir = project_dir_from(config_arg)
    data = read_project_yaml(project_dir, "project.yaml")
    return bool(data.get("analysis", False))


def analysis_enabled(config_arg) -> bool:
    """True when the project carries the analysis side; False when it cannot be read."""
    try:
        return _read_flag(config_arg)
    except (OSError, ValueError):
        return False


def require_analysis(config_arg, stage: str = "this stage") -> bool:
    """Whether ``stage`` may run; prints the reason when it may not.

    The caller turns a False into a non-zero exit code, which keeps every CLI consistent
    without raising through argparse.
    """
    try:
        if _read_flag(config_arg):
            return True
    except (OSError, ValueError) as error:
        print(f"{stage} cannot run: {error}")
        return False

    from animalposetracker.config.resolver import project_dir_from

    project_dir = project_dir_from(config_arg)
    print(
        f"{stage} needs the analysis side, and {project_dir / 'project.yaml'} does not have "
        "it (analysis: false). Rebuild the project with `animalpose-cli create --analysis`."
    )
    return False
