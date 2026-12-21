# Contributing to AnimalPoseTracker

Bug reports, dataset descriptors, model profiles, documentation fixes, and code contributions are welcome.

## Ways to contribute

- **Report a bug**: include the command, the relevant configuration files, and the full traceback so the issue can be reproduced.
- **Add a dataset descriptor**: add a YAML file under `animalposetracker/cfg/datasets/` defining keypoints, skeleton, OKS sigmas, and split directories.
- **Add a model profile**: add a backbone or head module registered in `animalposetracker/engine/nn/registry.py`.
- **Improve documentation**: keep CLI flags, config keys, and output paths synchronized with the code.
- **Submit code**: implement a tracker, export target, metric, or analysis stage.

## Development setup

```bash
git clone https://github.com/wux024/AnimalPoseTracker.git
cd AnimalPoseTracker
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[training,gui]"
```

For export, inference, visualization, or 3D acceleration, install the matching extra (such as `.[export]`, `.[export-openvino]`, or `.[pose3d-numba]`). See the full extras table in [Installing AnimalPoseTracker](docs/installation.md).

## Running tests

Install `pytest` if it is not already in your environment, then run:

```bash
pip install pytest
python -m pytest -q
```

The test suite is organized by package (see the table in the [developer guide](docs/development/index.md)). Add or update the corresponding test module alongside your change (for example, `tests/test_cli.py` for CLI changes or `tests/test_pose3d_*.py` for 3D changes).

## Documentation

The site source files are under `docs/` (with `README.md` as the landing page) and are built with Jupyter Book:

```bash
pip install -r requirements-docs.txt
jupyter-book build .
```

`_config.yml` sets `only_build_toc_files: true`:

- A page must be listed in `_toc.yml` to be built.
- A `_toc.yml` entry pointing to a missing file fails the build.

Create the Markdown file before adding its entry to `_toc.yml`. Relative links resolve from the directory containing the source file, so update incoming links after moving a page.

## Pull requests

1. Branch from `main`.
2. Keep each pull request focused on a single topic.
3. Add or update tests and run the relevant test modules.
4. Update the affected documentation in the same pull request when behavior changes.
5. State the command, dataset, and result you verified.

## Reporting issues

Include:

- The `animalpose-cli` command or GUI action.
- `configs/engine.yaml` and (if present) `configs/analysis.yaml` with local paths redacted if needed.
- The traceback or console output around the failure.
- Your PyTorch environment: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

## Code style

Follow the conventions in the repository: English comments, docstrings, and messages; type annotations on public functions; concise docstrings describing return values; and comments explaining non-obvious design constraints. Match surrounding formatting (no auto-formatter is enforced).
