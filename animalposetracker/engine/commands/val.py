"""`val` — validate a checkpoint by forwarding to the training worker's validate-only mode."""

import argparse
from typing import Sequence


def run(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="animalpose-cli val",
        description="Validate a pose checkpoint on the configured validation split.",
        epilog=(
            "Validation accepts the same config override options as `train`, including "
            "--batch-size, --image-size, --num-workers, --device, "
            "--validation-confidence, --validation-iou, and --max-detections."
        ),
    )
    parser.add_argument("--config", default="project.yaml")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--split",
        default="val",
        choices=("train", "val", "test"),
        help="Dataset split to evaluate (default: val).",
    )
    values, overrides = parser.parse_known_args(list(argv))

    from animalposetracker.engine.commands.train import run

    forwarded = [
        "--validate-only", "--config", values.config, "--weights", values.weights,
        "--split", values.split,
    ]
    if values.output_dir:
        forwarded.extend(("--output-dir", values.output_dir))
    forwarded.extend(overrides)
    return int(run(forwarded) or 0)


