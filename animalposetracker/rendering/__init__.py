"""Frame and video rendering: what the results look like, not what they mean.

``frame`` draws one frame's marks (boxes, labels, skeleton, keypoints), ``video2d`` replays
a pose table over its source video, and ``space`` draws a 3D view. Everything here takes
records and returns pixels; nothing imports ``build`` or ``analysis``.
"""

from animalposetracker.rendering.frame import (
    INFERENCE_STYLE,
    PREDICTION_STYLE,
    RenderStyle,
    draw_instance,
    pixel_box,
)

__all__ = [
    "INFERENCE_STYLE",
    "PREDICTION_STYLE",
    "RenderStyle",
    "draw_instance",
    "pixel_box",
]
