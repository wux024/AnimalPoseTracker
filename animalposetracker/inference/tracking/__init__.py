"""Standalone animal detection and pose tracking algorithms."""

from animalposetracker.inference.tracking.algorithms import (
    BoTSORT,
    ByteTrack,
    DeepOCSORT,
    FastTracker,
    OCSORT,
    TrackTrack,
    create_tracker,
)
from animalposetracker.inference.tracking.base import BaseTracker
from animalposetracker.inference.tracking.config import ALGORITHMS, TrackerConfig
from animalposetracker.inference.tracking.types import DetectionInput, DetectionSequence, PoseDetection, TrackedDetection

__all__ = [
    "ALGORITHMS",
    "BaseTracker",
    "TrackerConfig",
    "PoseDetection",
    "TrackedDetection",
    "DetectionInput",
    "DetectionSequence",
    "ByteTrack",
    "BoTSORT",
    "OCSORT",
    "DeepOCSORT",
    "FastTracker",
    "TrackTrack",
    "create_tracker",
]
