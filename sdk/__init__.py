"""Lightweight offline UI privacy region detection & redaction SDK (ONNX Runtime)."""

from .detector import (
    DEFAULT_CLASS_THRESHOLDS,
    Detection,
    UIPrivacyDetector,
    merge_horizontal_tab_strips,
    redact_image,
)

__all__ = [
    "DEFAULT_CLASS_THRESHOLDS",
    "Detection",
    "UIPrivacyDetector",
    "merge_horizontal_tab_strips",
    "redact_image",
]
