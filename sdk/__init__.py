"""Lightweight offline UI privacy region detection & redaction SDK (ONNX Runtime)."""

from .detector import Detection, UIPrivacyDetector, redact_image

__all__ = ["Detection", "UIPrivacyDetector", "redact_image"]
