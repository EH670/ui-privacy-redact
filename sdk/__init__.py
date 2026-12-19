"""Lightweight offline UI privacy region detection & redaction SDK (ONNX Runtime)."""

from .clipboard import ClipboardBackend, create_default_clipboard
from .detector import (
    DEFAULT_CLASS_THRESHOLDS,
    Detection,
    UIPrivacyDetector,
    merge_horizontal_tab_strips,
    redact_image,
)
from .watch import ClipboardWatcher, WatchConfig, WatchEvent, resolve_model_path
from .watermark import (
    VALID_REVEAL_MODES,
    VALID_WATERMARK_LEVELS,
    WatermarkStats,
    reveal_watermark,
    strip_watermark,
)

__all__ = [
    "ClipboardBackend",
    "ClipboardWatcher",
    "DEFAULT_CLASS_THRESHOLDS",
    "Detection",
    "UIPrivacyDetector",
    "VALID_REVEAL_MODES",
    "VALID_WATERMARK_LEVELS",
    "WatchConfig",
    "WatchEvent",
    "WatermarkStats",
    "create_default_clipboard",
    "merge_horizontal_tab_strips",
    "redact_image",
    "resolve_model_path",
    "reveal_watermark",
    "strip_watermark",
]
