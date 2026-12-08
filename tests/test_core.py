"""Unit tests for SDK post-processing and occlusion-aware bounding-box geometry."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from sdk.detector import Detection, _nms, merge_horizontal_tab_strips, redact_image
from synth.generate import _subtract_rect, resolve_visible_boxes


class TestSDKGeometry(unittest.TestCase):
    def test_nms_suppresses_overlapping_box(self) -> None:
        boxes = np.array([[10, 10, 100, 100], [12, 12, 98, 98], [200, 200, 300, 300]], dtype=np.float32)
        scores = np.array([0.92, 0.85, 0.77], dtype=np.float32)
        keep = _nms(boxes, scores, iou_thresh=0.45)
        self.assertEqual(keep, [0, 2])

    def test_merge_horizontal_tab_strips(self) -> None:
        dets = [
            Detection(3, "browser_tabs", 0.58, (180, 28, 690, 42)),
            Detection(3, "browser_tabs", 0.49, (380, 28, 900, 43)),
            Detection(3, "browser_tabs", 0.94, (0, 40, 82, 540)),  # vertical sidebar: must stay separate
            Detection(0, "chat_sidebar", 0.96, (10, 100, 250, 700)),
        ]
        merged = merge_horizontal_tab_strips(dets)
        self.assertEqual(len(merged), 3)
        horiz = [d for d in merged if d.category == "browser_tabs" and (d.bbox[2] - d.bbox[0]) > 500]
        self.assertEqual(len(horiz), 1)
        self.assertEqual(horiz[0].bbox, (180, 28, 900, 43))
        self.assertEqual(horiz[0].confidence, 0.58)

    def test_redact_image_modes(self) -> None:
        img = Image.new("RGB", (200, 200), (200, 50, 50))
        det = [Detection(0, "chat_sidebar", 0.95, (10, 10, 90, 180))]
        for mode in ("blur", "mosaic", "solid"):
            out = redact_image(img, det, mode=mode, draw_boxes=True)
            self.assertEqual(out.size, (200, 200))


class TestOcclusionSubtraction(unittest.TestCase):
    def test_subtract_rect_partial_overlap(self) -> None:
        pieces = _subtract_rect((0.0, 0.0, 200.0, 600.0), (0.0, 300.0, 250.0, 600.0))
        self.assertEqual(pieces, [(0.0, 0.0, 200.0, 300.0)])

    def test_resolve_visible_boxes_drops_fully_occluded(self) -> None:
        scene = {
            "wins": [
                {"z": 0, "x1": 0, "y1": 0, "x2": 1000, "y2": 800},
                {"z": 10, "x1": 0, "y1": 0, "x2": 400, "y2": 800},
            ],
            "boxes": [
                {"cls": "chat_sidebar", "z": 0, "x1": 0, "y1": 0, "x2": 250, "y2": 800},
                {"cls": "contact_list", "z": 10, "x1": 0, "y1": 50, "x2": 220, "y2": 750},
            ],
        }
        lines = resolve_visible_boxes(scene, (0, 0, 1000, 800))
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("1 "))


if __name__ == "__main__":
    unittest.main()
