"""Unit tests for the two-stage VLM QC chain and QC debug visualization."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from barricades.qc import (  # noqa: E402
    padded_crop_rect,
    prepare_qc_patch,
    relocalize_patch,
    run_qc_chain,
    verify_patch,
)
from barricades.visualize import draw_qc_debug  # noqa: E402


class TestQcGeometry(unittest.TestCase):
    def test_padded_crop_rect_clamps_and_applies_min_pad(self) -> None:
        self.assertEqual(padded_crop_rect([10, 10, 30, 30], 100, 100, 0.35), (0, 0, 46, 46))
        self.assertEqual(padded_crop_rect([200, 200, 400, 300], 1000, 800, 0.35), (130, 165, 470, 335))

    def test_prepare_qc_patch_resizes_longest_side(self) -> None:
        im = Image.new("RGB", (1000, 800))
        _, size = prepare_qc_patch(im, (100, 100, 200, 150), target_side=512)
        self.assertEqual(size, (512, 256))


class TestQcChain(unittest.TestCase):
    def test_verify_patch_derives_is_barrier_from_category(self) -> None:
        with patch(
            "barricades.qc._chat_json",
            return_value=({"category": "vehicle", "confidence": 0.95, "description": "silver car"}, 1.1),
        ):
            res, elapsed = verify_patch("qwen2.5vl:3b", b"fake", False, 2048)
        self.assertFalse(res["is_barrier"])
        self.assertEqual(res["category"], "vehicle")
        self.assertAlmostEqual(res["confidence"], 0.95)
        self.assertAlmostEqual(elapsed, 1.1)

        with patch(
            "barricades.qc._chat_json",
            return_value=({"category": "road_barrier", "confidence": 0.88, "description": "jersey block"}, 1.0),
        ):
            res2, _ = verify_patch("qwen2.5vl:3b", b"fake", False, 2048)
        self.assertTrue(res2["is_barrier"])
        self.assertEqual(res2["category"], "road_barrier")

    def test_relocalize_patch_maps_back_to_full_image(self) -> None:
        with patch("barricades.qc._chat_json", return_value=({"found": True, "bbox_2d": [100, 200, 900, 800]}, 1.2)):
            box, elapsed = relocalize_patch(
                model="qwen2.5vl:3b",
                img_bytes=b"fake",
                crop_rect=(100, 50, 600, 550),
                full_size=(1000, 1000),
                supports_thinking=False,
                num_ctx=2048,
            )
        self.assertEqual(box, [150, 150, 550, 450])
        self.assertAlmostEqual(elapsed, 1.2)

    def test_run_qc_chain_covers_keep_refine_and_suppress(self) -> None:
        im = Image.new("RGB", (1000, 800))
        dets = [
            {"label": "barrier", "pass_index": 1, "source": "full", "bbox_2d_pixels": [100, 100, 250, 250]},  # keep
            {"label": "barrier", "pass_index": 1, "source": "full", "bbox_2d_pixels": [300, 100, 450, 250]},  # suppress (false)
            {"label": "barrier", "pass_index": 2, "source": "zoom_p2", "bbox_2d_pixels": [500, 100, 650, 250]},  # refine (low conf)
            {"label": "barrier", "pass_index": 2, "source": "zoom_p2", "bbox_2d_pixels": [700, 100, 850, 250]},  # suppress (low conf, not found)
        ]
        verify_seq = [
            ({"is_barrier": True, "confidence": 0.92, "reason": "clear barricade"}, 1.0),
            ({"is_barrier": False, "confidence": 0.88, "reason": "car"}, 1.0),
            ({"is_barrier": True, "confidence": 0.55, "reason": "partial box"}, 1.0),
            ({"is_barrier": True, "confidence": 0.45, "reason": "unclear"}, 1.0),
        ]
        reloc_seq = [
            ([510, 110, 640, 240], 1.5),
            (None, 1.2),
        ]
        with (
            patch("barricades.qc.model_supports_thinking", return_value=False),
            patch("barricades.qc.verify_patch", side_effect=verify_seq),
            patch("barricades.qc.relocalize_patch", side_effect=reloc_seq),
        ):
            accepted, suppressed, summary = run_qc_chain(
                image=im,
                detections=dets,
                qc_model="qwen2.5vl:3b",
                conf_threshold=0.75,
                padding=0.35,
                target_side=512,
                num_ctx=2048,
            )

        self.assertEqual(summary["total_candidates"], 4)
        self.assertEqual(summary["kept"], 1)
        self.assertEqual(summary["refined"], 1)
        self.assertEqual(summary["suppressed"], 2)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(len(suppressed), 2)
        self.assertEqual(accepted[0]["qc"]["action"], "kept")
        self.assertEqual(accepted[1]["qc"]["action"], "refined")
        self.assertEqual(accepted[1]["bbox_2d_pixels"], [510, 110, 640, 240])
        self.assertEqual(accepted[1]["qc"]["original_bbox_2d_pixels"], [500, 100, 650, 250])

        debug_img = draw_qc_debug(im, accepted, suppressed)
        self.assertEqual(debug_img.size, (1000, 800))


if __name__ == "__main__":
    unittest.main()
