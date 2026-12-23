"""Unit tests for crop geometry, bbox parsing, merging, and CLI validation."""

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from barricades.cli import parse_center  # noqa: E402
from barricades.config import BARRIER_LABELS, LABEL_COLORS, RESPONSE_SCHEMA  # noqa: E402
from barricades.geometry import (  # noqa: E402
    box_iou,
    build_pyramid_crops,
    compute_crop_rect,
    merge_new_detections,
    normalize_detections,
)
from barricades.visualize import draw_detections, label_color, save_level_debug  # noqa: E402
from barricades.vlm import extract_json_array, prepare_image_bytes  # noqa: E402


class TestCropPyramid(unittest.TestCase):
    def test_compute_crop_rect_clamps_to_image_bounds(self) -> None:
        x1, y1, x2, y2 = compute_crop_rect(2688, 1512, (0.50, 0.36), 0.85)
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, 2688)
        self.assertLessEqual(y2, 1512)
        self.assertEqual(x2 - x1, round(2688 * 0.85))
        self.assertEqual(y2 - y1, round(1512 * 0.85))

    def test_build_pyramid_stops_at_min_size(self) -> None:
        crops = build_pyramid_crops(
            orig_w=2688,
            orig_h=1512,
            num_passes=20,
            shrink=0.85,
            center=(0.50, 0.36),
            min_width=320,
            min_height=180,
        )
        self.assertEqual(len(crops), 14)
        self.assertEqual(crops[0]["crop_size"], {"width": 2688, "height": 1512})
        self.assertGreaterEqual(crops[-1]["crop_size"]["width"], 320)
        self.assertGreaterEqual(crops[-1]["crop_size"]["height"], 180)

    def test_build_pyramid_respects_pass_cap(self) -> None:
        crops = build_pyramid_crops(2688, 1512, 5, 0.85, (0.50, 0.36), 320, 180)
        self.assertEqual(len(crops), 5)


class TestParsingAndNormalization(unittest.TestCase):
    def test_extract_json_array_with_code_fence(self) -> None:
        raw = '```json\n[{"bbox_2d": [10, 20, 100, 200], "label": "metal_barricade"}]\n```'
        items = extract_json_array(raw)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["bbox_2d"], [10, 20, 100, 200])

    def test_extract_json_array_raises_without_array(self) -> None:
        with self.assertRaises(ValueError):
            extract_json_array("no json here")

    def test_extract_json_array_recovers_truncated_objects(self) -> None:
        raw = (
            '[{"bbox_2d": [10, 20, 100, 200], "label": "metal_barricade"}, '
            '{"bbox_2d": [200, 300, 400, 500], "label": "traffic_drum"}, '
            '{"bbox_2d": [500, 600'
        )
        items = extract_json_array(raw)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[1]["label"], "traffic_drum")

    def test_normalize_detections_maps_crop_offset_and_clamps(self) -> None:
        raw = [
            {"bbox_2d": [500, 250, -10, 750], "label": "metal_barricade"},
            {"bbox_2d": [100, 100, 102, 102], "label": "too_small"},
        ]
        dets = normalize_detections(
            raw,
            width=1000,
            height=400,
            pass_index=2,
            source="zoom_p2",
            crop_offset=(100, 50),
            full_size=(2000, 1000),
        )
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["bbox_2d_pixels"], [100, 150, 600, 350])
        self.assertEqual(dets[0]["bbox_2d_norm_1000"], [50, 150, 300, 350])

    def test_prepare_image_bytes_does_not_upscale(self) -> None:
        small = Image.new("RGB", (400, 200))
        _, size = prepare_image_bytes(small, max_side=1024)
        self.assertEqual(size, (400, 200))


class TestMerging(unittest.TestCase):
    def test_box_iou(self) -> None:
        self.assertAlmostEqual(box_iou([0, 0, 100, 100], [50, 0, 150, 100]), 1 / 3)
        self.assertEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_merge_filters_clipped_subbox_and_keeps_new_box(self) -> None:
        accepted = [{"bbox_2d_pixels": [100, 100, 500, 500], "pass_index": 1}]
        candidates = [
            {"bbox_2d_pixels": [100, 100, 300, 250], "pass_index": 2},  # clipped inside accepted
            {"bbox_2d_pixels": [700, 200, 820, 340], "pass_index": 2},  # genuinely new
        ]
        added = merge_new_detections(accepted, candidates)
        self.assertEqual(len(added), 1)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(added[0]["bbox_2d_pixels"], [700, 200, 820, 340])


class TestCliAndVisualize(unittest.TestCase):
    def test_parse_center(self) -> None:
        self.assertEqual(parse_center("0.50, 0.36"), (0.5, 0.36))
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_center("1.5,0.5")
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_center("0.5")

    def test_draw_detections_smoke(self) -> None:
        im = Image.new("RGB", (640, 360), color=(128, 128, 128))
        dets = [
            {"label": "barrier", "pass_index": 1, "bbox_2d_pixels": [100, 100, 200, 200]},
            {"label": "barrier", "pass_index": 2, "bbox_2d_pixels": [110, 110, 160, 160]},
            {"label": "barrier", "pass_index": 2, "bbox_2d_pixels": [260, 150, 290, 220]},
        ]
        out = draw_detections(im, dets)
        self.assertEqual(out.size, (640, 360))

    def test_save_level_debug_writes_crop_and_full_images(self) -> None:
        full_im = Image.new("RGB", (800, 600), color=(90, 90, 90))
        crop_box = [100, 50, 500, 350]
        crop_im = full_im.crop(tuple(crop_box))
        raw_dets = [
            {"label": "barrier", "pass_index": 2, "bbox_2d_pixels": [150, 100, 260, 220]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            debug_dir = Path(tmp) / "debug" / "sample_model"
            crop_path, full_path = save_level_debug(
                full_image=full_im,
                crop_image=crop_im,
                crop_box_pixels=crop_box,
                raw_detections=raw_dets,
                pass_index=2,
                debug_dir=debug_dir,
            )
            self.assertEqual(crop_path.name, "p02_crop.png")
            self.assertEqual(full_path.name, "p02_full.png")
            self.assertTrue(crop_path.exists())
            self.assertTrue(full_path.exists())
            with Image.open(crop_path) as ci, Image.open(full_path) as fi:
                self.assertEqual(ci.size, (400, 300))
                self.assertEqual(fi.size, (800, 600))

    def test_barrier_schema_and_colors_cover_all_labels(self) -> None:
        enum_labels = RESPONSE_SCHEMA["items"]["properties"]["label"]["enum"]
        self.assertEqual(enum_labels, ["barrier"])
        self.assertEqual(BARRIER_LABELS, ["barrier"])
        for lbl in BARRIER_LABELS:
            self.assertIn(lbl, LABEL_COLORS)
            self.assertEqual(label_color(lbl), LABEL_COLORS[lbl])


if __name__ == "__main__":
    unittest.main()
