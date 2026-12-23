"""Unit tests for the box-overlay QC diagnosis, Stage 2 routing, and visualization."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ollama
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from barricades.config import DetectionConfig  # noqa: E402
from barricades.pipeline import _assign_object_ids, run_detection  # noqa: E402
from barricades.qc import (  # noqa: E402
    _chat_json,
    _is_sane_tightening,
    padded_crop_rect,
    prepare_qc_global_view,
    prepare_qc_patch,
    relocalize_patch,
    run_qc_chain,
    split_patch,
    verify_patch,
)
from barricades.visualize import draw_qc_debug  # noqa: E402


class TestQcGeometry(unittest.TestCase):
    def test_padded_crop_rect_clamps_and_applies_min_pad(self) -> None:
        self.assertEqual(padded_crop_rect([10, 10, 30, 30], 100, 100, 0.35), (0, 0, 46, 46))
        self.assertEqual(padded_crop_rect([200, 200, 400, 300], 1000, 800, 0.35), (130, 165, 470, 335))

    def test_prepare_qc_patch_resizes_and_supports_box_overlay(self) -> None:
        im = Image.new("RGB", (1000, 800), color=(40, 40, 40))
        plain_bytes, plain_size = prepare_qc_patch(im, (100, 100, 200, 150), target_side=512)
        overlay_bytes, overlay_size = prepare_qc_patch(
            im, (100, 100, 200, 150), target_side=512, draw_box=[120, 110, 180, 140]
        )
        self.assertEqual(plain_size, (512, 256))
        self.assertEqual(overlay_size, (512, 256))
        self.assertNotEqual(plain_bytes, overlay_bytes)

    def test_prepare_qc_global_view_preserves_aspect_and_draws_box(self) -> None:
        im = Image.new("RGB", (2688, 1512), color=(40, 40, 40))
        data, size = prepare_qc_global_view(im, draw_box=[500, 400, 1000, 900], max_side=512)
        self.assertEqual(size, (512, 288))
        self.assertGreater(len(data), 0)


class TestQcChain(unittest.TestCase):
    def test_verify_patch_sends_dual_views_and_rejects_pavement_or_curb(self) -> None:
        with patch(
            "barricades.qc._chat_json",
            return_value=(
                {
                    "category": "pavement_or_curb",
                    "count": "none",
                    "box_fit": "tight",
                    "confidence": 0.92,
                    "description": "painted street curb",
                },
                1.0,
            ),
        ) as mock_chat:
            res, _ = verify_patch(
                "qwen3-vl:4b-instruct",
                img_bytes=b"closeup",
                global_img_bytes=b"global",
                supports_thinking=False,
                num_ctx=2048,
            )
        self.assertFalse(res["is_barrier"])
        self.assertEqual(res["category"], "pavement_or_curb")
        self.assertEqual(mock_chat.call_args.kwargs["images"], [b"global", b"closeup"])

    def test_chat_json_retries_on_token_repeat_500(self) -> None:
        repeat_err = ollama.ResponseError("prediction aborted, token repeat limit reached", status_code=500)
        ok_resp = SimpleNamespace(
            message=SimpleNamespace(
                content='{"category":"road_barrier","count":"single","box_fit":"tight","confidence":0.9,"description":"ok"}'
            )
        )
        schema = {"type": "object"}
        with patch("barricades.qc.ollama.chat", side_effect=[repeat_err, ok_resp]) as mock_chat:
            parsed, _ = _chat_json("qwen3-vl:4b", "prompt", b"fake", schema, True, 2048)

        self.assertEqual(parsed["category"], "road_barrier")
        self.assertEqual(mock_chat.call_count, 2)
        self.assertEqual(mock_chat.call_args_list[0].kwargs["format"], schema)
        self.assertEqual(mock_chat.call_args_list[1].kwargs["format"], "json")

    def test_chat_json_falls_back_to_plain_text_on_grammar_500(self) -> None:
        grammar_err = ollama.ResponseError(
            "llama-server completion error: unexpected empty grammar stack after accepting piece",
            status_code=500,
        )
        ok_resp = SimpleNamespace(
            message=SimpleNamespace(
                content='```json\n{"category":"road_barrier","count":"single","box_fit":"tight","confidence":0.85,"description":"ok"}\n```'
            )
        )
        schema = {"type": "object"}
        with patch("barricades.qc.ollama.chat", side_effect=[grammar_err, grammar_err, ok_resp]) as mock_chat:
            parsed, _ = _chat_json("qwen3-vl:4b", "prompt", b"fake", schema, True, 2048)

        self.assertEqual(parsed["category"], "road_barrier")
        self.assertEqual(mock_chat.call_count, 3)
        self.assertEqual(mock_chat.call_args_list[0].kwargs["format"], schema)
        self.assertEqual(mock_chat.call_args_list[1].kwargs["format"], "json")
        self.assertNotIn("format", mock_chat.call_args_list[2].kwargs)
        self.assertGreater(
            mock_chat.call_args_list[2].kwargs["options"]["repeat_penalty"],
            mock_chat.call_args_list[0].kwargs["options"]["repeat_penalty"],
        )

    def test_verify_patch_derives_is_barrier_from_category_and_count(self) -> None:
        with patch(
            "barricades.qc._chat_json",
            return_value=(
                {
                    "category": "vehicle",
                    "count": "none",
                    "box_fit": "tight",
                    "confidence": 0.95,
                    "description": "silver car",
                },
                1.1,
            ),
        ):
            res, elapsed = verify_patch("qwen2.5vl:3b", b"fake", False, 2048)
        self.assertFalse(res["is_barrier"])
        self.assertEqual(res["category"], "vehicle")
        self.assertEqual(res["count"], "none")
        self.assertAlmostEqual(elapsed, 1.1)

        with patch(
            "barricades.qc._chat_json",
            return_value=(
                {
                    "category": "road_barrier",
                    "count": "multiple",
                    "box_fit": "too_loose",
                    "confidence": 0.88,
                    "description": "row of jersey blocks",
                },
                1.0,
            ),
        ):
            res2, _ = verify_patch("qwen2.5vl:3b", b"fake", False, 2048)
        self.assertTrue(res2["is_barrier"])
        self.assertEqual(res2["count"], "multiple")
        self.assertEqual(res2["box_fit"], "too_loose")

    def test_relocalize_patch_maps_back_to_full_image(self) -> None:
        with patch(
            "barricades.qc._chat_json",
            return_value=({"found": True, "bbox_2d": [100, 200, 900, 800]}, 1.2),
        ):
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

    def test_split_patch_maps_and_deduplicates(self) -> None:
        payload = {
            "boxes": [
                {"bbox_2d": [0, 200, 400, 800]},
                {"bbox_2d": [10, 205, 405, 805]},  # duplicate of first
                {"bbox_2d": [500, 200, 900, 800]},
            ]
        }
        with patch("barricades.qc._chat_json", return_value=(payload, 2.0)):
            boxes, elapsed = split_patch(
                model="qwen2.5vl:3b",
                img_bytes=b"fake",
                crop_rect=(100, 100, 600, 600),
                full_size=(1000, 1000),
                supports_thinking=False,
                num_ctx=2048,
            )
        self.assertEqual(boxes, [[100, 200, 300, 500], [350, 200, 550, 500]])
        self.assertAlmostEqual(elapsed, 2.0)

    def test_run_qc_chain_routes_keep_suppress_split_expand_tighten(self) -> None:
        im = Image.new("RGB", (1000, 800))
        dets = [
            {"label": "barrier", "pass_index": 1, "source": "full", "bbox_2d_pixels": [100, 100, 200, 200]},  # keep
            {"label": "barrier", "pass_index": 1, "source": "full", "bbox_2d_pixels": [250, 100, 350, 200]},  # suppress
            {"label": "barrier", "pass_index": 1, "source": "full", "bbox_2d_pixels": [400, 100, 700, 250]},  # split
            {"label": "barrier", "pass_index": 1, "source": "full", "bbox_2d_pixels": [100, 350, 180, 450]},  # expand (clipped)
            {"label": "barrier", "pass_index": 1, "source": "full", "bbox_2d_pixels": [400, 350, 600, 550]},  # tighten (too_loose)
        ]
        verify_seq = [
            ({"category": "road_barrier", "count": "single", "box_fit": "tight", "is_barrier": True, "confidence": 0.92, "reason": "ok"}, 1.0),
            ({"category": "vehicle", "count": "none", "box_fit": "tight", "is_barrier": False, "confidence": 0.95, "reason": "car"}, 1.0),
            ({"category": "road_barrier", "count": "multiple", "box_fit": "too_loose", "is_barrier": True, "confidence": 0.90, "reason": "row"}, 1.0),
            ({"category": "road_barrier", "count": "single", "box_fit": "clipped", "is_barrier": True, "confidence": 0.85, "reason": "half"}, 1.0),
            ({"category": "road_barrier", "count": "single", "box_fit": "too_loose", "is_barrier": True, "confidence": 0.85, "reason": "bg"}, 1.0),
        ]
        split_seq = [
            ([[405, 110, 500, 240], [510, 110, 610, 240]], 2.0),
        ]
        reloc_seq = [
            ([80, 330, 220, 470], 1.5),   # expand: larger valid box
            ([430, 380, 570, 520], 1.3),  # tighten: smaller valid box
        ]
        with (
            patch("barricades.qc.model_supports_thinking", return_value=False),
            patch("barricades.qc.verify_patch", side_effect=verify_seq),
            patch("barricades.qc.split_patch", side_effect=split_seq),
            patch("barricades.qc.relocalize_patch", side_effect=reloc_seq) as mock_reloc,
        ):
            accepted, suppressed, summary = run_qc_chain(
                image=im,
                detections=dets,
                qc_model="qwen2.5vl:3b",
                conf_threshold=0.75,
                padding=0.35,
                target_side=512,
                num_ctx=2048,
                always_tighten=False,
            )

        self.assertEqual(summary["total_candidates"], 5)
        self.assertEqual(summary["kept"], 1)
        self.assertEqual(summary["split"], 1)
        self.assertEqual(summary["refined"], 2)
        self.assertEqual(summary["suppressed"], 1)
        self.assertEqual(len(accepted), 5)  # 1 kept + 2 split + 1 expand + 1 tighten
        self.assertEqual(len(suppressed), 1)

        # Verify clipped expand used wider crop rect than standard 0.35 padding
        expand_crop = mock_reloc.call_args_list[0].kwargs["crop_rect"]
        std_crop = padded_crop_rect([100, 350, 180, 450], 1000, 800, 0.35)
        self.assertLess(expand_crop[0], std_crop[0])
        self.assertGreater(expand_crop[2], std_crop[2])

        actions = [d["qc"]["action"] for d in accepted]
        self.assertEqual(actions, ["kept", "split", "split", "refined", "refined"])

        _assign_object_ids(accepted, suppressed)
        self.assertEqual([d["object_id"] for d in accepted], [1, 2, 3, 4, 5])
        self.assertEqual([d["object_id"] for d in suppressed], [6])

        debug_img = draw_qc_debug(im, accepted, suppressed)
        self.assertEqual(debug_img.size, (1000, 800))

    def test_is_sane_tightening_guardrails(self) -> None:
        orig = [100, 100, 300, 300]  # area 40,000
        self.assertTrue(_is_sane_tightening(orig, [120, 120, 280, 280]))   # 0.64 ratio, fully inside
        self.assertFalse(_is_sane_tightening(orig, [102, 102, 298, 298]))  # 0.96 ratio, barely changed
        self.assertFalse(_is_sane_tightening(orig, [180, 180, 220, 220]))  # 0.04 ratio, collapsed
        self.assertFalse(_is_sane_tightening(orig, [250, 120, 400, 280]))  # drifted outside original

    def test_run_qc_chain_always_tighten_refines_loose_box(self) -> None:
        im = Image.new("RGB", (1000, 800))
        dets = [
            {"label": "barrier", "pass_index": 1, "source": "full", "bbox_2d_pixels": [100, 100, 400, 400]},
        ]
        verify_res = (
            {
                "category": "road_barrier",
                "count": "single",
                "box_fit": "tight",
                "is_barrier": True,
                "confidence": 0.95,
                "reason": "ok",
            },
            1.0,
        )
        with (
            patch("barricades.qc.model_supports_thinking", return_value=False),
            patch("barricades.qc.verify_patch", return_value=verify_res),
            patch("barricades.qc.tighten_box", return_value=([140, 140, 360, 360], 1.2, (55, 55, 445, 445))),
        ):
            accepted, suppressed, summary = run_qc_chain(
                image=im,
                detections=dets,
                qc_model="qwen3-vl:4b",
                conf_threshold=0.75,
                padding=0.35,
                target_side=512,
                num_ctx=2048,
                always_tighten=True,
            )
        self.assertEqual(summary["refined"], 1)
        self.assertEqual(len(suppressed), 0)
        self.assertEqual(accepted[0]["qc"]["action"], "refined")
        self.assertEqual(accepted[0]["qc"]["route"], "tighten")
        self.assertEqual(accepted[0]["bbox_2d_pixels"], [140, 140, 360, 360])
        self.assertEqual(accepted[0]["qc"]["original_bbox_2d_pixels"], [100, 100, 400, 400])
        self.assertAlmostEqual(accepted[0]["qc"]["tighten_area_ratio"], 0.538, places=2)

    def test_run_detection_with_qc_writes_qc_debug_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            out_dir = Path(tmp) / "out"
            Image.new("RGB", (640, 360), color=(80, 80, 80)).save(img_path)

            fake_det = {
                "label": "barrier",
                "pass_index": 1,
                "source": "full",
                "bbox_2d_crop_norm_1000": [100, 200, 400, 600],
                "bbox_2d_norm_1000": [100, 200, 400, 600],
                "bbox_2d_pixels": [64, 72, 256, 216],
            }
            fake_meta = {
                "pass_index": 1,
                "source": "full",
                "image_size": {"width": 640, "height": 360},
                "model_input_size": {"width": 640, "height": 360},
                "crop_offset": {"x": 0, "y": 0},
                "elapsed_seconds": 0.5,
                "raw_num_detections": 1,
                "prompt": "p",
                "raw_response": "[]",
            }
            qc_accepted = [{**fake_det, "qc": {"action": "kept", "confidence": 0.95}}]
            qc_summary = {
                "total_candidates": 1,
                "output_detections": 1,
                "kept": 1,
                "refined": 0,
                "split": 0,
                "suppressed": 0,
                "elapsed_seconds": 0.4,
            }
            cfg = DetectionConfig(
                image_path=img_path,
                output_dir=out_dir,
                num_passes=1,
                enable_qc=True,
                debug_level=1,
            )
            with (
                patch("barricades.pipeline.ensure_model", return_value=False),
                patch("barricades.pipeline.run_vlm_pass", return_value=([fake_det], fake_meta)),
                patch("barricades.pipeline.run_qc_chain", return_value=(qc_accepted, [], qc_summary)),
            ):
                out_img, out_json = run_detection(cfg)

            self.assertTrue(out_img.exists())
            self.assertTrue(out_json.exists())
            self.assertTrue((out_dir / "sample_qwen3-vl_4b_qc_debug.png").exists())
            self.assertTrue((out_dir / "debug" / "sample_qwen3-vl_4b" / "p01_crop.png").exists())
            self.assertTrue((out_dir / "debug" / "sample_qwen3-vl_4b" / "p01_full.png").exists())


if __name__ == "__main__":
    unittest.main()
