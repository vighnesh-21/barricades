"""Unit tests for on-demand Ollama model resolution and pulling."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from barricades.config import DetectionConfig  # noqa: E402
from barricades.pipeline import run_detection  # noqa: E402
from barricades.vlm import _normalize_model_tag, ensure_model  # noqa: E402


class TestEnsureModel(unittest.TestCase):
    def test_normalize_model_tag(self) -> None:
        self.assertEqual(_normalize_model_tag("qwen3-vl"), "qwen3-vl:latest")
        self.assertEqual(_normalize_model_tag("qwen3-vl:4b"), "qwen3-vl:4b")
        self.assertEqual(_normalize_model_tag("  qwen3-vl:2b "), "qwen3-vl:2b")

    def test_uses_existing_model_without_pull(self) -> None:
        listing = SimpleNamespace(models=[SimpleNamespace(model="qwen3-vl:4b")])
        with (
            patch("barricades.vlm.ollama.list", return_value=listing),
            patch("barricades.vlm.ollama.pull") as mock_pull,
        ):
            pulled = ensure_model("qwen3-vl:4b")
        self.assertFalse(pulled)
        mock_pull.assert_not_called()

    def test_matches_latest_tag_when_omitted(self) -> None:
        listing = SimpleNamespace(models=[SimpleNamespace(model="qwen3-vl:latest")])
        with (
            patch("barricades.vlm.ollama.list", return_value=listing),
            patch("barricades.vlm.ollama.pull") as mock_pull,
        ):
            pulled = ensure_model("qwen3-vl")
        self.assertFalse(pulled)
        mock_pull.assert_not_called()

    def test_pulls_missing_model_with_streaming(self) -> None:
        listing = SimpleNamespace(models=[SimpleNamespace(model="qwen3-vl:4b")])
        stream = [
            SimpleNamespace(status="pulling manifest", completed=None, total=None),
            SimpleNamespace(status="pulling layer", completed=50, total=100),
            SimpleNamespace(status="pulling layer", completed=52, total=100),
            SimpleNamespace(status="pulling layer", completed=100, total=100),
            SimpleNamespace(status="success", completed=None, total=None),
        ]
        with (
            patch("barricades.vlm.ollama.list", return_value=listing),
            patch("barricades.vlm.ollama.pull", return_value=iter(stream)) as mock_pull,
        ):
            pulled = ensure_model("qwen3-vl:2b")
        self.assertTrue(pulled)
        mock_pull.assert_called_once_with("qwen3-vl:2b", stream=True)

    def test_missing_image_fails_before_ensure_model(self) -> None:
        cfg = DetectionConfig(image_path=Path("/nonexistent/image.png"), model="some-new-model:1b")
        with patch("barricades.pipeline.ensure_model") as mock_ensure:
            with self.assertRaises(FileNotFoundError):
                run_detection(cfg)
        mock_ensure.assert_not_called()


if __name__ == "__main__":
    unittest.main()
