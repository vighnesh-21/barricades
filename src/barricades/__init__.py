"""Local VLM-based progressive multi-pass metal barricade detector."""

from .config import DetectionConfig
from .pipeline import run_detection

__all__ = ["DetectionConfig", "run_detection"]
