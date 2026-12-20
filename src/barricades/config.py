from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "qwen3-vl:4b"
DEFAULT_CENTER: tuple[float, float] = (0.50, 0.36)
DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_NUM_PASSES = 20
DEFAULT_SHRINK = 0.85
DEFAULT_MIN_WIDTH = 320
DEFAULT_MIN_HEIGHT = 180
DEFAULT_MAX_SIDE = 1024
DEFAULT_NUM_CTX = 2048
DEFAULT_NUM_PREDICT = 1024

DEFAULT_PROMPT = (
    "Locate every portable wheeled metal mesh police road barricade "
    '(steel-frame wire mesh barricades, typically labeled "STOP POLICE" / "GO SLOW"). '
    "Exclude metal drums/barrels, concrete Jersey barriers, concrete check-post blocks, "
    "plastic barriers, traffic cones, and vehicles. "
    "Return a JSON array of objects with integer 0-1000 coordinates [x1, y1, x2, y2]: "
    '[{"bbox_2d": [x1, y1, x2, y2], "label": "metal_barricade"}].'
)

DEFAULT_ZOOM_PROMPT = (
    "Locate every yellow metal mesh police road barricade in this zoomed road image, "
    "including small ones in the distance. "
    "Exclude red/white barrels, concrete barriers, plastic barriers, traffic cones, and vehicles. "
    "Return a JSON array of objects with integer 0-1000 coordinates [x1, y1, x2, y2]: "
    '[{"bbox_2d": [x1, y1, x2, y2], "label": "metal_barricade"}].'
)

RESPONSE_SCHEMA: dict = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "bbox_2d": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 4,
                "maxItems": 4,
            },
            "label": {"type": "string"},
        },
        "required": ["bbox_2d", "label"],
    },
}

PASS_COLORS: list[tuple[int, int, int]] = [
    (0, 230, 118),   # P1: bright green
    (0, 212, 255),   # cyan
    (255, 196, 0),   # amber
    (255, 64, 129),  # pink
    (124, 77, 255),  # violet
    (255, 110, 64),  # coral
    (178, 255, 89),  # lime
    (24, 255, 255),  # aqua
]


@dataclass(frozen=True)
class DetectionConfig:
    """Configuration for a progressive multi-pass detection run."""

    image_path: Path
    model: str = DEFAULT_MODEL
    output_dir: Path = DEFAULT_OUTPUT_DIR
    num_passes: int = DEFAULT_NUM_PASSES
    shrink: float = DEFAULT_SHRINK
    center: tuple[float, float] = DEFAULT_CENTER
    min_width: int = DEFAULT_MIN_WIDTH
    min_height: int = DEFAULT_MIN_HEIGHT
    prompt: str = DEFAULT_PROMPT
    zoom_prompt: str = DEFAULT_ZOOM_PROMPT
    max_side: int = DEFAULT_MAX_SIDE
    num_ctx: int = DEFAULT_NUM_CTX
    num_predict: int = DEFAULT_NUM_PREDICT
    think: bool = False
    save_debug: bool = True
    iou_threshold: float = 0.3
    ioa_candidate_threshold: float = 0.5
    ioa_accepted_threshold: float = 0.7
