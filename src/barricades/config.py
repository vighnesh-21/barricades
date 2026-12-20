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
DEFAULT_NUM_PREDICT = 768

BARRIER_LABELS: list[str] = [
    "metal_barricade",
    "concrete_barrier",
    "plastic_barrier",
    "traffic_drum",
    "traffic_cone",
]

SHORT_LABELS: dict[str, str] = {
    "metal_barricade": "metal",
    "concrete_barrier": "concrete",
    "plastic_barrier": "plastic",
    "traffic_drum": "drum",
    "traffic_cone": "cone",
}

DEFAULT_PROMPT = (
    "Locate and classify every road barrier or traffic channelizer in this image using ONLY these labels:\n"
    '- "metal_barricade": portable open steel-frame or wire-mesh road barricades (usually on wheels; NOT solid blocks)\n'
    '- "concrete_barrier": heavy solid concrete Jersey barriers, striped blocks, or printed concrete blocks '
    '(e.g. "SLOW DOWN CHECK POST")\n'
    '- "plastic_barrier": molded hollow interlocking plastic water-filled barriers (white, orange, red, or yellow)\n'
    '- "traffic_drum": cylindrical striped road barrels/drums\n'
    '- "traffic_cone": conical traffic cones\n'
    "Box each individual object once (no duplicates). Exclude vehicles, pedestrians, spike strips, poles, "
    "scaffolding, permanent fences, and buildings. "
    'Return compact JSON: [{"bbox_2d":[x1,y1,x2,y2],"label":"<label>"}] with integer 0-1000 coords.'
)

DEFAULT_ZOOM_PROMPT = (
    "Locate and classify every road barrier or traffic channelizer in this zoomed road image, "
    'including small distant ones, using ONLY: "metal_barricade", "concrete_barrier", '
    '"plastic_barrier", "traffic_drum", "traffic_cone". '
    "Box each individual object once (no duplicates). Exclude vehicles, pedestrians, poles, "
    "scaffolding, permanent fences, and buildings. "
    'Return compact JSON: [{"bbox_2d":[x1,y1,x2,y2],"label":"<label>"}] with integer 0-1000 coords.'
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
            "label": {"type": "string", "enum": BARRIER_LABELS},
        },
        "required": ["bbox_2d", "label"],
    },
}

LABEL_COLORS: dict[str, tuple[int, int, int]] = {
    "metal_barricade": (0, 230, 118),    # Bright green
    "concrete_barrier": (255, 196, 0),   # Amber
    "plastic_barrier": (255, 110, 64),   # Coral/orange
    "traffic_drum": (255, 64, 129),      # Pink/red
    "traffic_cone": (0, 212, 255),       # Cyan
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
