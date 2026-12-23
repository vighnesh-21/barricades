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

DEFAULT_QC_MODEL = "qwen2.5vl:3b"
DEFAULT_QC_CONF_THRESHOLD = 0.75
DEFAULT_QC_PADDING = 0.35
DEFAULT_QC_TARGET_SIDE = 512

QC_CATEGORIES: list[str] = [
    "road_barrier",
    "vehicle",
    "person",
    "empty_road",
    "pole_or_tree",
    "building",
    "other",
]

QC_COUNTS: list[str] = ["none", "single", "multiple"]
QC_BOX_FITS: list[str] = ["tight", "clipped", "too_loose"]

DEFAULT_QC_VERIFY_PROMPT = (
    "A candidate bounding box is drawn in bright magenta inside this padded Indian road crop. "
    "Evaluate what is INSIDE the magenta box:\n"
    "- category: main object inside the magenta box — road_barrier (metal/mesh/bamboo barricade, "
    "concrete Jersey or check-post block, plastic water-filled barrier, striped drum/barrel, traffic cone, "
    "spike strip, diversion board, sandbags/boulders), vehicle, person, empty_road, pole_or_tree, building, or other.\n"
    "- count: how many separate road barriers are inside the magenta box — none, single, or multiple.\n"
    "- box_fit: compare the magenta box edges to the barrier(s) — tight (fits well), "
    "clipped (magenta box cuts off part of the barrier), or too_loose (large extra road/background inside magenta box).\n"
    "- confidence: 0.0-1.0.\n"
    "- description: short reason.\n"
    "Return JSON only."
)

DEFAULT_QC_RELOCALIZE_PROMPT = (
    "Return the tightest bounding box [x1, y1, x2, y2] normalized to integers 0-1000 around the "
    "main road barrier, barricade, traffic drum, or cone near the center of this crop. "
    'If no real barrier is present, return {"found": false}. '
    'Return JSON: {"found": true/false, "bbox_2d": [x1, y1, x2, y2]}.'
)

DEFAULT_QC_SPLIT_PROMPT = (
    "Locate every separate road barrier, barricade, concrete block, plastic barrier, traffic drum, "
    "or traffic cone in this crop. Box EACH individual object separately (do not merge rows). "
    'Return JSON: {"boxes": [{"bbox_2d": [x1, y1, x2, y2]}]} using integer 0-1000 coordinates.'
)

QC_VERIFY_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": QC_CATEGORIES},
        "count": {"type": "string", "enum": QC_COUNTS},
        "box_fit": {"type": "string", "enum": QC_BOX_FITS},
        "confidence": {"type": "number"},
        "description": {"type": "string"},
    },
    "required": ["category", "count", "box_fit", "confidence", "description"],
}

QC_RELOCALIZE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "bbox_2d": {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 4,
            "maxItems": 4,
        },
    },
    "required": ["found"],
}

QC_SPLIT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "boxes": {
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
                },
                "required": ["bbox_2d"],
            },
        },
    },
    "required": ["boxes"],
}

BARRIER_LABELS: list[str] = ["barrier"]

SHORT_LABELS: dict[str, str] = {
    "barrier": "barrier",
}

DEFAULT_PROMPT = (
    "Locate every road blocker, barricade, or temporary traffic barrier commonly seen on Indian roads, "
    "including: wheeled or folding metal/wire-mesh police barricades (any color or text, e.g. STOP/POLICE/DIVERSION), "
    "iron or bamboo roadblocks, concrete Jersey barriers and striped or printed concrete blocks "
    '(e.g. "SLOW DOWN CHECK POST"), plastic water-filled interlocking barriers (any color), '
    "striped traffic drums/barrels, traffic cones, spike strips, temporary diversion/chevron boards, "
    "and lane-blocking sandbags/boulders. "
    "Box each individual blocker once with label \"barrier\" (no duplicates). "
    "Exclude vehicles, pedestrians, permanent curbs/footpaths, poles, trees, scaffolding, and buildings. "
    'Return compact JSON: [{"bbox_2d":[x1,y1,x2,y2],"label":"barrier"}] with integer 0-1000 coords.'
)

DEFAULT_ZOOM_PROMPT = (
    "Locate every road blocker, barricade, or temporary traffic barrier in this zoomed Indian road image, "
    "including small distant ones: metal/mesh/bamboo barricades, concrete barriers/blocks, plastic water-filled "
    "barriers, striped drums/barrels, traffic cones, diversion boards, or sandbags/boulders blocking the lane. "
    "Box each individual blocker once with label \"barrier\" (no duplicates). "
    "Exclude vehicles, pedestrians, permanent curbs/footpaths, poles, trees, scaffolding, and buildings. "
    'Return compact JSON: [{"bbox_2d":[x1,y1,x2,y2],"label":"barrier"}] with integer 0-1000 coords.'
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
    "barrier": (0, 230, 118),  # Bright green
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
    enable_qc: bool = False
    qc_model: str = DEFAULT_QC_MODEL
    qc_conf_threshold: float = DEFAULT_QC_CONF_THRESHOLD
    qc_padding: float = DEFAULT_QC_PADDING
    qc_target_side: int = DEFAULT_QC_TARGET_SIDE
