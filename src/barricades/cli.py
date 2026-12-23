"""Command-line interface for metal barricade detection."""

import argparse
from pathlib import Path

from .config import (
    DEFAULT_CENTER,
    DEFAULT_MAX_SIDE,
    DEFAULT_MIN_HEIGHT,
    DEFAULT_MIN_WIDTH,
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PASSES,
    DEFAULT_NUM_PREDICT,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PROMPT,
    DEFAULT_QC_CONF_THRESHOLD,
    DEFAULT_QC_MODEL,
    DEFAULT_QC_PADDING,
    DEFAULT_QC_TARGET_SIDE,
    DEFAULT_SHRINK,
    DEFAULT_ZOOM_PROMPT,
    DetectionConfig,
)
from .pipeline import run_detection


def parse_center(value: str) -> tuple[float, float]:
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("center must be two comma-separated floats: x,y")
    try:
        cx, cy = (float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("center values must be valid floats") from exc
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        raise argparse.ArgumentTypeError("center values must be within [0, 1]")
    return cx, cy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect metal barricades using progressive multi-pass zooming with a local VLM."
    )
    parser.add_argument("--image_path", required=True, type=Path, help="Path to the input image.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama VLM model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--output_dir",
        default=DEFAULT_OUTPUT_DIR,
        type=Path,
        help=f"Directory to save annotated images and JSON files (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--pass",
        dest="num_passes",
        type=int,
        default=DEFAULT_NUM_PASSES,
        help=f"Maximum number of progressive zoom passes (default: {DEFAULT_NUM_PASSES}).",
    )
    parser.add_argument(
        "--shrink",
        type=float,
        default=DEFAULT_SHRINK,
        help=f"Scale multiplier applied per pass (default: {DEFAULT_SHRINK}).",
    )
    parser.add_argument(
        "--center",
        type=parse_center,
        default=DEFAULT_CENTER,
        help=(
            f"Normalized x,y center point for zooming "
            f"(default: {DEFAULT_CENTER[0]:.2f},{DEFAULT_CENTER[1]:.2f})."
        ),
    )
    parser.add_argument(
        "--min_width",
        type=int,
        default=DEFAULT_MIN_WIDTH,
        help=f"Stop adding passes if crop width drops below this many pixels (default: {DEFAULT_MIN_WIDTH}).",
    )
    parser.add_argument(
        "--min_height",
        type=int,
        default=DEFAULT_MIN_HEIGHT,
        help=f"Stop adding passes if crop height drops below this many pixels (default: {DEFAULT_MIN_HEIGHT}).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Custom detection prompt for Pass 1 (full image).",
    )
    parser.add_argument(
        "--zoom_prompt",
        default=DEFAULT_ZOOM_PROMPT,
        help="Custom detection prompt for zoomed passes (Pass 2+).",
    )
    parser.add_argument(
        "--max_side",
        type=int,
        default=DEFAULT_MAX_SIDE,
        help=(
            "Max image side sent to the VLM; smaller crops are never upscaled "
            f"(default: {DEFAULT_MAX_SIDE})."
        ),
    )
    parser.add_argument(
        "--num_ctx",
        type=int,
        default=DEFAULT_NUM_CTX,
        help=f"Context window size passed to Ollama (default: {DEFAULT_NUM_CTX}).",
    )
    parser.add_argument(
        "--num_predict",
        type=int,
        default=DEFAULT_NUM_PREDICT,
        help=f"Maximum tokens to generate per pass (default: {DEFAULT_NUM_PREDICT}).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable model thinking mode (if supported by the model).",
    )
    parser.add_argument(
        "--no_debug",
        action="store_true",
        help="Do not save the pyramid crop overlay debug image.",
    )
    parser.add_argument(
        "--debug_level",
        type=int,
        default=0,
        help="Verbosity of debug dumps (0=off, 1=dump per-level crop and full-frame raw annotations).",
    )
    parser.add_argument(
        "--enable_qc",
        action="store_true",
        help="Enable two-stage VLM QC (verify padded crops, then refine or suppress).",
    )
    parser.add_argument(
        "--qc_model",
        default=DEFAULT_QC_MODEL,
        help=f"Ollama VLM model name for QC verification/refinement (default: {DEFAULT_QC_MODEL}).",
    )
    parser.add_argument(
        "--qc_conf_threshold",
        type=float,
        default=DEFAULT_QC_CONF_THRESHOLD,
        help=(
            "Confidence threshold below which verified barriers trigger re-localization "
            f"(default: {DEFAULT_QC_CONF_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--qc_padding",
        type=float,
        default=DEFAULT_QC_PADDING,
        help=f"Relative padding added on each side of a QC crop (default: {DEFAULT_QC_PADDING}).",
    )
    parser.add_argument(
        "--qc_target_side",
        type=int,
        default=DEFAULT_QC_TARGET_SIDE,
        help=f"Resize QC crop so its longest side matches this value (default: {DEFAULT_QC_TARGET_SIDE}).",
    )
    parser.add_argument(
        "--no_qc_tighten",
        action="store_true",
        help="Disable the always-on edge-tightening pass for single kept QC barriers.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.num_passes < 1:
        parser.error("--pass must be >= 1")
    if not (0.1 <= args.shrink < 1.0):
        parser.error("--shrink must be in [0.1, 1.0)")
    if args.min_width < 1 or args.min_height < 1:
        parser.error("--min_width and --min_height must be >= 1")
    if not (0.0 <= args.qc_conf_threshold <= 1.0):
        parser.error("--qc_conf_threshold must be in [0.0, 1.0]")
    if args.qc_padding < 0.0:
        parser.error("--qc_padding must be >= 0.0")
    if args.qc_target_side < 64:
        parser.error("--qc_target_side must be >= 64")
    if args.debug_level < 0:
        parser.error("--debug_level must be >= 0")

    config = DetectionConfig(
        image_path=args.image_path,
        model=args.model,
        output_dir=args.output_dir,
        num_passes=args.num_passes,
        shrink=args.shrink,
        center=args.center,
        min_width=args.min_width,
        min_height=args.min_height,
        prompt=args.prompt,
        zoom_prompt=args.zoom_prompt,
        max_side=args.max_side,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        think=args.think,
        save_debug=not args.no_debug,
        debug_level=args.debug_level,
        enable_qc=args.enable_qc,
        qc_model=args.qc_model,
        qc_conf_threshold=args.qc_conf_threshold,
        qc_padding=args.qc_padding,
        qc_target_side=args.qc_target_side,
        qc_always_tighten=not args.no_qc_tighten,
    )
    run_detection(config)
