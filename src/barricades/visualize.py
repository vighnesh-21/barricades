"""Visualization helpers for annotated bounding boxes and zoom-pyramid overlays."""

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import PASS_COLORS
from .geometry import intersection_area


def pass_color(pass_index: int) -> tuple[int, int, int]:
    """Return a consistent RGB color for a 1-based pass index."""
    return PASS_COLORS[(pass_index - 1) % len(PASS_COLORS)]


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _place_label(
    box: list[int],
    label_w: int,
    label_h: int,
    img_w: int,
    img_h: int,
    placed_labels: list[list[int]],
) -> tuple[int, int]:
    """Pick a label position around box that avoids overlapping existing labels."""
    x1, y1, x2, y2 = box
    candidates = [
        (x1, y1 - label_h),
        (x1, y2),
        (x2 - label_w, y1 - label_h),
        (x2 - label_w, y2),
        (x1, y1 - 2 * label_h - 2),
        (x1, y2 + label_h + 2),
    ]
    for cx, cy in candidates:
        lx1 = max(0, min(img_w - label_w, cx))
        ly1 = max(0, min(img_h - label_h, cy))
        rect = [lx1, ly1, lx1 + label_w, ly1 + label_h]
        if all(intersection_area(rect, prev) == 0 for prev in placed_labels):
            placed_labels.append(rect)
            return lx1, ly1

    lx1 = max(0, min(img_w - label_w, x1))
    ly1 = max(0, min(img_h - label_h, y1 - label_h if y1 - label_h >= 0 else y1))
    placed_labels.append([lx1, ly1, lx1 + label_w, ly1 + label_h])
    return lx1, ly1


def draw_detections(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    """Draw color-coded bounding boxes and non-overlapping labels onto an image copy."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)

    for det in detections:
        x1, y1, x2, y2 = det["bbox_2d_pixels"]
        color = pass_color(det.get("pass_index", 1))
        overlay_draw.rectangle([x1, y1, x2, y2], fill=(*color, 35))

    annotated = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(annotated)

    w, h = annotated.size
    stroke = max(2, round(min(w, h) * 0.003))
    font_size = max(14, round(min(w, h) * 0.018))
    font = load_font(font_size)
    pad = max(3, round(font_size * 0.22))
    placed_labels: list[list[int]] = []

    for idx, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = det["bbox_2d_pixels"]
        pidx = det.get("pass_index", 1)
        color = pass_color(pidx)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

        label_text = f"#{idx} P{pidx}"
        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        tw = text_bbox[2] - text_bbox[0]
        if tw > (x2 - x1) * 1.4:
            label_text = f"#{idx}"
            text_bbox = draw.textbbox((0, 0), label_text, font=font)
            tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]

        lx, ly = _place_label(
            box=[x1, y1, x2, y2],
            label_w=tw + 2 * pad,
            label_h=th + 2 * pad,
            img_w=w,
            img_h=h,
            placed_labels=placed_labels,
        )
        draw.rectangle([lx, ly, lx + tw + 2 * pad, ly + th + 2 * pad], fill=color)
        draw.text((lx + pad, ly + pad - text_bbox[1]), label_text, fill=(0, 0, 0), font=font)

    return annotated


def draw_pyramid_debug(
    image: Image.Image,
    crops: list[dict[str, Any]],
    detections: list[dict[str, Any]],
) -> Image.Image:
    """Draw detections plus numbered nested crop rectangles for debugging."""
    canvas = draw_detections(image, detections)
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    font = load_font(max(14, round(min(w, h) * 0.015)))

    for crop in crops:
        pidx = crop["pass_index"]
        if pidx == 1:
            continue
        x1, y1, x2, y2 = crop["crop_box_pixels"]
        color = pass_color(pidx)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        tag = f"P{pidx} {crop['crop_size']['width']}x{crop['crop_size']['height']}"
        tb = draw.textbbox((0, 0), tag, font=font)
        draw.rectangle([x1, y1, x1 + (tb[2] - tb[0]) + 8, y1 + (tb[3] - tb[1]) + 6], fill=color)
        draw.text((x1 + 4, y1 + 3 - tb[1]), tag, fill=(0, 0, 0), font=font)

    return canvas
