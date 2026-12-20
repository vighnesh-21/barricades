"""Visualization helpers for annotated bounding boxes and zoom-pyramid overlays."""

from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import BARRIER_LABELS, LABEL_COLORS, PASS_COLORS, SHORT_LABELS
from .geometry import intersection_area


def pass_color(pass_index: int) -> tuple[int, int, int]:
    """Return a consistent RGB color for a 1-based pass index."""
    return PASS_COLORS[(pass_index - 1) % len(PASS_COLORS)]


def label_color(label: str) -> tuple[int, int, int]:
    """Return a consistent RGB color for a barrier class label."""
    return LABEL_COLORS.get(label, (255, 255, 255))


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


def _draw_legend(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    """Draw a compact top-right legend showing per-class counts."""
    counts = Counter(d.get("label", "unknown") for d in detections)
    entries = [(lbl, counts[lbl]) for lbl in BARRIER_LABELS if counts.get(lbl, 0) > 0]
    for lbl, cnt in counts.items():
        if lbl not in BARRIER_LABELS:
            entries.append((lbl, cnt))
    if not entries:
        return image

    w, h = image.size
    font = load_font(max(13, round(min(w, h) * 0.015)))
    swatch = max(12, round(min(w, h) * 0.014))
    pad = max(8, round(min(w, h) * 0.008))
    gap = max(5, round(pad * 0.6))

    measure_draw = ImageDraw.Draw(image)
    row_widths = []
    row_heights = []
    for lbl, cnt in entries:
        text = f"{lbl}: {cnt}"
        tb = measure_draw.textbbox((0, 0), text, font=font)
        row_widths.append(swatch + gap + (tb[2] - tb[0]))
        row_heights.append(max(swatch, tb[3] - tb[1]))

    box_w = max(row_widths) + 2 * pad
    box_h = sum(row_heights) + gap * (len(entries) - 1) + 2 * pad
    x0 = max(0, w - box_w - pad)
    y0 = pad

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=(0, 0, 0, 180))
    out = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(out)

    cy = y0 + pad
    for (lbl, cnt), rh in zip(entries, row_heights):
        color = label_color(lbl)
        sy = cy + (rh - swatch) // 2
        draw.rectangle([x0 + pad, sy, x0 + pad + swatch, sy + swatch], fill=color)
        text = f"{lbl}: {cnt}"
        tb = draw.textbbox((0, 0), text, font=font)
        ty = cy + (rh - (tb[3] - tb[1])) // 2 - tb[1]
        draw.text((x0 + pad + swatch + gap, ty), text, fill=(255, 255, 255), font=font)
        cy += rh + gap

    return out


def draw_detections(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    """Draw class-colored bounding boxes, non-overlapping labels, and a class legend."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)

    for det in detections:
        x1, y1, x2, y2 = det["bbox_2d_pixels"]
        color = label_color(det.get("label", ""))
        overlay_draw.rectangle([x1, y1, x2, y2], fill=(*color, 32))

    annotated = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(annotated)

    w, h = annotated.size
    stroke = max(2, round(min(w, h) * 0.003))
    font_size = max(13, round(min(w, h) * 0.015))
    font = load_font(font_size)
    pad = max(3, round(font_size * 0.2))
    placed_labels: list[list[int]] = []

    for idx, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = det["bbox_2d_pixels"]
        lbl = det.get("label", "barrier")
        pidx = det.get("pass_index", 1)
        color = label_color(lbl)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

        short = SHORT_LABELS.get(lbl, lbl)
        label_text = f"#{idx} {short} P{pidx}"
        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        tw = text_bbox[2] - text_bbox[0]
        if tw > (x2 - x1) * 1.4:
            label_text = f"#{idx} {short}"
            text_bbox = draw.textbbox((0, 0), label_text, font=font)
            tw = text_bbox[2] - text_bbox[0]
        if tw > (x2 - x1) * 1.5:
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

    return _draw_legend(annotated, detections)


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
