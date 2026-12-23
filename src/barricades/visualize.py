"""Visualization helpers for annotated bounding boxes and zoom-pyramid overlays."""

from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import LABEL_COLORS, PASS_COLORS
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
    """Draw a compact top-right legend showing total detections per pass."""
    if not detections:
        return image

    pass_counts = Counter(d.get("pass_index", 1) for d in detections)
    entries = [(f"barriers: {len(detections)}", None)]
    for pidx in sorted(pass_counts):
        entries.append((f"P{pidx}: {pass_counts[pidx]}", pass_color(pidx)))

    w, h = image.size
    font = load_font(max(13, round(min(w, h) * 0.015)))
    swatch = max(12, round(min(w, h) * 0.014))
    pad = max(8, round(min(w, h) * 0.008))
    gap = max(5, round(pad * 0.6))

    measure_draw = ImageDraw.Draw(image)
    row_widths = []
    row_heights = []
    for text, color in entries:
        tb = measure_draw.textbbox((0, 0), text, font=font)
        prefix = (swatch + gap) if color is not None else 0
        row_widths.append(prefix + (tb[2] - tb[0]))
        row_heights.append(max(swatch if color is not None else 0, tb[3] - tb[1]))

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
    for (text, color), rh in zip(entries, row_heights):
        tx = x0 + pad
        if color is not None:
            sy = cy + (rh - swatch) // 2
            draw.rectangle([tx, sy, tx + swatch, sy + swatch], fill=color)
            tx += swatch + gap
        tb = draw.textbbox((0, 0), text, font=font)
        ty = cy + (rh - (tb[3] - tb[1])) // 2 - tb[1]
        draw.text((tx, ty), text, fill=(255, 255, 255), font=font)
        cy += rh + gap

    return out


def draw_detections(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    """Draw pass-colored bounding boxes, non-overlapping labels, and a count legend."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)

    for det in detections:
        x1, y1, x2, y2 = det["bbox_2d_pixels"]
        color = pass_color(det.get("pass_index", 1))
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
        obj_id = det.get("object_id", idx)
        x1, y1, x2, y2 = det["bbox_2d_pixels"]
        pidx = det.get("pass_index", 1)
        color = pass_color(pidx)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

        label_text = f"#{obj_id} P{pidx}"
        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        tw = text_bbox[2] - text_bbox[0]
        if tw > (x2 - x1) * 1.5:
            label_text = f"#{obj_id}"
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


def save_level_debug(
    full_image: Image.Image,
    crop_image: Image.Image,
    crop_box_pixels: list[int],
    raw_detections: list[dict[str, Any]],
    pass_index: int,
    debug_dir: Path,
) -> tuple[Path, Path]:
    """Save raw pre-merge detections for one pass on both the crop and full frame."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    ox, oy, cx2, cy2 = crop_box_pixels

    local_dets: list[dict[str, Any]] = []
    for idx, det in enumerate(raw_detections, start=1):
        px1, py1, px2, py2 = det["bbox_2d_pixels"]
        local_dets.append(
            {
                **det,
                "object_id": idx,
                "bbox_2d_pixels": [px1 - ox, py1 - oy, px2 - ox, py2 - oy],
            }
        )
    full_dets = [{**det, "object_id": idx} for idx, det in enumerate(raw_detections, start=1)]

    crop_out = debug_dir / f"p{pass_index:02d}_crop.png"
    draw_detections(crop_image, local_dets).save(crop_out)

    full_canvas = draw_detections(full_image, full_dets)
    if pass_index > 1:
        draw = ImageDraw.Draw(full_canvas)
        color = pass_color(pass_index)
        stroke = max(2, round(min(full_canvas.size) * 0.002))
        draw.rectangle([ox, oy, cx2, cy2], outline=color, width=stroke)
    full_out = debug_dir / f"p{pass_index:02d}_full.png"
    full_canvas.save(full_out)
    return crop_out, full_out


def draw_qc_debug(
    image: Image.Image,
    accepted: list[dict[str, Any]],
    suppressed: list[dict[str, Any]],
) -> Image.Image:
    """Visualize QC outcomes: green=kept, amber=refined, cyan=split, red X=suppressed."""
    action_colors = {
        "kept": (0, 230, 118),
        "refined": (255, 196, 0),
        "split": (0, 212, 255),
        "suppressed": (255, 68, 68),
    }

    all_items = [(d, d.get("qc", {}).get("action", "kept")) for d in accepted] + [
        (d, "suppressed") for d in suppressed
    ]

    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for det, action in all_items:
        color = action_colors.get(action, (255, 255, 255))
        od.rectangle(det["bbox_2d_pixels"], fill=(*color, 38))

    out = Image.alpha_composite(base, overlay).convert("RGB")
    draw = ImageDraw.Draw(out)
    w, h = out.size
    stroke = max(2, round(min(w, h) * 0.003))
    font_size = max(13, round(min(w, h) * 0.015))
    font = load_font(font_size)
    pad = max(3, round(font_size * 0.2))
    placed_labels: list[list[int]] = []
    drawn_origins: set[tuple[int, int, int, int]] = set()

    for idx, (det, action) in enumerate(all_items, start=1):
        obj_id = det.get("object_id", idx)
        box = det["bbox_2d_pixels"]
        x1, y1, x2, y2 = box
        qc = det.get("qc", {})
        color = action_colors.get(action, (255, 255, 255))

        if action in ("refined", "split") and "original_bbox_2d_pixels" in qc:
            orig_t = tuple(qc["original_bbox_2d_pixels"])
            if orig_t not in drawn_origins:
                origin_color = (255, 0, 255) if action == "split" else (0, 212, 255)
                draw.rectangle(list(orig_t), outline=origin_color, width=max(1, stroke - 1))
                drawn_origins.add(orig_t)

        draw.rectangle(box, outline=color, width=stroke)
        if action == "suppressed":
            draw.line([x1, y1, x2, y2], fill=color, width=max(2, stroke - 1))
            draw.line([x1, y2, x2, y1], fill=color, width=max(2, stroke - 1))

        conf = qc.get("confidence", 0.0)
        suffix = {"kept": "", "refined": " ref", "split": " split", "suppressed": " x"}.get(action, "")
        label_text = f"#{obj_id} {conf:.2f}{suffix}"
        tb = draw.textbbox((0, 0), label_text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        lx, ly = _place_label(box, tw + 2 * pad, th + 2 * pad, w, h, placed_labels)
        draw.rectangle([lx, ly, lx + tw + 2 * pad, ly + th + 2 * pad], fill=color)
        draw.text((lx + pad, ly + pad - tb[1]), label_text, fill=(0, 0, 0), font=font)

    counts = {
        "kept": sum(1 for _, a in all_items if a == "kept"),
        "refined": sum(1 for _, a in all_items if a == "refined"),
        "split": sum(1 for _, a in all_items if a == "split"),
        "suppressed": sum(1 for _, a in all_items if a == "suppressed"),
    }
    legend_entries = [
        (f"QC kept: {counts['kept']}", action_colors["kept"]),
        (f"QC refined: {counts['refined']}", action_colors["refined"]),
        (f"QC split: {counts['split']}", action_colors["split"]),
        (f"QC suppressed: {counts['suppressed']}", action_colors["suppressed"]),
    ]
    swatch = max(12, round(min(w, h) * 0.014))
    lpad = max(8, round(min(w, h) * 0.008))
    gap = max(5, round(lpad * 0.6))
    widths, heights = [], []
    for text, _ in legend_entries:
        tb = draw.textbbox((0, 0), text, font=font)
        widths.append(swatch + gap + (tb[2] - tb[0]))
        heights.append(max(swatch, tb[3] - tb[1]))

    bx_w = max(widths) + 2 * lpad
    bx_h = sum(heights) + gap * (len(legend_entries) - 1) + 2 * lpad
    x0, y0 = max(0, w - bx_w - lpad), lpad
    lo = Image.new("RGBA", out.size, (0, 0, 0, 0))
    ImageDraw.Draw(lo).rectangle([x0, y0, x0 + bx_w, y0 + bx_h], fill=(0, 0, 0, 185))
    out = Image.alpha_composite(out.convert("RGBA"), lo).convert("RGB")
    draw = ImageDraw.Draw(out)
    cy = y0 + lpad
    for (text, color), rh in zip(legend_entries, heights):
        sy = cy + (rh - swatch) // 2
        draw.rectangle([x0 + lpad, sy, x0 + lpad + swatch, sy + swatch], fill=color)
        tb = draw.textbbox((0, 0), text, font=font)
        ty = cy + (rh - (tb[3] - tb[1])) // 2 - tb[1]
        draw.text((x0 + lpad + swatch + gap, ty), text, fill=(255, 255, 255), font=font)
        cy += rh + gap
    return out
