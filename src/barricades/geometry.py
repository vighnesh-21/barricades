"""Crop pyramid geometry, bounding-box normalization, and cross-pass merging."""

from typing import Any


def compute_crop_rect(
    orig_w: int,
    orig_h: int,
    center: tuple[float, float],
    scale: float,
) -> tuple[int, int, int, int]:
    """Compute a clamped crop rectangle centered around a normalized point."""
    crop_w = max(1, min(orig_w, round(orig_w * scale)))
    crop_h = max(1, min(orig_h, round(orig_h * scale)))

    cx = center[0] * orig_w
    cy = center[1] * orig_h

    x1 = round(cx - crop_w / 2)
    y1 = round(cy - crop_h / 2)
    x1 = max(0, min(orig_w - crop_w, x1))
    y1 = max(0, min(orig_h - crop_h, y1))
    return x1, y1, x1 + crop_w, y1 + crop_h


def build_pyramid_crops(
    orig_w: int,
    orig_h: int,
    num_passes: int,
    shrink: float,
    center: tuple[float, float],
    min_width: int,
    min_height: int,
) -> list[dict[str, Any]]:
    """Build nested zoom crops stopping before width or height falls below thresholds."""
    crops: list[dict[str, Any]] = []
    for i in range(num_passes):
        scale = shrink**i
        x1, y1, x2, y2 = compute_crop_rect(orig_w, orig_h, center, scale)
        cw, ch = x2 - x1, y2 - y1
        if i > 0 and (cw < min_width or ch < min_height):
            break
        crops.append(
            {
                "pass_index": i + 1,
                "scale": round(scale, 4),
                "crop_box_pixels": [x1, y1, x2, y2],
                "crop_size": {"width": cw, "height": ch},
            }
        )
    return crops


def normalize_detections(
    raw_items: list[dict[str, Any]],
    width: int,
    height: int,
    pass_index: int,
    source: str,
    crop_offset: tuple[int, int],
    full_size: tuple[int, int],
    min_box_pixels: int = 10,
) -> list[dict[str, Any]]:
    """Clamp normalized 0-1000 bboxes and map them back to full-image pixel space."""
    full_w, full_h = full_size
    ox, oy = crop_offset
    detections: list[dict[str, Any]] = []

    for item in raw_items:
        if not isinstance(item, dict) or "bbox_2d" not in item:
            continue
        bbox = item["bbox_2d"]
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
        except (TypeError, ValueError):
            continue

        x1, x2 = sorted((max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))))
        y1, y2 = sorted((max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))))
        if x2 <= x1 or y2 <= y1:
            continue

        px1 = ox + round((x1 / 1000.0) * width)
        py1 = oy + round((y1 / 1000.0) * height)
        px2 = ox + round((x2 / 1000.0) * width)
        py2 = oy + round((y2 / 1000.0) * height)

        if (px2 - px1) < min_box_pixels or (py2 - py1) < min_box_pixels:
            continue

        detections.append(
            {
                "label": str(item.get("label", "metal_barricade")),
                "pass_index": pass_index,
                "source": source,
                "bbox_2d_crop_norm_1000": [round(x1), round(y1), round(x2), round(y2)],
                "bbox_2d_norm_1000": [
                    round((px1 / full_w) * 1000),
                    round((py1 / full_h) * 1000),
                    round((px2 / full_w) * 1000),
                    round((py2 / full_h) * 1000),
                ],
                "bbox_2d_pixels": [px1, py1, px2, py2],
            }
        )
    return detections


def box_area(box: list[int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection_area(a: list[int], b: list[int]) -> int:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def box_iou(a: list[int], b: list[int]) -> float:
    inter = intersection_area(a, b)
    if inter == 0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def merge_new_detections(
    accepted: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    iou_threshold: float = 0.3,
    ioa_candidate_threshold: float = 0.5,
    ioa_accepted_threshold: float = 0.7,
) -> list[dict[str, Any]]:
    """Append candidates that do not duplicate or clip any already-accepted box."""
    newly_added: list[dict[str, Any]] = []
    for cand in candidates:
        cbox = cand["bbox_2d_pixels"]
        carea = box_area(cbox)
        if carea <= 0:
            continue

        is_dup = False
        for existing in accepted:
            ebox = existing["bbox_2d_pixels"]
            earea = box_area(ebox)
            inter = intersection_area(cbox, ebox)
            if (
                box_iou(cbox, ebox) > iou_threshold
                or (inter / carea) > ioa_candidate_threshold
                or (earea > 0 and (inter / earea) > ioa_accepted_threshold)
            ):
                is_dup = True
                break
        if is_dup:
            continue

        accepted.append(cand)
        newly_added.append(cand)

    return newly_added
