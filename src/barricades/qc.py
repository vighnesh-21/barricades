"""Two-stage VLM quality-control chain with box-overlay diagnosis and smart routing."""

import io
import json
import time
from typing import Any

import ollama
from PIL import Image, ImageDraw

from .config import (
    DEFAULT_QC_GLOBAL_MAX_SIDE,
    DEFAULT_QC_RELOCALIZE_PROMPT,
    DEFAULT_QC_SPLIT_PROMPT,
    DEFAULT_QC_TIGHTEN_MAX_RATIO,
    DEFAULT_QC_TIGHTEN_MIN_CONTAINMENT,
    DEFAULT_QC_TIGHTEN_MIN_RATIO,
    DEFAULT_QC_TIGHTEN_PADDING,
    DEFAULT_QC_TIGHTEN_PROMPT,
    DEFAULT_QC_VERIFY_PROMPT,
    QC_RELOCALIZE_SCHEMA,
    QC_SPLIT_SCHEMA,
    QC_VERIFY_SCHEMA,
)
from .geometry import box_area, box_iou, intersection_area
from .vlm import model_supports_thinking

OVERLAY_COLOR = (255, 0, 255)  # Bright magenta candidate box for Stage 1 diagnosis


def padded_crop_rect(
    box: list[int],
    img_w: int,
    img_h: int,
    padding: float,
    min_pad_px: int = 16,
) -> tuple[int, int, int, int]:
    """Expand a pixel bbox by a relative padding ratio, clamped to image bounds."""
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = max(min_pad_px, round(bw * padding))
    pad_y = max(min_pad_px, round(bh * padding))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(img_w, x2 + pad_x)
    cy2 = min(img_h, y2 + pad_y)
    return cx1, cy1, cx2, cy2


def prepare_qc_patch(
    image: Image.Image,
    crop_rect: tuple[int, int, int, int],
    target_side: int,
    draw_box: list[int] | None = None,
) -> tuple[bytes, tuple[int, int]]:
    """Crop the patch, optionally overlay the candidate box, and resize longest side."""
    crop = image.crop(crop_rect).convert("RGB")
    cw, ch = crop.size
    scale = target_side / max(cw, ch)
    resized = crop.resize(
        (max(1, round(cw * scale)), max(1, round(ch * scale))),
        Image.Resampling.LANCZOS,
    )

    if draw_box is not None:
        cx1, cy1, _, _ = crop_rect
        rx1 = max(0, min(resized.size[0] - 1, round((draw_box[0] - cx1) * scale)))
        ry1 = max(0, min(resized.size[1] - 1, round((draw_box[1] - cy1) * scale)))
        rx2 = max(0, min(resized.size[0] - 1, round((draw_box[2] - cx1) * scale)))
        ry2 = max(0, min(resized.size[1] - 1, round((draw_box[3] - cy1) * scale)))
        if rx2 > rx1 and ry2 > ry1:
            stroke = max(2, round(min(resized.size) * 0.008))
            ImageDraw.Draw(resized).rectangle([rx1, ry1, rx2, ry2], outline=OVERLAY_COLOR, width=stroke)

    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), resized.size


def prepare_qc_global_view(
    image: Image.Image,
    draw_box: list[int],
    max_side: int = DEFAULT_QC_GLOBAL_MAX_SIDE,
) -> tuple[bytes, tuple[int, int]]:
    """Build a downscaled full-scene copy with the candidate box drawn for global context."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if max_side > 0 and max(w, h) > max_side:
        scale = max_side / max(w, h)
        resized = rgb.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            Image.Resampling.LANCZOS,
        )
    else:
        scale = 1.0
        resized = rgb.copy()

    rx1 = max(0, min(resized.size[0] - 1, round(draw_box[0] * scale)))
    ry1 = max(0, min(resized.size[1] - 1, round(draw_box[1] * scale)))
    rx2 = max(0, min(resized.size[0] - 1, round(draw_box[2] * scale)))
    ry2 = max(0, min(resized.size[1] - 1, round(draw_box[3] * scale)))
    if rx2 > rx1 and ry2 > ry1:
        stroke = max(2, round(min(resized.size) * 0.006))
        ImageDraw.Draw(resized).rectangle([rx1, ry1, rx2, ry2], outline=OVERLAY_COLOR, width=stroke)

    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=88)
    return buf.getvalue(), resized.size


def _map_norm_box_to_full(
    bbox: Any,
    crop_rect: tuple[int, int, int, int],
    full_size: tuple[int, int],
    min_box_pixels: int = 10,
) -> list[int] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None

    x1, x2 = sorted((max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))))
    y1, y2 = sorted((max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))))
    if x2 <= x1 or y2 <= y1:
        return None

    cx1, cy1, cx2, cy2 = crop_rect
    crop_w, crop_h = cx2 - cx1, cy2 - cy1
    full_w, full_h = full_size

    px1 = max(0, min(full_w, cx1 + round((x1 / 1000.0) * crop_w)))
    py1 = max(0, min(full_h, cy1 + round((y1 / 1000.0) * crop_h)))
    px2 = max(0, min(full_w, cx1 + round((x2 / 1000.0) * crop_w)))
    py2 = max(0, min(full_h, cy1 + round((y2 / 1000.0) * crop_h)))

    if (px2 - px1) < min_box_pixels or (py2 - py1) < min_box_pixels:
        return None
    return [px1, py1, px2, py2]


def _full_norm_from_pixels(box: list[int], full_size: tuple[int, int]) -> list[int]:
    full_w, full_h = full_size
    return [
        round((box[0] / full_w) * 1000),
        round((box[1] / full_h) * 1000),
        round((box[2] / full_w) * 1000),
        round((box[3] / full_h) * 1000),
    ]


def _dedup_boxes(boxes: list[list[int]], iou_threshold: float = 0.45) -> list[list[int]]:
    kept: list[list[int]] = []
    for box in boxes:
        if all(box_iou(box, prev) <= iou_threshold for prev in kept):
            kept.append(box)
    return kept


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating Markdown code fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}")
    return parsed


def _chat_json(
    model: str,
    prompt: str,
    images: list[bytes],
    schema: dict[str, Any],
    supports_thinking: bool,
    num_ctx: int,
    num_predict: int = 256,
) -> tuple[dict[str, Any], float]:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": prompt, "images": images}
    ]
    base_kwargs: dict[str, Any] = {}
    if supports_thinking:
        messages.append({"role": "assistant", "content": "<think>\n\n</think>\n"})
        base_kwargs["think"] = False

    # Try strict JSON schema first; on HTTP 500 / token-repeat / llama.cpp GBNF
    # grammar-stack crashes, fall back to simpler format="json" and then plain text.
    attempts: list[tuple[dict[str, Any], Any]] = [
        ({"temperature": 0.1, "repeat_penalty": 1.08, "repeat_last_n": 128}, schema),
        ({"temperature": 0.2, "repeat_penalty": 1.08, "repeat_last_n": 128}, "json"),
        ({"temperature": 0.3, "repeat_penalty": 1.15, "repeat_last_n": 128}, None),
    ]

    total_elapsed = 0.0
    last_exc: Exception | None = None
    for attempt_idx, (sampling, fmt) in enumerate(attempts):
        options: dict[str, Any] = {
            **sampling,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        kwargs = dict(base_kwargs)
        if fmt is not None:
            kwargs["format"] = fmt
        start = time.perf_counter()
        try:
            response = ollama.chat(model=model, messages=messages, options=options, **kwargs)
        except ollama.ResponseError as exc:
            total_elapsed += time.perf_counter() - start
            last_exc = exc
            msg = str(exc).lower()
            is_retryable = (
                "repeat" in msg
                or "grammar" in msg
                or getattr(exc, "status_code", None) == 500
            )
            if attempt_idx < len(attempts) - 1 and is_retryable:
                continue
            raise
        total_elapsed += time.perf_counter() - start
        content = (response.message.content or "").strip()
        try:
            return _parse_json_object(content), total_elapsed
        except (json.JSONDecodeError, ValueError) as exc:
            last_exc = exc
            if attempt_idx < len(attempts) - 1:
                continue
            raise

    assert last_exc is not None
    raise last_exc


def verify_patch(
    model: str,
    img_bytes: bytes,
    supports_thinking: bool,
    num_ctx: int,
    global_img_bytes: bytes | None = None,
    prompt: str = DEFAULT_QC_VERIFY_PROMPT,
) -> tuple[dict[str, Any], float]:
    """Stage 1: diagnose category, count, and box_fit using global + close-up views."""
    images = [global_img_bytes, img_bytes] if global_img_bytes is not None else [img_bytes]
    verify_ctx = max(num_ctx, 3072) if global_img_bytes is not None else num_ctx
    try:
        parsed, elapsed = _chat_json(
            model=model,
            prompt=prompt,
            images=images,
            schema=QC_VERIFY_SCHEMA,
            supports_thinking=supports_thinking,
            num_ctx=verify_ctx,
            num_predict=160,
        )
    except (json.JSONDecodeError, ValueError, ollama.ResponseError, ConnectionError, OSError) as exc:
        return {
            "category": "unknown",
            "count": "single",
            "box_fit": "tight",
            "is_barrier": True,
            "confidence": 0.0,
            "reason": f"qc_verify_error: {exc}",
            "parse_error": True,
        }, 0.0

    category = str(parsed.get("category", "other")).strip()
    count = str(parsed.get("count", "single")).strip()
    box_fit = str(parsed.get("box_fit", "tight")).strip()
    is_barrier = category == "road_barrier" and count != "none"
    try:
        conf = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    reason = str(parsed.get("description", parsed.get("reason", ""))).strip()
    return {
        "category": category,
        "count": count,
        "box_fit": box_fit,
        "is_barrier": is_barrier,
        "confidence": round(conf, 4),
        "reason": reason,
    }, elapsed


def relocalize_patch(
    model: str,
    img_bytes: bytes,
    crop_rect: tuple[int, int, int, int],
    full_size: tuple[int, int],
    supports_thinking: bool,
    num_ctx: int,
    prompt: str = DEFAULT_QC_RELOCALIZE_PROMPT,
    min_box_pixels: int = 10,
) -> tuple[list[int] | None, float]:
    """Stage 2: re-localize a single tight barrier bbox inside an unannotated crop."""
    try:
        parsed, elapsed = _chat_json(
            model=model,
            prompt=prompt,
            images=[img_bytes],
            schema=QC_RELOCALIZE_SCHEMA,
            supports_thinking=supports_thinking,
            num_ctx=num_ctx,
        )
    except (json.JSONDecodeError, ValueError, ollama.ResponseError, ConnectionError, OSError):
        return None, 0.0

    if not parsed.get("found", False):
        return None, elapsed

    return _map_norm_box_to_full(parsed.get("bbox_2d"), crop_rect, full_size, min_box_pixels), elapsed


def split_patch(
    model: str,
    img_bytes: bytes,
    crop_rect: tuple[int, int, int, int],
    full_size: tuple[int, int],
    supports_thinking: bool,
    num_ctx: int,
    prompt: str = DEFAULT_QC_SPLIT_PROMPT,
    min_box_pixels: int = 10,
) -> tuple[list[list[int]], float]:
    """Stage 2: split a merged row into individual barrier boxes inside an unannotated crop."""
    try:
        parsed, elapsed = _chat_json(
            model=model,
            prompt=prompt,
            images=[img_bytes],
            schema=QC_SPLIT_SCHEMA,
            supports_thinking=supports_thinking,
            num_ctx=num_ctx,
            num_predict=512,
        )
    except (json.JSONDecodeError, ValueError, ollama.ResponseError, ConnectionError, OSError):
        return [], 0.0

    raw_boxes = parsed.get("boxes", [])
    mapped: list[list[int]] = []
    if isinstance(raw_boxes, list):
        for entry in raw_boxes:
            if not isinstance(entry, dict):
                continue
            box = _map_norm_box_to_full(entry.get("bbox_2d"), crop_rect, full_size, min_box_pixels)
            if box is not None:
                mapped.append(box)
    return _dedup_boxes(mapped), elapsed


def _is_sane_refinement(orig_box: list[int], new_box: list[int], box_fit: str) -> bool:
    orig_area = max(1, box_area(orig_box))
    new_area = box_area(new_box)
    ratio = new_area / orig_area
    if box_fit == "too_loose":
        return 0.15 <= ratio <= 1.15
    if box_fit == "clipped":
        return 0.50 <= ratio <= 4.0
    return 0.15 <= ratio <= 3.0


def _is_sane_tightening(
    orig_box: list[int],
    new_box: list[int],
    min_ratio: float = DEFAULT_QC_TIGHTEN_MIN_RATIO,
    max_ratio: float = DEFAULT_QC_TIGHTEN_MAX_RATIO,
    min_containment: float = DEFAULT_QC_TIGHTEN_MIN_CONTAINMENT,
) -> bool:
    """Accept a tightened box only if it trims meaningful margin without drifting/collapsing."""
    orig_area = max(1, box_area(orig_box))
    new_area = max(1, box_area(new_box))
    ratio = new_area / orig_area
    if not (min_ratio <= ratio <= max_ratio):
        return False
    containment = intersection_area(orig_box, new_box) / new_area
    return containment >= min_containment


def tighten_box(
    image: Image.Image,
    orig_box: list[int],
    model: str,
    target_side: int,
    supports_thinking: bool,
    num_ctx: int,
    padding: float = DEFAULT_QC_TIGHTEN_PADDING,
    prompt: str = DEFAULT_QC_TIGHTEN_PROMPT,
) -> tuple[list[int] | None, float, tuple[int, int, int, int]]:
    """Run a focused edge-hugging tighten pass on a minimally padded unannotated crop."""
    img_w, img_h = image.size
    tight_rect = padded_crop_rect(orig_box, img_w, img_h, padding, min_pad_px=8)
    clean_bytes, _ = prepare_qc_patch(image, tight_rect, target_side, draw_box=None)
    new_box, elapsed = relocalize_patch(
        model=model,
        img_bytes=clean_bytes,
        crop_rect=tight_rect,
        full_size=(img_w, img_h),
        supports_thinking=supports_thinking,
        num_ctx=num_ctx,
        prompt=prompt,
    )
    return new_box, elapsed, tight_rect


def run_qc_chain(
    image: Image.Image,
    detections: list[dict[str, Any]],
    qc_model: str,
    conf_threshold: float,
    padding: float,
    target_side: int,
    num_ctx: int,
    always_tighten: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Stage 1 box-overlay diagnosis and Stage 2 suppress/split/expand/tighten routing."""
    img_w, img_h = image.size
    full_size = (img_w, img_h)
    supports_thinking = model_supports_thinking(qc_model)
    accepted: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    total_elapsed = 0.0
    kept_count = 0
    refined_count = 0
    split_count = 0
    suppressed_count = 0

    print(
        f"\n[QC] Running verification with '{qc_model}' on {len(detections)} candidate(s) "
        f"(conf_threshold={conf_threshold}, padding={padding}, target_side={target_side})...",
        flush=True,
    )

    for idx, det in enumerate(detections, start=1):
        orig_box = det["bbox_2d_pixels"]
        crop_rect = padded_crop_rect(orig_box, img_w, img_h, padding)
        global_bytes, global_size = prepare_qc_global_view(image, draw_box=orig_box)
        diag_bytes, sent_size = prepare_qc_patch(image, crop_rect, target_side, draw_box=orig_box)

        verify_res, v_elapsed = verify_patch(
            model=qc_model,
            img_bytes=diag_bytes,
            global_img_bytes=global_bytes,
            supports_thinking=supports_thinking,
            num_ctx=num_ctx,
        )
        total_elapsed += v_elapsed
        s2_elapsed = 0.0

        qc_info: dict[str, Any] = {
            "model": qc_model,
            "category": verify_res.get("category", "unknown"),
            "count": verify_res.get("count", "single"),
            "box_fit": verify_res.get("box_fit", "tight"),
            "is_barrier": verify_res["is_barrier"],
            "confidence": verify_res["confidence"],
            "reason": verify_res["reason"],
            "crop_box_pixels": list(crop_rect),
            "global_sent_size": {"width": global_size[0], "height": global_size[1]},
            "patch_sent_size": {"width": sent_size[0], "height": sent_size[1]},
            "verify_elapsed_seconds": round(v_elapsed, 2),
        }

        updated = dict(det)
        if verify_res.get("parse_error"):
            qc_info["action"] = "kept"
            qc_info["note"] = "kept due to QC verify error"
            updated["qc"] = qc_info
            accepted.append(updated)
            kept_count += 1
        elif not verify_res["is_barrier"]:
            qc_info["action"] = "suppressed"
            updated["qc"] = qc_info
            suppressed.append(updated)
            suppressed_count += 1
        elif qc_info["count"] == "multiple":
            clean_bytes, _ = prepare_qc_patch(image, crop_rect, target_side, draw_box=None)
            split_boxes, s2_elapsed = split_patch(
                model=qc_model,
                img_bytes=clean_bytes,
                crop_rect=crop_rect,
                full_size=full_size,
                supports_thinking=supports_thinking,
                num_ctx=num_ctx,
            )
            total_elapsed += s2_elapsed
            qc_info["stage2_elapsed_seconds"] = round(s2_elapsed, 2)
            if len(split_boxes) >= 2:
                split_count += 1
                for sbox in split_boxes:
                    child = dict(det)
                    child["bbox_2d_pixels"] = sbox
                    child["bbox_2d_norm_1000"] = _full_norm_from_pixels(sbox, full_size)
                    child["qc"] = {
                        **qc_info,
                        "action": "split",
                        "original_bbox_2d_pixels": list(orig_box),
                        "split_count": len(split_boxes),
                    }
                    accepted.append(child)
                qc_info["action"] = "split"
                qc_info["split_count"] = len(split_boxes)
            elif len(split_boxes) == 1:
                new_box = split_boxes[0]
                qc_info["action"] = "refined"
                qc_info["original_bbox_2d_pixels"] = list(orig_box)
                updated["bbox_2d_pixels"] = new_box
                updated["bbox_2d_norm_1000"] = _full_norm_from_pixels(new_box, full_size)
                updated["qc"] = qc_info
                accepted.append(updated)
                refined_count += 1
            else:
                qc_info["action"] = "kept"
                qc_info["note"] = "multiple detected but split returned no valid boxes"
                updated["qc"] = qc_info
                accepted.append(updated)
                kept_count += 1
        elif qc_info["box_fit"] in ("clipped", "too_loose") or verify_res["confidence"] < conf_threshold:
            fit = qc_info["box_fit"]
            if fit == "clipped":
                # Expand padding so the missing half of the barrier is visible before re-localizing.
                s2_padding = min(1.0, max(0.75, padding * 2.0))
                s2_crop_rect = padded_crop_rect(orig_box, img_w, img_h, s2_padding)
                route = "expand"
            else:
                s2_crop_rect = crop_rect
                route = "tighten" if fit == "too_loose" else "relocalize"

            clean_bytes, _ = prepare_qc_patch(image, s2_crop_rect, target_side, draw_box=None)
            refined_box, s2_elapsed = relocalize_patch(
                model=qc_model,
                img_bytes=clean_bytes,
                crop_rect=s2_crop_rect,
                full_size=full_size,
                supports_thinking=supports_thinking,
                num_ctx=num_ctx,
            )
            total_elapsed += s2_elapsed
            qc_info["route"] = route
            qc_info["stage2_crop_box_pixels"] = list(s2_crop_rect)
            qc_info["stage2_elapsed_seconds"] = round(s2_elapsed, 2)

            if refined_box is not None and _is_sane_refinement(orig_box, refined_box, fit):
                qc_info["action"] = "refined"
                qc_info["original_bbox_2d_pixels"] = list(orig_box)
                updated["bbox_2d_pixels"] = refined_box
                updated["bbox_2d_norm_1000"] = _full_norm_from_pixels(refined_box, full_size)
                updated["qc"] = qc_info
                accepted.append(updated)
                refined_count += 1
            elif verify_res["confidence"] < conf_threshold and refined_box is None:
                qc_info["action"] = "suppressed"
                qc_info["note"] = "low confidence and relocalization found no barrier"
                updated["qc"] = qc_info
                suppressed.append(updated)
                suppressed_count += 1
            else:
                qc_info["action"] = "kept"
                qc_info["note"] = f"{route} skipped (invalid or out-of-range refinement)"
                updated["qc"] = qc_info
                accepted.append(updated)
                kept_count += 1
        elif always_tighten:
            tight_box, s2_elapsed, tight_rect = tighten_box(
                image=image,
                orig_box=orig_box,
                model=qc_model,
                target_side=target_side,
                supports_thinking=supports_thinking,
                num_ctx=num_ctx,
            )
            total_elapsed += s2_elapsed
            qc_info["route"] = "tighten"
            qc_info["stage2_crop_box_pixels"] = list(tight_rect)
            qc_info["stage2_elapsed_seconds"] = round(s2_elapsed, 2)
            if tight_box is not None:
                ratio = round(box_area(tight_box) / max(1, box_area(orig_box)), 3)
                qc_info["tighten_area_ratio"] = ratio
            if tight_box is not None and _is_sane_tightening(orig_box, tight_box):
                qc_info["action"] = "refined"
                qc_info["original_bbox_2d_pixels"] = list(orig_box)
                updated["bbox_2d_pixels"] = tight_box
                updated["bbox_2d_norm_1000"] = _full_norm_from_pixels(tight_box, full_size)
                updated["qc"] = qc_info
                accepted.append(updated)
                refined_count += 1
            else:
                qc_info["action"] = "kept"
                qc_info["note"] = "already tight or tightening outside safety bounds"
                updated["qc"] = qc_info
                accepted.append(updated)
                kept_count += 1
        else:
            qc_info["action"] = "kept"
            updated["qc"] = qc_info
            accepted.append(updated)
            kept_count += 1

        print(
            f"  [QC {idx}/{len(detections)}] cat={qc_info['category']} count={qc_info['count']} "
            f"fit={qc_info['box_fit']} conf={qc_info['confidence']:.2f} -> {qc_info['action']} "
            f"({v_elapsed + s2_elapsed:.2f}s)",
            flush=True,
        )

    summary = {
        "total_candidates": len(detections),
        "output_detections": len(accepted),
        "kept": kept_count,
        "refined": refined_count,
        "split": split_count,
        "suppressed": suppressed_count,
        "elapsed_seconds": round(total_elapsed, 2),
    }
    print(
        f"[QC] Done in {summary['elapsed_seconds']:.2f}s | "
        f"kept={kept_count}, refined={refined_count}, split={split_count}, suppressed={suppressed_count} "
        f"(final={len(accepted)})",
        flush=True,
    )
    return accepted, suppressed, summary
