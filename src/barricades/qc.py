"""Two-stage VLM quality-control chain: verify padded crops, then refine or suppress."""

import io
import json
import time
from typing import Any

import ollama
from PIL import Image

from .config import (
    DEFAULT_QC_RELOCALIZE_PROMPT,
    DEFAULT_QC_VERIFY_PROMPT,
    QC_RELOCALIZE_SCHEMA,
    QC_VERIFY_SCHEMA,
)
from .vlm import model_supports_thinking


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
) -> tuple[bytes, tuple[int, int]]:
    """Crop the patch and resize proportionally so its longest side equals target_side."""
    crop = image.crop(crop_rect).convert("RGB")
    cw, ch = crop.size
    scale = target_side / max(cw, ch)
    resized = crop.resize(
        (max(1, round(cw * scale)), max(1, round(ch * scale))),
        Image.Resampling.LANCZOS,
    )
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), resized.size


def _chat_json(
    model: str,
    prompt: str,
    img_bytes: bytes,
    schema: dict[str, Any],
    supports_thinking: bool,
    num_ctx: int,
    num_predict: int = 192,
) -> tuple[dict[str, Any], float]:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": prompt, "images": [img_bytes]}
    ]
    options: dict[str, Any] = {
        "temperature": 0.0,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
    }
    kwargs: dict[str, Any] = {"format": schema, "options": options}
    if supports_thinking:
        messages.append({"role": "assistant", "content": "<think>\n\n</think>\n"})
        kwargs["think"] = False

    start = time.perf_counter()
    response = ollama.chat(model=model, messages=messages, **kwargs)
    elapsed = time.perf_counter() - start

    content = (response.message.content or "").strip()
    return json.loads(content), elapsed


def verify_patch(
    model: str,
    img_bytes: bytes,
    supports_thinking: bool,
    num_ctx: int,
    prompt: str = DEFAULT_QC_VERIFY_PROMPT,
) -> tuple[dict[str, Any], float]:
    """Stage 1: neutrally classify the centered object to avoid yes/no VLM bias."""
    try:
        parsed, elapsed = _chat_json(
            model=model,
            prompt=prompt,
            img_bytes=img_bytes,
            schema=QC_VERIFY_SCHEMA,
            supports_thinking=supports_thinking,
            num_ctx=num_ctx,
        )
    except (json.JSONDecodeError, ValueError, ollama.ResponseError, ConnectionError, OSError) as exc:
        return {
            "category": "unknown",
            "is_barrier": True,
            "confidence": 0.0,
            "reason": f"qc_verify_error: {exc}",
            "parse_error": True,
        }, 0.0

    category = str(parsed.get("category", "other")).strip()
    is_barrier = category == "road_barrier"
    try:
        conf = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    reason = str(parsed.get("description", parsed.get("reason", ""))).strip()
    return {
        "category": category,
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
    """Stage 2: attempt to re-localize a tighter barrier bbox inside the padded crop."""
    try:
        parsed, elapsed = _chat_json(
            model=model,
            prompt=prompt,
            img_bytes=img_bytes,
            schema=QC_RELOCALIZE_SCHEMA,
            supports_thinking=supports_thinking,
            num_ctx=num_ctx,
        )
    except (json.JSONDecodeError, ValueError, ollama.ResponseError, ConnectionError, OSError):
        return None, 0.0

    if not parsed.get("found", False):
        return None, elapsed

    bbox = parsed.get("bbox_2d")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None, elapsed
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None, elapsed

    x1, x2 = sorted((max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))))
    y1, y2 = sorted((max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))))
    if x2 <= x1 or y2 <= y1:
        return None, elapsed

    cx1, cy1, cx2, cy2 = crop_rect
    crop_w, crop_h = cx2 - cx1, cy2 - cy1
    full_w, full_h = full_size

    px1 = max(0, min(full_w, cx1 + round((x1 / 1000.0) * crop_w)))
    py1 = max(0, min(full_h, cy1 + round((y1 / 1000.0) * crop_h)))
    px2 = max(0, min(full_w, cx1 + round((x2 / 1000.0) * crop_w)))
    py2 = max(0, min(full_h, cy1 + round((y2 / 1000.0) * crop_h)))

    if (px2 - px1) < min_box_pixels or (py2 - py1) < min_box_pixels:
        return None, elapsed
    return [px1, py1, px2, py2], elapsed


def run_qc_chain(
    image: Image.Image,
    detections: list[dict[str, Any]],
    qc_model: str,
    conf_threshold: float,
    padding: float,
    target_side: int,
    num_ctx: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run Stage 1 verification and Stage 2 suppress/refine across all detections."""
    img_w, img_h = image.size
    supports_thinking = model_supports_thinking(qc_model)
    accepted: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = []
    total_elapsed = 0.0
    kept_count = 0
    refined_count = 0
    suppressed_count = 0

    print(
        f"\n[QC] Running verification with '{qc_model}' on {len(detections)} candidate(s) "
        f"(conf_threshold={conf_threshold}, padding={padding}, target_side={target_side})...",
        flush=True,
    )

    for idx, det in enumerate(detections, start=1):
        orig_box = det["bbox_2d_pixels"]
        crop_rect = padded_crop_rect(orig_box, img_w, img_h, padding)
        patch_bytes, sent_size = prepare_qc_patch(image, crop_rect, target_side)

        verify_res, v_elapsed = verify_patch(
            model=qc_model,
            img_bytes=patch_bytes,
            supports_thinking=supports_thinking,
            num_ctx=num_ctx,
        )
        total_elapsed += v_elapsed
        r_elapsed = 0.0

        qc_info: dict[str, Any] = {
            "model": qc_model,
            "category": verify_res.get("category", "unknown"),
            "is_barrier": verify_res["is_barrier"],
            "confidence": verify_res["confidence"],
            "reason": verify_res["reason"],
            "crop_box_pixels": list(crop_rect),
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
        elif verify_res["confidence"] >= conf_threshold:
            qc_info["action"] = "kept"
            updated["qc"] = qc_info
            accepted.append(updated)
            kept_count += 1
        else:
            refined_box, r_elapsed = relocalize_patch(
                model=qc_model,
                img_bytes=patch_bytes,
                crop_rect=crop_rect,
                full_size=(img_w, img_h),
                supports_thinking=supports_thinking,
                num_ctx=num_ctx,
            )
            total_elapsed += r_elapsed
            qc_info["relocalize_elapsed_seconds"] = round(r_elapsed, 2)
            if refined_box is not None:
                qc_info["action"] = "refined"
                qc_info["original_bbox_2d_pixels"] = list(orig_box)
                updated["bbox_2d_pixels"] = refined_box
                updated["bbox_2d_norm_1000"] = [
                    round((refined_box[0] / img_w) * 1000),
                    round((refined_box[1] / img_h) * 1000),
                    round((refined_box[2] / img_w) * 1000),
                    round((refined_box[3] / img_h) * 1000),
                ]
                updated["qc"] = qc_info
                accepted.append(updated)
                refined_count += 1
            else:
                qc_info["action"] = "suppressed"
                qc_info["note"] = "low confidence and relocalization found no barrier"
                updated["qc"] = qc_info
                suppressed.append(updated)
                suppressed_count += 1

        print(
            f"  [QC {idx}/{len(detections)}] is_barrier={qc_info['is_barrier']} "
            f"conf={qc_info['confidence']:.2f} -> {qc_info['action']} "
            f"({v_elapsed + r_elapsed:.2f}s)",
            flush=True,
        )

    summary = {
        "total_candidates": len(detections),
        "kept": kept_count,
        "refined": refined_count,
        "suppressed": suppressed_count,
        "elapsed_seconds": round(total_elapsed, 2),
    }
    print(
        f"[QC] Done in {summary['elapsed_seconds']:.2f}s | "
        f"kept={kept_count}, refined={refined_count}, suppressed={suppressed_count}",
        flush=True,
    )
    return accepted, suppressed, summary
