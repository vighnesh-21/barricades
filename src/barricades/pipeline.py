"""Orchestration for progressive multi-pass metal barricade detection."""

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .config import DetectionConfig
from .geometry import build_pyramid_crops, merge_new_detections
from .qc import run_qc_chain
from .visualize import draw_detections, draw_pyramid_debug, draw_qc_debug, save_level_debug
from .vlm import ensure_model, run_vlm_pass


def model_slug(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name)


def _assign_object_ids(
    accepted: list[dict[str, Any]],
    suppressed: list[dict[str, Any]] | None = None,
) -> None:
    """Assign 1-based object_id values matching the #N labels drawn on output images."""
    idx = 1
    for det in accepted:
        det["object_id"] = idx
        idx += 1
    if suppressed:
        for det in suppressed:
            det["object_id"] = idx
            idx += 1


def save_outputs(
    image: Image.Image,
    crops: list[dict[str, Any]],
    accepted: list[dict[str, Any]],
    passes: list[dict[str, Any]],
    out_image: Path,
    out_json: Path,
    debug_image: Path | None,
    config_dict: dict[str, Any],
) -> None:
    """Persist annotated image, JSON metadata, and optional pyramid debug overlay."""
    _assign_object_ids(accepted)
    total_elapsed = round(sum(p["elapsed_seconds"] for p in passes), 2)
    payload = {
        **config_dict,
        "total_elapsed_seconds": total_elapsed,
        "completed_passes": len(passes),
        "planned_passes": len(crops),
        "num_detections": len(accepted),
        "detections": accepted,
        "passes": passes,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    draw_detections(image, accepted).save(out_image)
    if debug_image is not None:
        draw_pyramid_debug(image, crops, accepted).save(debug_image)


def _save_qc_outputs(
    image: Image.Image,
    crops: list[dict[str, Any]],
    accepted: list[dict[str, Any]],
    suppressed: list[dict[str, Any]],
    passes: list[dict[str, Any]],
    out_image: Path,
    out_json: Path,
    debug_image: Path | None,
    qc_debug_image: Path,
    config: DetectionConfig,
    config_dict: dict[str, Any],
    qc_summary: dict[str, Any],
) -> None:
    _assign_object_ids(accepted, suppressed)
    det_elapsed = sum(p["elapsed_seconds"] for p in passes)
    payload = {
        **config_dict,
        "total_elapsed_seconds": round(det_elapsed + qc_summary["elapsed_seconds"], 2),
        "detection_elapsed_seconds": round(det_elapsed, 2),
        "completed_passes": len(passes),
        "planned_passes": len(crops),
        "num_detections": len(accepted),
        "qc_enabled": True,
        "qc_model": config.qc_model,
        "qc_conf_threshold": config.qc_conf_threshold,
        "qc_padding": config.qc_padding,
        "qc_target_side": config.qc_target_side,
        "qc_summary": qc_summary,
        "detections": accepted,
        "suppressed_detections": suppressed,
        "passes": passes,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    draw_detections(image, accepted).save(out_image)
    if debug_image is not None:
        draw_pyramid_debug(image, crops, accepted).save(debug_image)
    draw_qc_debug(image, accepted, suppressed).save(qc_debug_image)


def format_summary_table(passes: list[dict[str, Any]]) -> str:
    lines = [
        f"{'Pass':<6}{'Scale':<8}{'Crop':<13}{'Sent':<12}{'Time':<10}{'Raw':<5}{'New':<5}",
    ]
    for p in passes:
        crop_s = f"{p['image_size']['width']}x{p['image_size']['height']}"
        sent_s = f"{p['model_input_size']['width']}x{p['model_input_size']['height']}"
        time_s = f"{p['elapsed_seconds']:.2f}s"
        lines.append(
            f"P{p['pass_index']:<5}{p['scale']:<8.3f}{crop_s:<13}{sent_s:<12}"
            f"{time_s:<10}{p['raw_num_detections']:<5}{p['new_num_detections']:<5}"
        )
    return "\n".join(lines)


def run_detection(config: DetectionConfig) -> tuple[Path, Path]:
    """Run progressive zoom-pyramid detection for the given configuration."""
    if not config.image_path.exists():
        raise FileNotFoundError(f"Image not found: {config.image_path}")

    ensure_model(config.model)

    image = ImageOps.exif_transpose(Image.open(config.image_path))
    orig_w, orig_h = image.size

    crops = build_pyramid_crops(
        orig_w=orig_w,
        orig_h=orig_h,
        num_passes=config.num_passes,
        shrink=config.shrink,
        center=config.center,
        min_width=config.min_width,
        min_height=config.min_height,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    slug = model_slug(config.model)
    stem = config.image_path.stem
    out_image = config.output_dir / f"{stem}_{slug}_{len(crops)}pass.png"
    out_json = config.output_dir / f"{stem}_{slug}_{len(crops)}pass.json"
    debug_image = (
        config.output_dir / f"{stem}_{slug}_pyramid_debug.png" if config.save_debug else None
    )
    level_debug_dir = (
        config.output_dir / "debug" / f"{stem}_{slug}" if config.debug_level >= 1 else None
    )

    stopped_early = len(crops) < config.num_passes
    print(f"Model: {config.model}", flush=True)
    print(f"Image: {config.image_path} ({orig_w}x{orig_h})", flush=True)
    print(
        f"Pyramid: requested --pass {config.num_passes}, shrink={config.shrink}, "
        f"center={config.center}, min_size={config.min_width}x{config.min_height} "
        f"-> running {len(crops)} pass(es)"
        + (" (stopped before min size)" if stopped_early else ""),
        flush=True,
    )

    config_dict: dict[str, Any] = {
        "image_path": str(config.image_path),
        "image_size": {"width": orig_w, "height": orig_h},
        "model": config.model,
        "think": config.think,
        "requested_passes": config.num_passes,
        "shrink": config.shrink,
        "center": list(config.center),
        "min_width": config.min_width,
        "min_height": config.min_height,
        "max_side": config.max_side,
        "debug_level": config.debug_level,
        "stopped_due_to_min_size": stopped_early,
    }
    if level_debug_dir is not None:
        config_dict["level_debug_dir"] = str(level_debug_dir)

    accepted: list[dict[str, Any]] = []
    passes: list[dict[str, Any]] = []

    for crop in crops:
        pidx = crop["pass_index"]
        x1, y1, x2, y2 = crop["crop_box_pixels"]
        cw, ch = crop["crop_size"]["width"], crop["crop_size"]["height"]
        is_full = pidx == 1
        source = "full" if is_full else f"zoom_p{pidx}"
        active_prompt = config.prompt if is_full else config.zoom_prompt
        pass_img = image if is_full else image.crop((x1, y1, x2, y2))

        print(
            f"[Pass {pidx}/{len(crops)}] scale={crop['scale']:.3f} "
            f"crop=({x1},{y1})-({x2},{y2}) [{cw}x{ch}]...",
            flush=True,
        )
        dets, meta = run_vlm_pass(
            image=pass_img,
            model=config.model,
            prompt=active_prompt,
            max_side=config.max_side,
            num_ctx=config.num_ctx,
            num_predict=config.num_predict,
            think=config.think,
            pass_index=pidx,
            source=source,
            crop_offset=(x1, y1),
            full_size=(orig_w, orig_h),
        )
        new_dets = merge_new_detections(
            accepted,
            dets,
            iou_threshold=config.iou_threshold,
            ioa_candidate_threshold=config.ioa_candidate_threshold,
            ioa_accepted_threshold=config.ioa_accepted_threshold,
        )
        meta["scale"] = crop["scale"]
        meta["crop_box_pixels"] = crop["crop_box_pixels"]
        meta["new_num_detections"] = len(new_dets)
        if level_debug_dir is not None:
            crop_png, full_png = save_level_debug(
                full_image=image,
                crop_image=pass_img,
                crop_box_pixels=crop["crop_box_pixels"],
                raw_detections=dets,
                pass_index=pidx,
                debug_dir=level_debug_dir,
            )
            meta["debug_crop_image"] = str(crop_png)
            meta["debug_full_image"] = str(full_png)
        passes.append(meta)

        print(
            f"[Pass {pidx}/{len(crops)}] {meta['elapsed_seconds']:.2f}s | "
            f"sent={meta['model_input_size']['width']}x{meta['model_input_size']['height']} | "
            f"raw={len(dets)} | new={len(new_dets)} | total={len(accepted)}",
            flush=True,
        )
        if "parse_error" in meta:
            print(f"  Warning: {meta['parse_error']}", flush=True)

        # Save incrementally so partial progress is preserved on long runs.
        save_outputs(
            image, crops, accepted, passes, out_image, out_json, debug_image, config_dict
        )

    total_elapsed = sum(p["elapsed_seconds"] for p in passes)
    print("\n--- Summary ---", flush=True)
    print(format_summary_table(passes), flush=True)

    qc_debug_image: Path | None = None
    if config.enable_qc and accepted:
        ensure_model(config.qc_model)
        accepted, suppressed, qc_summary = run_qc_chain(
            image=image,
            detections=accepted,
            qc_model=config.qc_model,
            conf_threshold=config.qc_conf_threshold,
            padding=config.qc_padding,
            target_side=config.qc_target_side,
            num_ctx=config.num_ctx,
            always_tighten=config.qc_always_tighten,
        )
        qc_debug_image = config.output_dir / f"{stem}_{slug}_qc_debug.png"
        _save_qc_outputs(
            image=image,
            crops=crops,
            accepted=accepted,
            suppressed=suppressed,
            passes=passes,
            out_image=out_image,
            out_json=out_json,
            debug_image=debug_image,
            qc_debug_image=qc_debug_image,
            config=config,
            config_dict=config_dict,
            qc_summary=qc_summary,
        )
        total_elapsed += qc_summary["elapsed_seconds"]

    print(f"\nTotal elapsed: {total_elapsed:.2f}s | Final detections: {len(accepted)}", flush=True)
    print(f"Saved image: {out_image}", flush=True)
    print(f"Saved JSON:  {out_json}", flush=True)
    if debug_image:
        print(f"Saved pyramid debug: {debug_image}", flush=True)
    if level_debug_dir:
        print(f"Saved level debug dir: {level_debug_dir}", flush=True)
    if qc_debug_image:
        print(f"Saved QC debug: {qc_debug_image}", flush=True)
    return out_image, out_json
