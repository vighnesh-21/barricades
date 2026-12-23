"""Ollama VLM client helpers for image preparation and structured detection."""

import io
import json
import re
import time
from typing import Any

import ollama
from PIL import Image

from .config import RESPONSE_SCHEMA
from .geometry import normalize_detections


def _normalize_model_tag(model: str) -> str:
    """Normalize an Ollama model name by appending ':latest' when no tag is given."""
    cleaned = model.strip()
    return cleaned if ":" in cleaned else f"{cleaned}:latest"


def _installed_model_tags(response: Any) -> set[str]:
    models = getattr(response, "models", None)
    if models is None and isinstance(response, dict):
        models = response.get("models", [])
    tags: set[str] = set()
    for entry in models or []:
        name = getattr(entry, "model", None) or getattr(entry, "name", None)
        if not name and isinstance(entry, dict):
            name = entry.get("model") or entry.get("name")
        if name:
            tags.add(_normalize_model_tag(str(name)))
    return tags


def ensure_model(model: str) -> bool:
    """Ensure the requested Ollama model exists locally, pulling it on demand.

    Returns True if the model was pulled, False if it was already available.
    """
    target = _normalize_model_tag(model)
    try:
        installed = _installed_model_tags(ollama.list())
    except (ollama.ResponseError, ConnectionError, OSError) as exc:
        raise RuntimeError(f"Failed to check local Ollama models for '{model}': {exc}") from exc

    if target in installed:
        print(f"Model '{model}' is already available locally.", flush=True)
        return False

    print(f"Model '{model}' not found locally. Pulling via Ollama...", flush=True)
    last_status = None
    last_bucket = -1
    try:
        for progress in ollama.pull(model, stream=True):
            status = getattr(progress, "status", None)
            completed = getattr(progress, "completed", None)
            total = getattr(progress, "total", None)
            if status is None and isinstance(progress, dict):
                status = progress.get("status")
                completed = progress.get("completed")
                total = progress.get("total")

            if total and completed is not None and total > 0:
                pct = int((completed / total) * 100)
                bucket = pct // 10
                if status != last_status or bucket != last_bucket:
                    print(f"  {status}: {pct}%", flush=True)
                    last_status = status
                    last_bucket = bucket
            elif status and status != last_status:
                print(f"  {status}", flush=True)
                last_status = status
                last_bucket = -1
    except (ollama.ResponseError, ConnectionError, OSError) as exc:
        raise RuntimeError(f"Failed to pull Ollama model '{model}': {exc}") from exc

    print(f"Model '{model}' pulled successfully.", flush=True)
    return True


def model_supports_thinking(model: str) -> bool:
    """Check via Ollama whether a model advertises thinking capability."""
    try:
        info = ollama.show(model)
        caps = getattr(info, "capabilities", None)
        if caps is None and isinstance(info, dict):
            caps = info.get("capabilities", [])
        return "thinking" in (caps or [])
    except (ollama.ResponseError, ConnectionError, OSError):
        return "qwen3" in model.lower()


def prepare_image_bytes(image: Image.Image, max_side: int) -> tuple[bytes, tuple[int, int]]:
    """Encode image as JPEG, downscaling only when larger than max_side."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if max_side > 0 and max(w, h) > max_side:
        scale = max_side / max(w, h)
        resized = rgb.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    else:
        resized = rgb

    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=92)
    return buf.getvalue(), resized.size


def extract_json_array(text: str) -> list[dict[str, Any]]:
    """Parse a JSON array from raw model output, recovering complete objects if truncated."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                parsed = None
        else:
            parsed = None

        if parsed is None:
            # Salvage complete {"bbox_2d": ..., "label": ...} objects from a truncated array
            recovered: list[dict[str, Any]] = []
            for match in re.finditer(r"\{[^{}]*\}", cleaned):
                try:
                    obj = json.loads(match.group(0))
                    if isinstance(obj, dict) and "bbox_2d" in obj:
                        recovered.append(obj)
                except json.JSONDecodeError:
                    continue
            if recovered:
                return recovered
            raise ValueError(f"Could not find a JSON array in model output:\n{text}")

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        raise ValueError(f"Expected a JSON array, got {type(parsed).__name__}")
    return parsed


def run_vlm_pass(
    image: Image.Image,
    model: str,
    prompt: str,
    max_side: int,
    num_ctx: int,
    num_predict: int,
    think: bool,
    pass_index: int,
    source: str,
    crop_offset: tuple[int, int],
    full_size: tuple[int, int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one inference pass against Ollama and return normalized boxes plus metadata."""
    img_bytes, sent_size = prepare_image_bytes(image, max_side=max_side)
    start = time.perf_counter()

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": prompt,
            "images": [img_bytes],
        }
    ]
    if think:
        options = {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 1.0,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        chat_kwargs: dict[str, Any] = {"think": True}
    elif model_supports_thinking(model):
        # Prefill an empty <think> block so Ollama's qwen3-vl-thinking template
        # skips chain-of-thought and emits JSON directly. Mild repeat_penalty
        # prevents greedy coordinate loops on dense multi-class lists.
        messages.append({"role": "assistant", "content": "<think>\n\n</think>\n"})
        options = {
            "temperature": 0.1,
            "repeat_penalty": 1.08,
            "repeat_last_n": 128,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        chat_kwargs = {"think": False}
    else:
        options = {
            "temperature": 0.1,
            "repeat_penalty": 1.08,
            "repeat_last_n": 128,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        chat_kwargs = {}

    response = ollama.chat(
        model=model,
        messages=messages,
        format=RESPONSE_SCHEMA,
        options=options,
        **chat_kwargs,
    )
    elapsed = time.perf_counter() - start

    raw_content = response.message.content or ""
    thinking_text = getattr(response.message, "thinking", None) or ""

    parse_error = None
    detections: list[dict[str, Any]] = []
    try:
        raw_items = extract_json_array(raw_content)
        detections = normalize_detections(
            raw_items,
            width=image.size[0],
            height=image.size[1],
            pass_index=pass_index,
            source=source,
            crop_offset=crop_offset,
            full_size=full_size,
        )
    except ValueError as exc:
        parse_error = str(exc)

    meta: dict[str, Any] = {
        "pass_index": pass_index,
        "source": source,
        "image_size": {"width": image.size[0], "height": image.size[1]},
        "model_input_size": {"width": sent_size[0], "height": sent_size[1]},
        "crop_offset": {"x": crop_offset[0], "y": crop_offset[1]},
        "elapsed_seconds": round(elapsed, 2),
        "raw_num_detections": len(detections),
        "prompt": prompt,
        "raw_response": raw_content,
    }
    if thinking_text:
        meta["thinking"] = thinking_text
    if parse_error:
        meta["parse_error"] = parse_error

    return detections, meta
