# Road Barrier Detector (Local VLM)

Detects and classifies road barriers and traffic channelizers in road/dashcam images using a local Vision-Language Model (`qwen3-vl:4b` via Ollama) and progressive multi-pass zooming to catch both nearby and distant objects.

## Detection Scope (Single Class: `barrier`)

All road blockers and temporary traffic barriers commonly seen on Indian roads are detected under a single label `"barrier"`:

- Wheeled or folding metal / wire-mesh police barricades (any color or text, e.g. `STOP`, `POLICE`, `DIVERSION`)
- Iron or bamboo roadblocks
- Concrete Jersey barriers and striped or printed concrete blocks (e.g. `SLOW DOWN CHECK POST`)
- Molded plastic water-filled interlocking barriers (any color, with or without beacons)
- Striped traffic drums / barrels
- Traffic cones and spike strips
- Temporary diversion / chevron boards and lane-blocking sandbags or boulders

Vehicles, pedestrians, permanent curbs/footpaths, poles, trees, scaffolding, and buildings are excluded.

## Features

- **Local inference via Ollama** — defaults to `qwen3-vl:4b` (`Q4_K_M`), tuned for Apple Silicon 8 GB RAM (`num_ctx=2048`, `max_side=1024`).
- **On-demand model pulling** — `--model` and `--qc_model` automatically use an already-installed local model, or pull it from Ollama with streamed progress if missing.
- **Optional two-stage QC chain (`--enable_qc`)** — sends **dual views** (full scene + padded close-up, both with the candidate box in bright magenta) to Stage 1 diagnosis (`category`, `count`, `box_fit`, `confidence`) using `qwen3-vl:4b-instruct` by default so building window meshes, shutters, and painted curbs/pavements are caught with global context, then routes Stage 2 on clean unannotated crops: `suppress`, `split` (`multiple` rows), `expand` (`clipped`), or `tighten` (`too_loose` / low confidence). Stores all details and synced `object_id`s in the same JSON and writes `*_qc_debug.png`.
- **Enum-constrained JSON output** — uses Ollama's structured JSON schema (`enum: ["barrier"]`), an empty `<think>\n\n</think>\n` assistant prefill, mild `repeat_penalty=1.08`, and truncated-object recovery (`--think` opts back into reasoning mode).
- **Progressive zoom pyramid (`--pass`)** — shrinks the crop around a horizon-biased center (`--center 0.50,0.36`, `--shrink 0.85`) and stops automatically before crops drop below `--min_width x --min_height` (default `320x180`).
- **No blind upscaling** — crops smaller than `--max_side` are sent at native resolution.
- **Cross-pass edge-aware merging** — deduplicates nested detections using IoU and containment (IoA) so crop-clipped repeats never overwrite wider-pass boxes.
- **Pass-colored visualization & incremental outputs** — draws pass-colored boxes with non-overlapping labels and a top-right count legend (`barriers: N`, `P1..Pn`), plus JSON (pixel + normalized coords, per-pass timings) and pyramid debug overlay after every pass.

## Project Structure

```text
barricades/
├── detect_barricades.py        # Thin backward-compatible CLI wrapper
├── pyproject.toml              # Package metadata & `barricades` console script
├── requirements.txt            # Minimal runtime dependencies
├── sample_gemini_image/        # Sample road images (2688x1512)
├── src/
│   └── barricades/
│       ├── __init__.py
│       ├── __main__.py         # `python -m barricades` entrypoint
│       ├── cli.py              # Argument parsing & validation
│       ├── config.py           # Defaults, prompts, schema, DetectionConfig
│       ├── geometry.py         # Crop pyramid, bbox normalization, IoU/IoA merge
│       ├── pipeline.py         # Multi-pass orchestration & incremental saving
│       ├── visualize.py        # Drawing & label collision avoidance
│       └── vlm.py              # Image prep, JSON extraction, Ollama client call
└── tests/
    └── test_geometry.py        # Unit tests (stdlib unittest)
```

## Setup

1. Ensure [Ollama](https://ollama.com/) is running and pull the model:
   ```bash
   ollama serve
   ollama pull qwen3-vl:4b
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
   *(Optional)* Install the package in editable mode for the `barricades` command:
   ```bash
   .venv/bin/pip install --no-build-isolation -e .
   ```

## Usage

Run via the wrapper script:
```bash
.venv/bin/python detect_barricades.py \
  --image_path sample_gemini_image/Gemini_Generated_Image_12048958.png \
  --pass 8
```

Or as a module:
```bash
PYTHONPATH=src .venv/bin/python -m barricades \
  --image_path sample_gemini_image/Gemini_Generated_Image_d54b1623.png \
  --pass 20
```

Common flags:

| Flag | Default | Description |
| --- | --- | --- |
| `--image_path` | *(required)* | Input image path |
| `--model` | `qwen3-vl:4b` | Ollama VLM model tag |
| `--output_dir` | `outputs` | Directory for annotated PNGs and JSON |
| `--pass` | `20` | Maximum number of progressive zoom passes |
| `--shrink` | `0.85` | Crop scale multiplier per pass |
| `--center` | `0.50,0.36` | Normalized `x,y` zoom center |
| `--min_width` | `320` | Stop before crop width drops below this (px) |
| `--min_height` | `180` | Stop before crop height drops below this (px) |
| `--max_side` | `1024` | Max side sent to VLM (never upscales) |
| `--num_ctx` | `2048` | Ollama context window size |
| `--num_predict` | `768` | Max tokens generated per pass |
| `--think` | `false` | Enable `<think>` reasoning mode |
| `--no_debug` | `false` | Skip saving `*_pyramid_debug.png` |
| `--debug_level` | `0` | `1` dumps per-level `pXX_crop.png` and `pXX_full.png` raw annotations into `outputs/debug/<stem>_<model>/` |
| `--enable_qc` | `false` | Enable two-stage VLM QC verification and refinement |
| `--qc_model` | `qwen3-vl:4b-instruct` | Ollama VLM model tag for QC |
| `--qc_conf_threshold` | `0.75` | Confidence below which verified boxes trigger re-localization |
| `--qc_padding` | `0.35` | Relative padding ratio added around each QC crop |
| `--qc_target_side` | `512` | Longest side of each resized QC crop (px) |
| `--no_qc_tighten` | `false` | Skip the extra edge-tightening pass on single `tight` barriers |

## Baseline Observations (Apple M2, 8 GB RAM)

Results checked visually (no ground-truth IoU dataset yet):

- **Metal-only baseline:**
  - `Gemini_Generated_Image_d54b1623.png` (`--pass 20` → stopped at 14 passes, `605.6s`): **5 detections**, **0 false positives**.
  - `Gemini_Generated_Image_12048958.png` (`--pass 8`, `208.9s`): **6 detections**, **0 false positives**.
  - `Gemini_Generated_Image_e6ac6895.png` (`--pass 8`, `183.8s`): **3 detections**, **0 false positives** (scaffolding and wet reflections cleanly excluded).
- **All-barriers mode (`--pass 4`):**
  - `Gemini_Generated_Image_d54b1623.png`: **18 detections** across all 5 classes (`metal_barricade: 6, concrete_barrier: 4, plastic_barrier: 1, traffic_drum: 4, traffic_cone: 3`), **0 background false positives**; anti-loop tuning added afterward.
  - `Gemini_Generated_Image_12048958.png` *(with anti-loop tuning, partial run P1–P2 before stop)*: `P1` returned 19 raw (16 unique) and `P2` returned 19 raw cleanly with **0 parse errors**.

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```
