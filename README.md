# Barricade Detector (Local VLM)

Detects portable wheeled metal mesh police road barricades in road/dashcam images using a local Vision-Language Model (`qwen3-vl:4b` via Ollama) and progressive multi-pass zooming to catch both nearby and distant barricades.

## Features

- **Local inference via Ollama** — defaults to `qwen3-vl:4b` (`Q4_K_M`), tuned for Apple Silicon 8 GB RAM (`num_ctx=2048`, `max_side=1024`).
- **Fast deterministic JSON** — uses Ollama's structured JSON schema output plus an empty `<think>\n\n</think>\n` assistant prefill by default to avoid chain-of-thought loops (`--think` opts back in).
- **Progressive zoom pyramid (`--pass`)** — shrinks the crop around a horizon-biased center (`--center 0.50,0.36`, `--shrink 0.85`) and stops automatically before crops drop below `--min_width x --min_height` (default `320x180`).
- **No blind upscaling** — crops smaller than `--max_side` are sent at native resolution.
- **Cross-pass edge-aware merging** — deduplicates nested detections using IoU and containment (IoA) so crop-clipped repeats never overwrite wider-pass boxes.
- **Incremental outputs** — saves the annotated image, detailed JSON (pixel + normalized coordinates, per-pass timings, raw responses), and pyramid debug overlay after every pass.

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
| `--num_predict` | `1024` | Max tokens generated per pass |
| `--think` | `false` | Enable `<think>` reasoning mode |
| `--no_debug` | `false` | Skip saving `*_pyramid_debug.png` |

## Baseline Observations (Apple M2, 8 GB RAM)

Results checked visually (no ground-truth IoU dataset yet):

- `Gemini_Generated_Image_d54b1623.png` (`--pass 20` → stopped at 14 passes, `605.6s`): **5 detections**, **0 false positives** (P1: 2 near/mid, P2: 2 distant, P7 at native `1014x570`: 1 narrow connecting frame; P8–P14 added 0 new).
- `Gemini_Generated_Image_12048958.png` (`--pass 8`, `208.9s`): **6 detections**, **0 false positives** (P1: 2 incl. non-yellow rusty frame, P2: 1 off-center far-right, P4: 2 distant center, P8: 1 receding top strip).

## Tests

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```
