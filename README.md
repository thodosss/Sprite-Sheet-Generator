# Sprite Sheet Generator

A local, free sprite sheet generator that runs entirely on your Mac (Apple Silicon).  
Generates game-ready character sprites with **real alpha-channel transparency** — no fake checkerboards, no black outlines, no manual editing required.

## How it works

Most AI image generators (ChatGPT, NanoBanana, etc.) produce opaque images with simulated transparency. This tool solves the problem with a three-stage pipeline:

```
Prompt
  │
  ▼
[1] Dreamshaper-8 (SD 1.5 fine-tune)   — generates each frame on plain white background
  │                                        MPS-accelerated on Apple Silicon
  ▼
[2] rembg + BiRefNet                    — AI background removal → real RGBA alpha channel
  │                                        runs on CPU, < 1 sec per frame
  ▼
[3] Pillow grid assembly                — arranges RGBA frames into a sprite sheet PNG
                                          with genuine per-pixel transparency
```

The downloaded `.png` opens correctly in Unity, Godot, Aseprite, Photoshop, and any tool that supports RGBA images.

## Models used

| Model | Purpose | Size | Auth required |
|---|---|---|---|
| [Lykon/dreamshaper-8](https://huggingface.co/Lykon/dreamshaper-8) | Image generation | ~4 GB | No |
| [rembg BiRefNet](https://github.com/danielgatis/rembg) | Background removal | ~170 MB | No |

Both models download automatically on first run and are cached locally.

## Requirements

- macOS with Apple Silicon (M1 / M2 / M3 / M4) — tested on M4 Mac Mini 16 GB
- Python 3.10+

> Intel Mac or Linux with NVIDIA GPU also works — the code auto-detects the device.

## Setup

```bash
# Clone the repository
git clone https://github.com/thodosss/Sprite-Sheet-Generator.git
cd Sprite-Sheet-Generator

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> First run downloads Dreamshaper-8 (~4 GB) and BiRefNet (~170 MB).  
> Both are cached in `~/.cache/huggingface/` and reused on subsequent runs.

## Run

```bash
source .venv/bin/activate
python app.py
```

Opens automatically at [http://localhost:7860](http://localhost:7860).

## Usage

1. **Character description** — describe your sprite in natural language
2. **Animation type** — choose from `idle` / `walk` / `run` / `attack` / `jump` / `death` / `custom`
3. **Number of frames** — how many frames in the animation cycle (1–16)
4. **Frame size** — 128 / 256 / 512 px per cell
5. **Grid columns** — leave at 0 for automatic layout
6. Click **Generate Sprite Sheet**
7. Preview appears with checkerboard background (shows where transparency is)
8. Download the transparent `.png` from the Download button

### Custom animation type

Set animation type to `custom` and enter your own pose descriptions, one per line:

```
standing, sword at side
raising sword above head
striking downward
recovering, sword returning to side
```

## Prompt tips

| Goal | Tip |
|---|---|
| Clean background removal | Keep prompts simple; avoid busy backgrounds in the character description |
| Side-scroller sprite | Add `"side view, 2D profile"` to your prompt |
| Top-down RPG | Add `"top-down view, isometric"` |
| Cartoon / anime style | Add `"cartoon style, cel shaded, flat colors"` |
| Avoid noisy output | Add to negative prompt: `"blurry, extra limbs, text, watermark, multiple characters"` |
| Consistent frames | Enable **Fix random seed** and set a seed number |

> **Note:** Avoid `"pixel art"` in prompts — diffusion models interpret it inconsistently  
> and produce over-saturated noise. Use `"cartoon style"` or `"flat illustration"` instead.

## Performance (M4 16 GB)

| Step | Time per frame |
|---|---|
| Dreamshaper-8 generation (MPS, float32, 30 steps) | ~15–20 sec |
| rembg background removal (CPU) | < 1 sec |
| **4-frame walk cycle total** | **~1.5 min** |

## Project structure

```
sprite-sheet-generator/
├── app.py           # Gradio web UI — main entry point
├── generator.py     # Frame generation with Dreamshaper-8 + MPS
├── remover.py       # Background removal with rembg (BiRefNet)
├── assembler.py     # Sprite sheet grid assembly with Pillow
├── requirements.txt # Python dependencies
└── outputs/         # Generated sprite sheets (created at runtime)
```

## Known issues

- **Washed-out frames on MPS:** Caused by a PyTorch MPS float16 precision bug. Fixed by using float32 on MPS. CUDA uses float16 safely.
- **Frame inconsistency:** Each frame is generated independently — the character's appearance may vary slightly between frames. This is a fundamental limitation of single-image diffusion without ControlNet/IP-Adapter.
- **"pixel art" prompt hallucinations:** SD-based models do not reliably produce clean pixel art — use cartoon or flat illustration styles for consistent results.

## License

MIT
