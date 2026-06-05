"""
generator.py — Frame generation module for the Sprite Sheet Generator.

Supports multiple free Hugging Face models via a MODEL_REGISTRY. Each entry
defines how to load and run a specific model: plain SD 1.5, SDXL base, or
SDXL + LoRA (e.g. Pixel Art XL).

Pipeline types
--------------
- "sd15"       : StableDiffusionPipeline  (SD 1.5 / SD 2.x fine-tunes)
- "sdxl"       : StableDiffusionXLPipeline (SDXL base models)
- "sdxl_lora"  : StableDiffusionXLPipeline + load_lora_weights()
                 (LoRA adapters on top of an SDXL base)

dtype / MPS notes
-----------------
torch's MPS backend has a float16 precision bug that causes the VAE decoder
to output near-white washed-out images. Using float32 on MPS fixes this for
all pipeline types. CUDA uses float16 safely for speed.

Pipeline caching
----------------
The loaded pipeline is cached per model key. Switching models unloads the
previous pipeline first to stay within 16 GB unified memory.
"""

from __future__ import annotations

import gc
import time
import torch
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
from PIL import Image


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# Each key is the display name shown in the Gradio UI dropdown.
# Fields:
#   model_id       — HF repo for the main model weights
#   base_model     — HF repo for the SDXL base (LoRA only; None otherwise)
#   pipeline_type  — "sd15" | "sdxl" | "sdxl_lora"
#   steps          — recommended number of inference steps
#   guidance_scale — CFG guidance scale
#   description    — shown as a tooltip / helper text in the UI
#   prompt_hint    — appended to the style suffix to activate the model's style

MODEL_REGISTRY: dict[str, dict] = {
    "Dreamshaper 8 (SD 1.5) — Fantasy & Characters": {
        "model_id": "Lykon/dreamshaper-8",
        "base_model": None,
        "pipeline_type": "sd15",
        "steps": 30,
        "guidance_scale": 7.5,
        "description": "Fine-tuned SD 1.5. Best for fantasy characters, RPG art, portraits. Fast (~15s/frame on M4).",
        "prompt_hint": "",
    },
    "Pixel Art XL (SDXL LoRA) — Pixel Art Sprites": {
        "model_id": "nerijs/pixel-art-xl",
        "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
        "pipeline_type": "sdxl_lora",
        "steps": 30,
        "guidance_scale": 7.5,
        "description": "LoRA on SDXL base. Generates authentic pixel art sprites. Downscale output 8x for pixel-perfect look.",
        "prompt_hint": "pixel art",
    },
    "Stable Diffusion XL — High Quality General": {
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "base_model": None,
        "pipeline_type": "sdxl",
        "steps": 30,
        "guidance_scale": 7.5,
        "description": "SDXL base model. High quality, versatile. Larger download (~7 GB). Good for detailed character art.",
        "prompt_hint": "",
    },
    "Dreamshaper XL (SDXL) — Cinematic Characters": {
        "model_id": "Lykon/dreamshaper-xl-1-0",
        "base_model": None,
        "pipeline_type": "sdxl",
        "steps": 30,
        "guidance_scale": 7.5,
        "description": "Fine-tuned SDXL. Cinematic quality portraits and fantasy characters. ~7 GB download.",
        "prompt_hint": "",
    },
}

# Default model shown in the UI on startup
DEFAULT_MODEL = "Dreamshaper 8 (SD 1.5) — Fantasy & Characters"

# ---------------------------------------------------------------------------
# Animation pose library
# ---------------------------------------------------------------------------
ANIMATION_POSES: dict[str, list[str]] = {
    "idle": [
        "standing upright, relaxed pose, neutral",
        "slight weight shift to right foot, relaxed",
        "standing upright, breathing in, chest slightly raised",
        "slight weight shift to left foot, relaxed",
    ],
    "walk": [
        "standing upright, both feet together",
        "walking, right leg forward, left arm forward",
        "mid-stride, legs passing, both feet near ground",
        "walking, left leg forward, right arm forward",
        "standing upright, both feet together",
        "walking, right leg forward, left arm forward",
        "mid-stride, legs passing, both feet near ground",
        "walking, left leg forward, right arm forward",
    ],
    "run": [
        "running, right leg far forward, left arm far forward, leaning",
        "airborne, both legs bent under body",
        "running, left leg far forward, right arm far forward, leaning",
        "push-off, right leg extended behind, left arm back",
    ],
    "attack": [
        "combat stance, weapon raised, ready",
        "wind-up attack swing, weapon behind head",
        "mid-swing attack, weapon at peak speed",
        "follow-through, weapon extended forward",
        "recovery pose, returning to combat stance",
        "combat stance, weapon raised, ready",
    ],
    "jump": [
        "crouching, knees bent, about to jump",
        "launching upward, arms raised, feet leaving ground",
        "peak of jump, fully airborne, arms out",
        "descending, arms down, knees slightly bent",
        "landing, knees bent absorbing impact",
        "standing upright recovering from landing",
    ],
    "death": [
        "combat stance upright",
        "staggering backward, off balance",
        "falling backward, halfway down",
        "collapsed on ground, lying flat",
    ],
    "custom": [],
}

# ---------------------------------------------------------------------------
# Pipeline cache — keyed by model display name
# ---------------------------------------------------------------------------
_pipeline_cache: dict[str, StableDiffusionPipeline | StableDiffusionXLPipeline] = {}
_current_model_key: str | None = None


def _get_device() -> str:
    """Return the best available torch device string: 'mps', 'cuda', or 'cpu'."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _get_dtype() -> torch.dtype:
    """
    Return the appropriate dtype for the current device.

    MPS/CPU: float32  — MPS float16 causes washed-out images (torch bug)
    CUDA:    float16  — safe and 2x faster with half the VRAM
    """
    return torch.float16 if _get_device() == "cuda" else torch.float32


def _load_pipeline(
    model_key: str,
) -> StableDiffusionPipeline | StableDiffusionXLPipeline:
    """
    Load (or return cached) pipeline for the given model_key.

    If a different model is currently loaded, it is evicted from the cache
    first to free unified/GPU memory before loading the new weights.

    For sdxl_lora models, the SDXL base is loaded first and then the LoRA
    adapter weights are merged via load_lora_weights().
    """
    global _current_model_key

    if model_key in _pipeline_cache:
        return _pipeline_cache[model_key]

    # Evict any previously loaded model to stay within memory budget
    if _pipeline_cache:
        unload_pipeline()

    config = MODEL_REGISTRY[model_key]
    device = _get_device()
    dtype = _get_dtype()
    pipeline_type = config["pipeline_type"]

    print(f"[generator] Loading '{model_key}' on {device} ({dtype})")

    if pipeline_type == "sd15":
        pipe = StableDiffusionPipeline.from_pretrained(
            config["model_id"],
            torch_dtype=dtype,
            use_safetensors=True,
        )

    elif pipeline_type == "sdxl":
        pipe = StableDiffusionXLPipeline.from_pretrained(
            config["model_id"],
            torch_dtype=dtype,
            use_safetensors=True,
            variant="fp16" if device == "cuda" else None,
        )

    elif pipeline_type == "sdxl_lora":
        # Load SDXL base first, then merge LoRA weights on top
        pipe = StableDiffusionXLPipeline.from_pretrained(
            config["base_model"],
            torch_dtype=dtype,
            use_safetensors=True,
            variant="fp16" if device == "cuda" else None,
        )
        pipe.load_lora_weights(config["model_id"])
        print(f"[generator] LoRA weights loaded from '{config['model_id']}'")

    else:
        raise ValueError(f"Unknown pipeline_type: {pipeline_type!r}")

    pipe = pipe.to(device)

    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    _pipeline_cache[model_key] = pipe
    _current_model_key = model_key
    print("[generator] Pipeline ready.")
    return pipe


def unload_pipeline() -> None:
    """
    Unload all cached pipelines and release device memory.

    Called automatically when switching models, or manually from the UI via
    the 'Free VRAM after generation' checkbox.
    """
    global _current_model_key
    for key in list(_pipeline_cache.keys()):
        del _pipeline_cache[key]
        print(f"[generator] Unloaded '{key}'")
    _pipeline_cache.clear()
    _current_model_key = None
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_frame_prompt(base_prompt: str, pose: str, prompt_hint: str) -> str:
    """
    Build the full generation prompt for a single frame.

    Combines:
      1. User's character description
      2. Pose keyword for this frame
      3. Model-specific style hint (e.g. "pixel art" for Pixel Art XL)
      4. Fixed background/quality suffix for clean rembg removal
    """
    style_suffix = (
        "plain white background, full body, centered, high quality, "
        "detailed, sharp focus, no background elements"
    )
    parts = [p for p in [base_prompt, pose, prompt_hint, style_suffix] if p]
    return ", ".join(parts)


def generate_frames(
    base_prompt: str,
    negative_prompt: str = "",
    animation_type: str = "walk",
    num_frames: int = 4,
    custom_poses: list[str] | None = None,
    frame_size: int = 512,
    seed: int | None = None,
    model_key: str = DEFAULT_MODEL,
    progress_callback=None,
) -> list[Image.Image]:
    """
    Generate one RGB PIL image per animation frame using the selected model.

    Parameters
    ----------
    base_prompt : str
        Text description of the character.
    negative_prompt : str
        Concepts to suppress. Merged with a default negative prompt.
    animation_type : str
        Key into ANIMATION_POSES or "custom".
    num_frames : int
        Number of frames to generate (poses cycle if num_frames > pose count).
    custom_poses : list[str] | None
        Required when animation_type == "custom".
    frame_size : int
        Width and height in pixels of each generated image (square).
    seed : int | None
        If set, frame i uses seed+i for reproducibility. None = time-derived.
    model_key : str
        Key into MODEL_REGISTRY selecting which model to use.
    progress_callback : callable | None
        Optional callable(frames_done: int, total_frames: int).

    Returns
    -------
    list[PIL.Image.Image]
        RGB images, one per frame, in animation order.
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_key!r}. Choose from: {list(MODEL_REGISTRY)}")

    config = MODEL_REGISTRY[model_key]
    pipe = _load_pipeline(model_key)
    device = _get_device()

    # Build ordered pose list
    if animation_type == "custom":
        if not custom_poses:
            raise ValueError("custom_poses must be provided when animation_type='custom'")
        poses = custom_poses[:num_frames]
    else:
        available = ANIMATION_POSES.get(animation_type, ANIMATION_POSES["idle"])
        poses = [available[i % len(available)] for i in range(num_frames)]

    base_negative = (
        "blurry, low quality, extra limbs, deformed, watermark, text, "
        "background elements, shadow, gradient background"
    )
    full_negative = (
        f"{base_negative}, {negative_prompt}".strip(", ")
        if negative_prompt
        else base_negative
    )

    num_inference_steps = config["steps"]
    guidance_scale = config["guidance_scale"]
    prompt_hint = config.get("prompt_hint", "")

    frames: list[Image.Image] = []

    for i, pose in enumerate(poses):
        prompt = _build_frame_prompt(base_prompt, pose, prompt_hint)
        print(f"[generator] Frame {i + 1}/{num_frames} [{model_key}]: {pose}")

        # Isolated per-frame generator prevents shared RNG state from
        # causing alternating washed-out frames on MPS
        frame_generator = torch.Generator(device=device)
        if seed is not None:
            frame_generator.manual_seed(seed + i)
        else:
            frame_generator.manual_seed(int(time.time() * 1000) % (2**32) + i)

        # Flush MPS memory before each frame
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        result = pipe(
            prompt=prompt,
            negative_prompt=full_negative,
            width=frame_size,
            height=frame_size,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=frame_generator,
        )
        frames.append(result.images[0])

        # Flush after the frame to release intermediate tensors
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        if progress_callback:
            progress_callback(i + 1, num_frames)

    return frames
