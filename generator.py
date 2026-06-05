"""
generator.py — Frame generation module for the Sprite Sheet Generator.

This module wraps the Dreamshaper-8 model (a fine-tuned Stable Diffusion 1.5
variant) via the Hugging Face diffusers library. It handles:

  - Device selection: MPS (Apple Silicon), CUDA (NVIDIA), or CPU fallback
  - dtype selection: float32 on MPS/CPU to avoid a known torch MPS precision
    bug that causes washed-out images in float16; float16 on CUDA for speed
  - Pose sequencing: maps animation types (walk, run, attack, …) to lists of
    pose description strings that get appended to the user's prompt
  - Per-frame RNG isolation: each frame gets its own seeded Generator so that
    shared RNG state between frames cannot produce washed-out outputs on MPS
  - MPS memory management: explicit synchronize + cache flush before and after
    each frame to prevent memory accumulation across the generation loop

Pipeline loading is lazy (on first call to generate_frames) and the loaded
pipeline is cached in the module-level _pipeline variable so that subsequent
calls within the same process skip the expensive load step.
"""

from __future__ import annotations

import gc
import time
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image


# ---------------------------------------------------------------------------
# Animation pose library
# ---------------------------------------------------------------------------
# Each animation type maps to an ordered list of pose description strings.
# When generating N frames, poses are cycled (modulo) if N exceeds the list
# length, so you can always request any number of frames for any animation.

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
    # "custom" is a placeholder — poses are supplied by the caller at runtime
    "custom": [],
}

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
# Dreamshaper-8 is a community fine-tune of Stable Diffusion 1.5 that excels
# at fantasy character art, game assets, and portrait illustration.
# It requires no Hugging Face login or license acceptance, and downloads once
# (~4 GB) then caches locally in ~/.cache/huggingface/.
MODEL_ID = "Lykon/dreamshaper-8"

# Module-level pipeline cache — loaded once, reused for all frames
_pipeline: StableDiffusionPipeline | None = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_device() -> str:
    """Return the best available torch device string: 'mps', 'cuda', or 'cpu'."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _load_pipeline() -> StableDiffusionPipeline:
    """
    Load (or return the cached) Dreamshaper-8 diffusion pipeline.

    dtype decision:
      - CUDA:       float16 — GPU has sufficient precision and float16 is 2x
                    faster with half the VRAM.
      - MPS / CPU:  float32 — torch's MPS backend has a known precision bug in
                    float16 that causes the VAE decoder to output near-white
                    (washed-out) images. float32 eliminates this entirely and
                    is still ~3x faster than CPU on Apple Silicon.

    Attention slicing is enabled where available; it reduces peak memory usage
    by processing the attention map in slices rather than all at once.
    """
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    device = _get_device()
    print(f"[generator] Loading Dreamshaper-8 on device: {device}")

    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    pipe = pipe.to(device)

    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    _pipeline = pipe
    print("[generator] Pipeline ready.")
    return _pipeline


def _build_frame_prompt(base_prompt: str, pose: str) -> str:
    """
    Construct the full prompt for a single frame by combining:
      1. The user's character description  (base_prompt)
      2. The pose keyword for this frame   (pose)
      3. A fixed style/background suffix  (style_suffix)

    The suffix enforces a plain white background — critical for rembg to
    produce a clean cutout. Avoid adding "pixel art" here; diffusion models
    interpret it inconsistently and produce noisy, over-saturated outputs.
    """
    style_suffix = (
        "plain white background, full body, centered, high quality, "
        "detailed, sharp focus, no background elements"
    )
    return f"{base_prompt}, {pose}, {style_suffix}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def unload_pipeline() -> None:
    """
    Release the cached pipeline and free device memory.

    Call this after generation if you want to reclaim unified memory on Apple
    Silicon (or VRAM on CUDA) for other tasks. The next call to generate_frames
    will reload the model from the local cache (~4 GB).
    """
    global _pipeline
    if _pipeline is not None:
        del _pipeline
        _pipeline = None
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[generator] Pipeline unloaded.")


def generate_frames(
    base_prompt: str,
    negative_prompt: str = "",
    animation_type: str = "walk",
    num_frames: int = 4,
    custom_poses: list[str] | None = None,
    frame_size: int = 512,
    num_inference_steps: int = 30,
    seed: int | None = None,
    progress_callback=None,
) -> list[Image.Image]:
    """
    Generate one RGB PIL image per animation frame.

    The pipeline runs num_frames independent inference calls, each with:
      - A unique pose description appended to base_prompt
      - Its own seeded torch.Generator to isolate RNG state between frames
        (shared RNG state on MPS causes alternating washed-out frames)
      - An explicit MPS cache flush before and after each call to prevent
        memory fragmentation from accumulating across the generation loop

    Parameters
    ----------
    base_prompt : str
        Text description of the character, e.g. "a blue-armored medieval knight
        with a sword, fantasy RPG style, full body".
    negative_prompt : str
        Concepts to suppress, e.g. "blurry, extra limbs, watermark". Merged
        with a default negative that discourages backgrounds and artefacts.
    animation_type : str
        Key into ANIMATION_POSES ("idle", "walk", "run", "attack", "jump",
        "death") or "custom" to supply your own pose list via custom_poses.
    num_frames : int
        Total number of frames to generate. Poses cycle if num_frames exceeds
        the length of the selected animation's pose list.
    custom_poses : list[str] | None
        Required when animation_type == "custom". One string per frame;
        each string is a short pose description appended to base_prompt.
    frame_size : int
        Width and height in pixels of each generated image (square).
        512 is the native resolution for SD 1.5-based models; 256 is faster.
    num_inference_steps : int
        Number of denoising steps. More steps = higher quality but slower.
        30 is a good balance for Dreamshaper-8.
    seed : int | None
        If set, frame i uses seed + i, giving reproducible but varied frames.
        If None, each frame uses a time-derived seed.
    progress_callback : callable | None
        Optional callable(frames_done: int, total_frames: int) called after
        each frame completes — used by the Gradio UI to update the progress bar.

    Returns
    -------
    list[PIL.Image.Image]
        RGB images, one per frame, in animation order.
    """
    pipe = _load_pipeline()
    device = _get_device()

    # Build the ordered list of pose strings for this animation
    if animation_type == "custom":
        if not custom_poses:
            raise ValueError("custom_poses must be provided when animation_type='custom'")
        poses = custom_poses[:num_frames]
    else:
        available = ANIMATION_POSES.get(animation_type, ANIMATION_POSES["idle"])
        # Cycle through available poses if more frames are requested than defined
        poses = [available[i % len(available)] for i in range(num_frames)]

    # Merge caller's negative prompt with our baseline negative
    base_negative = (
        "blurry, low quality, extra limbs, deformed, watermark, text, "
        "background elements, shadow, gradient background"
    )
    full_negative = (
        f"{base_negative}, {negative_prompt}".strip(", ")
        if negative_prompt
        else base_negative
    )

    frames: list[Image.Image] = []

    for i, pose in enumerate(poses):
        prompt = _build_frame_prompt(base_prompt, pose)
        print(f"[generator] Frame {i + 1}/{num_frames}: {pose}")

        # Each frame gets its own Generator so that the RNG state from one
        # frame cannot influence the next. On MPS this is essential — a shared
        # or None generator causes every other frame to decode as near-white.
        frame_generator = torch.Generator(device=device)
        if seed is not None:
            # Deterministic: frame 0 → seed, frame 1 → seed+1, etc.
            frame_generator.manual_seed(seed + i)
        else:
            # Non-deterministic: use wall-clock millis + frame index as seed
            frame_generator.manual_seed(int(time.time() * 1000) % (2**32) + i)

        # Flush MPS memory before each frame so the denoising loop starts
        # from a clean allocation state (prevents memory fragmentation that
        # silently corrupts later frames).
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        result = pipe(
            prompt=prompt,
            negative_prompt=full_negative,
            width=frame_size,
            height=frame_size,
            num_inference_steps=num_inference_steps,
            guidance_scale=7.5,
            generator=frame_generator,
        )
        frames.append(result.images[0])

        # Flush after the frame as well to release any tensors that the
        # pipeline didn't immediately free
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        if progress_callback:
            progress_callback(i + 1, num_frames)

    return frames
