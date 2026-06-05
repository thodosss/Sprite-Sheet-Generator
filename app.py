"""
Sprite Sheet Generator — Gradio UI
Run with: python app.py
Opens at http://localhost:7860
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import gradio as gr

from assembler import build_sprite_sheet, build_preview_with_checkerboard
from generator import ANIMATION_POSES, generate_frames, unload_pipeline
from remover import remove_background_batch

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    prompt: str,
    negative_prompt: str,
    animation_type: str,
    num_frames: int,
    custom_poses_text: str,
    frame_size: int,
    cols: int,
    padding: int,
    alpha_matting: bool,
    seed_enabled: bool,
    seed: int,
    free_memory_after: bool,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
):
    if not prompt.strip():
        raise gr.Error("Please enter a character description.")

    # Parse custom poses
    custom_poses: list[str] | None = None
    if animation_type == "custom":
        lines = [l.strip() for l in custom_poses_text.splitlines() if l.strip()]
        if not lines:
            raise gr.Error("Enter at least one custom pose (one per line).")
        custom_poses = lines
        num_frames = len(lines)

    resolved_seed = seed if seed_enabled else None

    # ---- Stage 1: Generation ----
    progress(0, desc="Generating frames with Stable Diffusion 1.5…")

    generated_count = 0

    def gen_progress(done, total):
        nonlocal generated_count
        generated_count = done
        progress(done / (total * 3), desc=f"Generating frame {done}/{total}…")

    frames_rgb = generate_frames(
        base_prompt=prompt,
        negative_prompt=negative_prompt,
        animation_type=animation_type,
        num_frames=num_frames,
        custom_poses=custom_poses,
        frame_size=frame_size,
        num_inference_steps=30,
        seed=resolved_seed,
        progress_callback=gen_progress,
    )

    if free_memory_after:
        unload_pipeline()

    # ---- Stage 2: Background removal ----
    progress(1 / 3, desc="Removing backgrounds…")

    def rem_progress(done, total):
        progress(1 / 3 + done / (total * 3), desc=f"Removing background {done}/{total}…")

    frames_rgba = remove_background_batch(
        frames_rgb,
        alpha_matting=alpha_matting,
        progress_callback=rem_progress,
    )

    # ---- Stage 3: Assembly ----
    progress(2 / 3, desc="Assembling sprite sheet…")

    rows = None  # auto-computed from cols
    sheet = build_sprite_sheet(
        frames=frames_rgba,
        frame_size=frame_size,
        cols=cols if cols > 0 else None,
        rows=rows,
        padding=padding,
    )

    # Save the real transparent PNG
    timestamp = int(time.time())
    out_path = OUTPUT_DIR / f"sprite_sheet_{timestamp}.png"
    sheet.save(str(out_path), format="PNG")

    # Build a checkerboard preview for the UI (display only)
    preview = build_preview_with_checkerboard(sheet)

    progress(1.0, desc="Done!")

    return (
        preview,          # shown in gallery
        str(out_path),    # download file
        f"Sprite sheet saved to `{out_path}`\n"
        f"Size: {sheet.width}×{sheet.height}px  |  "
        f"Frames: {len(frames_rgba)}  |  "
        f"Mode: RGBA (real transparency)",
    )


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

CSS = """
#title { text-align: center; }
#subtitle { text-align: center; color: #888; margin-top: -8px; }
.frame-size-note { font-size: 0.85em; color: #888; }
"""

ANIMATION_CHOICES = list(ANIMATION_POSES.keys())
FRAME_SIZE_CHOICES = [128, 256, 512]

with gr.Blocks(title="Sprite Sheet Generator") as demo:

    gr.Markdown("# Sprite Sheet Generator", elem_id="title")
    gr.Markdown(
        "Generate game sprites with **real transparency** using Stable Diffusion 1.5 + rembg. "
        "Runs 100% locally on your Mac.",
        elem_id="subtitle",
    )

    with gr.Row():
        # ---- Left column: inputs ----
        with gr.Column(scale=2):
            gr.Markdown("### Character")
            prompt = gr.Textbox(
                label="Character description",
                placeholder=(
                    "e.g. a red-armored medieval knight with a sword, "
                    "pixel art style, top-down view"
                ),
                lines=3,
            )
            negative_prompt = gr.Textbox(
                label="Negative prompt (optional)",
                placeholder="e.g. blurry, extra limbs, text, watermark",
                lines=2,
            )

            gr.Markdown("### Animation")
            with gr.Row():
                animation_type = gr.Dropdown(
                    choices=ANIMATION_CHOICES,
                    value="walk",
                    label="Animation type",
                )
                num_frames = gr.Slider(
                    minimum=1,
                    maximum=16,
                    value=4,
                    step=1,
                    label="Number of frames",
                )

            custom_poses_text = gr.Textbox(
                label="Custom poses (one per line) — only used when animation type is 'custom'",
                placeholder=(
                    "standing, arms at sides\n"
                    "crouching, hands on knees\n"
                    "jumping, arms raised"
                ),
                lines=4,
                visible=False,
            )

            def toggle_custom_poses(anim_type: str):
                return gr.update(visible=(anim_type == "custom"))

            animation_type.change(
                toggle_custom_poses,
                inputs=animation_type,
                outputs=custom_poses_text,
            )

            gr.Markdown("### Output")
            with gr.Row():
                frame_size = gr.Radio(
                    choices=FRAME_SIZE_CHOICES,
                    value=256,
                    label="Frame size (px)",
                )
                cols = gr.Slider(
                    minimum=0,
                    maximum=16,
                    value=0,
                    step=1,
                    label="Grid columns (0 = auto)",
                )
                padding = gr.Slider(
                    minimum=0,
                    maximum=32,
                    value=2,
                    step=1,
                    label="Padding between frames (px)",
                )

            gr.Markdown("### Options")
            with gr.Row():
                alpha_matting = gr.Checkbox(
                    value=True,
                    label="Alpha matting (smoother edges)",
                )
                free_memory_after = gr.Checkbox(
                    value=True,
                    label="Free VRAM after generation",
                )

            with gr.Row():
                seed_enabled = gr.Checkbox(value=False, label="Fix random seed")
                seed = gr.Number(value=42, label="Seed", precision=0)

            generate_btn = gr.Button("Generate Sprite Sheet", variant="primary", size="lg")

        # ---- Right column: output ----
        with gr.Column(scale=3):
            gr.Markdown("### Preview (checkerboard = transparency)")
            preview_image = gr.Image(
                label="Sprite sheet preview",
                type="pil",
                interactive=False,
            )
            download_file = gr.File(
                label="Download transparent PNG",
                interactive=False,
            )
            status_text = gr.Textbox(
                label="Status",
                interactive=False,
                lines=2,
            )

    generate_btn.click(
        fn=run_pipeline,
        inputs=[
            prompt,
            negative_prompt,
            animation_type,
            num_frames,
            custom_poses_text,
            frame_size,
            cols,
            padding,
            alpha_matting,
            seed_enabled,
            seed,
            free_memory_after,
        ],
        outputs=[preview_image, download_file, status_text],
    )

    gr.Markdown(
        "**How it works:** "
        "1. Stable Diffusion 1.5 generates each frame on white background (MPS-accelerated). "
        "2. rembg cuts out the character → real RGBA alpha channel. "
        "3. Frames are assembled into a grid PNG. "
        "The downloaded file opens correctly in Unity, Godot, Aseprite, etc."
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        css=CSS,
        show_error=True,
        inbrowser=True,
    )
