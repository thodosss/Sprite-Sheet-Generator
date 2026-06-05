"""
app.py — Gradio web UI for the Sprite Sheet Generator.
Run with: python app.py
Opens at http://localhost:7860
"""

from __future__ import annotations

import time
from pathlib import Path

import gradio as gr

from assembler import build_sprite_sheet, build_preview_with_checkerboard
from generator import (
    ANIMATION_POSES,
    DEFAULT_MODEL,
    MODEL_REGISTRY,
    generate_frames,
    unload_pipeline,
)
from remover import remove_background_batch

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    model_key: str,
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

    # Parse custom poses when animation type is 'custom'
    custom_poses: list[str] | None = None
    if animation_type == "custom":
        lines = [ln.strip() for ln in custom_poses_text.splitlines() if ln.strip()]
        if not lines:
            raise gr.Error("Enter at least one custom pose (one per line).")
        custom_poses = lines
        num_frames = len(lines)

    resolved_seed = seed if seed_enabled else None
    config = MODEL_REGISTRY[model_key]

    # ---- Stage 1: Generation ----
    progress(0, desc=f"Loading {model_key.split('—')[0].strip()}…")

    def gen_progress(done, total):
        progress(done / (total * 3), desc=f"Generating frame {done}/{total}…")

    frames_rgb = generate_frames(
        base_prompt=prompt,
        negative_prompt=negative_prompt,
        animation_type=animation_type,
        num_frames=num_frames,
        custom_poses=custom_poses,
        frame_size=frame_size,
        seed=resolved_seed,
        model_key=model_key,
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

    sheet = build_sprite_sheet(
        frames=frames_rgba,
        frame_size=frame_size,
        cols=cols if cols > 0 else None,
        rows=None,
        padding=padding,
    )

    # Save the real transparent PNG
    timestamp = int(time.time())
    out_path = OUTPUT_DIR / f"sprite_sheet_{timestamp}.png"
    sheet.save(str(out_path), format="PNG")

    # Build checkerboard preview for the UI (display only — not the download file)
    preview = build_preview_with_checkerboard(sheet)

    progress(1.0, desc="Done!")

    model_short = model_key.split("—")[0].strip()
    return (
        preview,
        str(out_path),
        f"✓ {model_short}  |  {sheet.width}×{sheet.height}px  |  "
        f"{len(frames_rgba)} frames  |  RGBA transparent PNG\n"
        f"Saved → {out_path}",
    )


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

CSS = """
#title  { text-align: center; }
#subtitle { text-align: center; color: #888; margin-top: -8px; }
"""

ANIMATION_CHOICES = list(ANIMATION_POSES.keys())
FRAME_SIZE_CHOICES = [128, 256, 512]
MODEL_CHOICES = list(MODEL_REGISTRY.keys())

with gr.Blocks(title="Sprite Sheet Generator") as demo:

    gr.Markdown("# Sprite Sheet Generator", elem_id="title")
    gr.Markdown(
        "Generate game sprites with **real alpha-channel transparency** "
        "using local AI models + rembg. Runs 100% on your Mac.",
        elem_id="subtitle",
    )

    with gr.Row():
        # ---- Left column: inputs ----
        with gr.Column(scale=2):

            # Model selection
            gr.Markdown("### Model")
            model_selector = gr.Dropdown(
                choices=MODEL_CHOICES,
                value=DEFAULT_MODEL,
                label="Generation model",
                info="Switch models to change style. First use downloads weights (~4–7 GB).",
            )
            model_description = gr.Textbox(
                value=MODEL_REGISTRY[DEFAULT_MODEL]["description"],
                label="About this model",
                interactive=False,
                lines=2,
            )

            def update_model_description(key: str) -> str:
                return MODEL_REGISTRY[key]["description"]

            model_selector.change(
                update_model_description,
                inputs=model_selector,
                outputs=model_description,
            )

            # Character prompt
            gr.Markdown("### Character")
            prompt = gr.Textbox(
                label="Character description",
                placeholder=(
                    "e.g. a blue-armored medieval knight with a sword, "
                    "fantasy RPG style, full body"
                ),
                lines=3,
            )
            negative_prompt = gr.Textbox(
                label="Negative prompt (optional)",
                placeholder="e.g. blurry, extra limbs, text, watermark, multiple characters",
                lines=2,
            )

            # Animation settings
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
                label="Custom poses — one per line (only used when animation type is 'custom')",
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

            # Output settings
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

            # Options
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
            model_selector,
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
        "1. Selected model generates each frame on a white background (MPS-accelerated on Apple Silicon). "
        "2. rembg + BiRefNet removes the background → real RGBA alpha channel. "
        "3. Frames are assembled into a transparent grid PNG. "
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
