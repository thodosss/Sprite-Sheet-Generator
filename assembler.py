"""
assembler.py — Sprite sheet assembly module for the Sprite Sheet Generator.

This module takes a list of RGBA frames produced by remover.py and arranges
them into a single sprite sheet PNG with genuine alpha-channel transparency.

Key design decisions
--------------------
- The output image mode is always RGBA. Alpha = 0 means fully transparent;
  there are no fake checkerboard backgrounds, no black cell borders.
- Every frame is scaled to a uniform cell size (frame_size × frame_size) while
  preserving its aspect ratio. The scaled frame is centred on a transparent
  canvas so that all cells in the grid are identically sized — a requirement
  for most game engine sprite sheet importers (Unity, Godot, Phaser, etc.).
- Frames are pasted using their own alpha channel as the paste mask, so
  semi-transparent edge pixels (from alpha matting) are composited correctly.
- The grid layout is either computed automatically (approximately square) or
  specified explicitly by the caller (cols × rows).
- An optional transparent gap (padding) between cells can be used to make
  individual frames easier to identify visually.

The checkerboard preview helper (build_preview_with_checkerboard) exists
solely for display in the Gradio UI — it composites the transparent sheet
over a grey checker pattern to make transparency visible. The downloaded file
is always the raw RGBA PNG, not the preview.
"""

from __future__ import annotations

import math
from pathlib import Path
from PIL import Image


def _auto_grid(num_frames: int) -> tuple[int, int]:
    """
    Compute a roughly square (cols, rows) grid for num_frames cells.

    For example:
      4 frames → (2, 2)
      6 frames → (3, 2)
      8 frames → (3, 3)  [one empty cell in the last row]
    """
    cols = math.ceil(math.sqrt(num_frames))
    rows = math.ceil(num_frames / cols)
    return cols, rows


def resize_to_uniform(
    frames: list[Image.Image],
    frame_size: int,
) -> list[Image.Image]:
    """
    Scale and centre each frame onto a frame_size × frame_size transparent canvas.

    Steps for each frame:
      1. Convert to RGBA if needed (preserves any existing transparency).
      2. Scale so that the longest side equals frame_size, keeping aspect ratio
         (PIL's thumbnail() method — never upscales, so use LANCZOS for quality).
      3. Paste the scaled frame centred on a blank (fully transparent) canvas of
         exactly frame_size × frame_size pixels, using the frame's alpha as mask.

    This ensures that:
      - All cells in the sprite sheet are the same pixel dimensions.
      - The subject is centred within its cell regardless of how rembg cropped it.
      - No frame content is clipped.

    Parameters
    ----------
    frames : list[PIL.Image.Image]
        Input frames in any PIL mode.
    frame_size : int
        Target cell dimension in pixels (both width and height).

    Returns
    -------
    list[PIL.Image.Image]
        Uniformly sized RGBA frames.
    """
    results: list[Image.Image] = []
    for frame in frames:
        if frame.mode != "RGBA":
            frame = frame.convert("RGBA")

        # thumbnail() shrinks in-place so we work on a copy
        thumb = frame.copy()
        thumb.thumbnail((frame_size, frame_size), Image.LANCZOS)

        # Create a fully transparent canvas and paste the thumbnail centred
        canvas = Image.new("RGBA", (frame_size, frame_size), (0, 0, 0, 0))
        x_off = (frame_size - thumb.width) // 2
        y_off = (frame_size - thumb.height) // 2
        canvas.paste(thumb, (x_off, y_off), mask=thumb.split()[3])
        results.append(canvas)

    return results


def build_sprite_sheet(
    frames: list[Image.Image],
    frame_size: int = 256,
    cols: int | None = None,
    rows: int | None = None,
    padding: int = 0,
    output_path: str | Path | None = None,
) -> Image.Image:
    """
    Assemble a list of RGBA frames into a single sprite sheet image.

    The sheet is a single RGBA PNG where each cell is exactly frame_size ×
    frame_size pixels. Cells are arranged in row-major order (left to right,
    top to bottom). If the number of frames doesn't fill the last row, the
    remaining cells are left fully transparent (alpha = 0).

    Parameters
    ----------
    frames : list[PIL.Image.Image]
        Source frames in any PIL mode. Converted to RGBA and resized internally.
    frame_size : int
        Pixel dimension of each cell (width = height = frame_size).
    cols : int | None
        Number of grid columns. Auto-computed for a square-ish layout if None.
    rows : int | None
        Number of grid rows. Derived from cols if None and cols is given.
        If both are None, _auto_grid() decides both.
    padding : int
        Transparent gap in pixels between adjacent cells (not added on the
        outer edges of the sheet). Useful for debugging cell boundaries.
    output_path : str | Path | None
        If provided, the finished sheet is saved here as a PNG file.
        Parent directories are created automatically. The saved file uses
        full RGBA colour with lossless PNG compression — no quality loss.

    Returns
    -------
    PIL.Image.Image
        The assembled sprite sheet in RGBA mode.

    Raises
    ------
    ValueError
        If frames is empty.
    """
    if not frames:
        raise ValueError("frames list is empty")

    # Normalise all frames to uniform cell size before layout
    uniform_frames = resize_to_uniform(frames, frame_size)
    num_frames = len(uniform_frames)

    # Resolve grid dimensions — support partial specification
    if cols is None and rows is None:
        cols, rows = _auto_grid(num_frames)
    elif cols is None:
        cols = math.ceil(num_frames / rows)
    elif rows is None:
        rows = math.ceil(num_frames / cols)

    # Cell stride = frame size + inter-cell gap
    cell = frame_size + padding
    # No trailing padding on the right edge or bottom edge
    sheet_width  = cols * cell - padding
    sheet_height = rows * cell - padding

    # Start with a fully transparent sheet
    sheet = Image.new("RGBA", (sheet_width, sheet_height), (0, 0, 0, 0))

    for idx, frame in enumerate(uniform_frames):
        col = idx % cols
        row = idx // cols
        x = col * cell
        y = row * cell
        # Use the frame's alpha channel as the paste mask so that semi-
        # transparent edge pixels from alpha matting are composited correctly
        # rather than being replaced with solid white or black.
        sheet.paste(frame, (x, y), mask=frame.split()[3])

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # PNG is the only common raster format that supports a full alpha channel;
        # JPEG does not support transparency at all.
        sheet.save(str(output_path), format="PNG")
        print(f"[assembler] Saved sprite sheet → {output_path}")

    return sheet


def build_preview_with_checkerboard(sheet: Image.Image) -> Image.Image:
    """
    Composite the transparent sprite sheet over a grey checkerboard for display.

    This is used exclusively for the Gradio UI preview so that transparent areas
    are visible to the user (browsers and image viewers typically show white for
    transparency, making it hard to tell if the alpha channel is correct).

    The returned image is RGB (no alpha channel) and should NOT be used as the
    downloadable file — it is purely a visual aid. The caller's sheet argument
    is not modified.

    Parameters
    ----------
    sheet : PIL.Image.Image
        The RGBA sprite sheet to preview.

    Returns
    -------
    PIL.Image.Image
        RGB image: the sprite sheet composited over a grey checkerboard.
    """
    w, h = sheet.size
    tile = 16  # size of each checker square in pixels

    # Build the checkerboard background as an RGB image
    checker = Image.new("RGB", (w, h))
    light = (200, 200, 200)
    dark  = (150, 150, 150)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            # Alternate colour based on the parity of the tile coordinates
            color = light if ((x // tile) + (y // tile)) % 2 == 0 else dark
            for py in range(min(tile, h - y)):
                for px in range(min(tile, w - x)):
                    checker.putpixel((x + px, y + py), color)

    # Composite: paste the RGBA sheet over the checker using its alpha as mask
    preview = checker.copy()
    preview.paste(sheet, (0, 0), mask=sheet.split()[3])
    return preview
