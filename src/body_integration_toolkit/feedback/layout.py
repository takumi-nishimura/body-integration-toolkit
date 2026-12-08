"""Pure display geometry and text helpers shared by screen feedback surfaces.

Nothing here imports a GUI toolkit, so layouts can be tested on headless CI.
Rectangles are ``(left, bottom, width, height)`` in framebuffer pixels with the
origin at the bottom left, as in OpenGL and MuJoCo.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from textwrap import wrap
from typing import Any

import numpy as np

from .base import require_rgb

Rect = tuple[int, int, int, int]
# Reading order of the four-view operator layout used by the keyboard display.
QUAD_CAMERAS = ("overview", "head_center", "head_left", "head_right")
QUAD_TITLES = ("1 Overview", "2 Virtual center", "3 Stereo left", "4 Stereo right")
OVERVIEW_ASPECT = (16, 10)
_BLANK = (14, 19, 23)


def fit_image(
    framebuffer: tuple[int, int], image: tuple[int, int], footer: int
) -> Rect:
    """Center an image viewport above the footer without enlarging it."""
    width, height = framebuffer
    image_w, image_h = image
    available_w = max(1, width - 8)
    available_h = max(1, height - footer - 8)
    scale = min(1.0, available_w / image_w, available_h / image_h)
    view_w = max(1, int(image_w * scale))
    view_h = max(1, int(image_h * scale))
    x = (width - view_w) // 2
    bottom = footer + max(0, (height - footer - view_h) // 2)
    return x, bottom, view_w, view_h


def quad_panels(
    width: int,
    height: int,
    line: int,
    footer: int,
    sizes: Sequence[tuple[int, int]],
    selected: int | None = None,
) -> Iterator[tuple[int, Rect, Rect]]:
    """Yield ``(index, view, title_bar)`` in top-left reading order.

    Four views share a 2 x 2 grid, or one selected view fills the area. Each view
    keeps the aspect ratio of its entry in ``sizes``.
    """
    if len(sizes) != 4:
        raise ValueError("The four-view layout needs four source sizes")
    indices = range(4) if selected is None else (selected,)
    side = 2 if selected is None else 1
    gap = max(2, line // 5)
    for cell, index in enumerate(indices):
        col, row = cell % side, side - 1 - cell // side
        x, y = col * width // side, footer + row * (height - footer) // side
        cell_w = (col + 1) * width // side - x
        cell_h = footer + (row + 1) * (height - footer) // side - y
        source_w, source_h = sizes[index]
        scale = max(
            0.0, min((cell_w - gap) / source_w, (cell_h - line - gap) / source_h)
        )
        view_w, view_h = round(source_w * scale), round(source_h * scale)
        bottom = y + (cell_h - line - view_h) // 2
        yield (
            index,
            (x + (cell_w - view_w) // 2, bottom, view_w, view_h),
            (x, y + cell_h - line, cell_w, line),
        )


def wrap_status_lines(
    text: str, width: int, glyph_width: Callable[[str], int]
) -> list[str]:
    """Keep explicit line breaks, replace non-ASCII, and wrap to ``width`` pixels."""
    lines = []
    for raw in text.splitlines():
        line = "".join(c if " " <= c <= "~" else "?" for c in raw)
        glyphs = [max(1, int(glyph_width(c))) for c in line]
        if sum(glyphs) > width:
            lines.extend(wrap(line, max(1, width // max(glyphs))))
        else:
            lines.append(line)
    return lines or [""]


def nearest_resize(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize with pixel-center nearest-neighbor sampling and no interpolation."""
    image = require_rgb(rgb)
    if image.shape[:2] == (height, width):
        return image
    if width < 1 or height < 1:
        raise ValueError("A resized image needs a positive size")
    rows = ((np.arange(height) + 0.5) * image.shape[0] / height).astype(np.intp)
    cols = ((np.arange(width) + 0.5) * image.shape[1] / width).astype(np.intp)
    return np.ascontiguousarray(image[rows[:, None], cols[None, :]])


def body_status_lines(body_state: Mapping[str, Any] | None) -> list[str]:
    """Summarize measured arm positions and gripper openings in plain ASCII."""
    if not body_state:
        return []
    parts = []
    for arm, state in sorted((body_state.get("states") or {}).items()):
        position = (state.get("pose") or {}).get("position")
        if position and len(position) == 3:
            x, y, z = position
            parts.append(f"{arm} ({x:.3f},{y:.3f},{z:.3f})")
    for arm, hand in sorted((body_state.get("hand_states") or {}).items()):
        opening = hand.get("opening_fraction")
        if isinstance(opening, int | float):
            parts.append(f"{arm} grip {opening:.2f}")
    lines = []
    lifecycle = body_state.get("lifecycle_state")
    if lifecycle:
        lines.append(f"body {lifecycle}")
    if parts:
        lines.append("  ".join(parts))
    return lines


def compose_quad(
    frames: Mapping[str, np.ndarray | None],
    *,
    cell_size: tuple[int, int],
    order: Sequence[str] = QUAD_CAMERAS,
) -> np.ndarray:
    """Tile up to four camera images 2 x 2 in reading order; missing ones are blank."""
    if len(order) != 4:
        raise ValueError("The four-view mosaic needs four camera IDs")
    cell_w, cell_h = cell_size
    mosaic = np.empty((2 * cell_h, 2 * cell_w, 3), dtype=np.uint8)
    mosaic[:] = _BLANK
    for index, camera in enumerate(order):
        image = frames.get(camera)
        if image is None:
            continue
        row, col = divmod(index, 2)
        image_h, image_w = image.shape[:2]
        scale = min(1.0, cell_w / image_w, cell_h / image_h)
        w, h = max(1, int(image_w * scale)), max(1, int(image_h * scale))
        top = row * cell_h + (cell_h - h) // 2
        left = col * cell_w + (cell_w - w) // 2
        mosaic[top : top + h, left : left + w] = nearest_resize(image, w, h)
    return mosaic
