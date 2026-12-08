"""Focused keyboard input and verified RGB presentation for one participant."""

from __future__ import annotations

import hashlib
import sys
from contextlib import ExitStack
from threading import current_thread, main_thread
from time import monotonic_ns
from typing import Any, cast

import glfw
import mujoco
import numpy as np

from ..transport import viewport_rgb
from .teleop_window import _font_scale, _status_lines

mj = cast(Any, mujoco)
_KEYS = {
    getattr(glfw, f"KEY_{name}"): name
    for name in (*"WSADEQ", *"IKJLOU", *"RFYH", "N", "ENTER", "ESCAPE")
}
_SHIFT_KEYS = (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT)
_BACKGROUND = (0.045, 0.055, 0.065)
_HEADER = (0.11, 0.16, 0.19)
_CONTROLS = (
    "Both arms  W/S A/D E/Q  and  I/K J/L O/U    Shift rotates",
    "Enter rearm    N next trial    Esc finish",
)


def _fit_image(
    framebuffer: tuple[int, int], image: tuple[int, int], footer: int
) -> tuple[int, int, int, int]:
    """Center an integer nearest-neighbor image viewport above the footer."""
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


class ParticipantWindow:
    """Own one terminal window and its keyboard, focus and presentation proof."""

    def __init__(
        self,
        *,
        participant: str,
        destination: str,
        camera: str,
        image_size: tuple[int, int],
        focus_on_open: bool = True,
    ) -> None:
        if current_thread() is not main_thread():
            raise RuntimeError("Create participant windows on the Python main thread")
        self._events: list[tuple[str, bool, int]] = []
        self._shifts: set[int] = set()
        self._reported_close = False
        self._image_size = image_size
        self._model = mj.MjModel.from_xml_string("<mujoco/>")
        with ExitStack() as setup:
            if not glfw.init():
                raise RuntimeError("GLFW could not initialize a desktop display")
            setup.callback(glfw.terminate)
            glfw.default_window_hints()
            if not focus_on_open:
                glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
                glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.FALSE)
            if sys.platform == "darwin":
                glfw.window_hint(glfw.SCALE_FRAMEBUFFER, glfw.FALSE)
            image_w, image_h = image_size
            width, height = max(image_w, 720), image_h + 96
            window = glfw.create_window(
                width,
                height,
                f"Participant {participant} - {camera} - {destination}",
                None,
                None,
            )
            if not window:
                raise RuntimeError("GLFW could not create the participant window")
            setup.callback(glfw.destroy_window, window)
            self._window = window
            glfw.make_context_current(window)
            glfw.swap_interval(0)
            pixel_width, _ = glfw.get_framebuffer_size(window)
            self._context = mj.MjrContext(self._model, _font_scale(window, pixel_width))
            setup.callback(self._context.free)
            setup.callback(glfw.make_context_current, window)
            glfw.set_key_callback(window, self._on_key)
            glfw.set_window_focus_callback(window, self._on_focus)
            glfw.set_window_close_callback(window, self._on_close)
            self._cleanup = setup.pop_all()

    def _on_key(self, window, key, scancode, action, mods) -> None:
        if action not in (glfw.PRESS, glfw.RELEASE):
            return
        down = action == glfw.PRESS
        if key in _SHIFT_KEYS:
            was_down = bool(self._shifts)
            if down:
                self._shifts.add(key)
            else:
                self._shifts.discard(key)
            if bool(self._shifts) != was_down:
                self._events.append(("SHIFT", bool(self._shifts), monotonic_ns()))
        elif key in _KEYS:
            self._events.append((_KEYS[key], down, monotonic_ns()))

    def _on_focus(self, window, focused) -> None:
        if not focused:
            self._shifts.clear()
            self._events.append(("FOCUS_LOST", True, monotonic_ns()))

    def _on_close(self, window) -> None:
        if not self._reported_close:
            self._events.append(("CLOSE", True, monotonic_ns()))
            self._reported_close = True

    def poll_timed(self) -> list[tuple[str, bool, int]]:
        """Return new edges in delivery order with their local monotonic callback times."""
        if self._window is None:
            return []
        glfw.poll_events()
        # GLFW does not invoke the close callback for a programmatic close flag.
        if not self._reported_close and glfw.window_should_close(self._window):
            self._on_close(self._window)
        events, self._events = self._events, []
        return events

    def poll(self) -> list[tuple[str, bool]]:
        """Return new key, focus and close edges in delivery order."""
        return [(key, pressed) for key, pressed, _time in self.poll_timed()]

    def present(self, rgb: np.ndarray, status_text: str = "") -> tuple[int, dict]:
        """Draw one RGB frame, probe its framebuffer pixels, then swap buffers.

        The proof means the client composed the payload into its GLFW framebuffer,
        read back the complete image viewport bit-for-bit before swap, and completed
        the swap call. It does not mean that a human participant saw or understood it.
        """
        if self._window is None or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected an open window and one H x W x 3 RGB image")
        source = np.ascontiguousarray(rgb, dtype=np.uint8)
        source_hash = hashlib.sha256(source.tobytes()).hexdigest()
        source_width, source_height = source.shape[1], source.shape[0]
        width, height = glfw.get_framebuffer_size(self._window)
        if not width or not height:
            raise RuntimeError("The participant window has no drawable framebuffer")
        glfw.make_context_current(self._window)
        ctx = self._context
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, ctx)
        font_scale = _font_scale(self._window, width)
        if font_scale != ctx.fontScale:
            mj.mjr_changeFont(font_scale, ctx)
        line = ctx.charHeight + max(4, ctx.charHeight // 4)
        status = _status_lines(status_text, width, ctx)
        controls = _status_lines("\n".join(_CONTROLS), width, ctx)
        footer = line * (len(status) + len(controls))
        x, bottom, view_w, view_h = _fit_image(
            (width, height), (source_width, source_height), footer
        )
        image = viewport_rgb(source, view_w, view_h)
        scaling = (
            "none" if (view_w, view_h) == (source_width, source_height) else "nearest"
        )
        mj.mjr_rectangle(mj.MjrRect(0, 0, width, height), *_BACKGROUND, 1)
        viewport = mj.MjrRect(x, bottom, view_w, view_h)
        mj.mjr_drawPixels(np.flipud(image).copy().ravel(), None, viewport, ctx)
        rows = [*controls, *status]
        for row, text in enumerate(reversed(rows)):
            mj.mjr_label(
                mj.MjrRect(0, row * line, width, line),
                mj.mjtFont.mjFONT_NORMAL,
                text,
                *_HEADER,
                1,
                0.94,
                0.97,
                0.98,
                ctx,
            )
        readback = np.empty((view_h, view_w, 3), dtype=np.uint8)
        mj.mjr_readPixels(readback, None, viewport, ctx)
        observed = np.flipud(readback).copy()
        expected_hash = hashlib.sha256(image.tobytes()).hexdigest()
        observed_hash = hashlib.sha256(observed.tobytes()).hexdigest()
        glfw.swap_buffers(self._window)
        display_time = monotonic_ns()
        return display_time, {
            "method": "glfw_framebuffer_rgb_readback_before_swap",
            "matches_payload": bool(observed_hash == expected_hash),
            "sha256": observed_hash,
            "expected_sha256": expected_hash,
            "payload_sha256": source_hash,
            "payload_width": source_width,
            "payload_height": source_height,
            "width": view_w,
            "height": view_h,
            "scaling": scaling,
            "swap_completed": True,
        }

    def close(self) -> None:
        self._window = None
        self._cleanup.close()
