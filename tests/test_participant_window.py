import os
from hashlib import sha256

import numpy as np
import pytest

from body_integration_toolkit.teleoperators.participant_window import _fit_image


def test_fit_image_centers_native_or_scaled_view_above_status_chrome():
    assert _fit_image((720, 472), (672, 376), 48) == (24, 72, 672, 376)
    x, bottom, width, height = _fit_image((400, 300), (672, 376), 48)
    assert (width, height) == (392, 219)
    assert x == 4
    assert bottom >= 48
    assert bottom + height <= 300


@pytest.mark.skipif(
    os.environ.get("BIT_PARTICIPANT_WINDOW_TEST") != "1",
    reason="opt-in participant desktop window",
)
def test_native_window_probe_matches_the_exact_payload():
    glfw = pytest.importorskip("glfw")
    from PIL import Image

    from body_integration_toolkit.teleoperators.participant_window import (
        ParticipantWindow,
    )

    create_window = glfw.create_window

    def unfocused(*args):
        glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
        glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.FALSE)
        return create_window(*args)

    glfw.create_window = unfocused
    try:
        window = ParticipantWindow(
            participant="A",
            destination="participant-a",
            camera="head_left",
            image_size=(672, 376),
        )
    finally:
        glfw.create_window = create_window
    try:
        rgb = np.zeros((376, 672, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.arange(376, dtype=np.uint8)[:, None]
        rgb[:, :, 1] = (np.arange(672, dtype=np.uint32)[None, :] % 256).astype(np.uint8)
        rgb[:, :, 2] = 80
        display_time, proof = window.present(rgb, "probe status")
        assert display_time > 0
        assert proof["matches_payload"] is True
        assert proof["sha256"] == proof["expected_sha256"]
        assert (proof["width"], proof["height"]) == (672, 376)
        glfw.set_window_size(window._window, 400, 300)
        glfw.poll_events()
        _, scaled = window.present(rgb, "scaled probe")
        assert scaled["scaling"] == "nearest" and scaled["swap_completed"]
        size = (scaled["width"], scaled["height"])
        expected_pixels = Image.fromarray(rgb).resize(size, Image.Resampling.NEAREST)
        assert scaled["sha256"] == sha256(expected_pixels.tobytes()).hexdigest()
    finally:
        window.close()
