"""Production-shaped participant presentation fixtures shared by tests."""

from __future__ import annotations

import hashlib

import numpy as np

PRODUCTION_WIDTH = 672
PRODUCTION_HEIGHT = 376


def production_rgb(seed: int = 0) -> np.ndarray:
    """Build a deterministic RGB image with the production head-camera shape."""
    y, x = np.indices((PRODUCTION_HEIGHT, PRODUCTION_WIDTH))
    return np.stack(
        (
            (x + seed) % 256,
            (y * 3 + seed) % 256,
            (x // 2 + y + seed) % 256,
        ),
        axis=-1,
    ).astype(np.uint8)


def rgb_sha256(rgb: np.ndarray) -> str:
    """Hash the exact C-ordered RGB byte stream independently of transport code."""
    return hashlib.sha256(
        np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    ).hexdigest()


def production_framebuffer_proof(rgb: np.ndarray, **overrides) -> dict:
    """Describe a complete unscaled framebuffer readback and successful swap."""
    digest = rgb_sha256(rgb)
    proof = {
        "method": "glfw_framebuffer_rgb_readback_before_swap",
        "matches_payload": True,
        "sha256": digest,
        "expected_sha256": digest,
        "payload_sha256": digest,
        "payload_width": PRODUCTION_WIDTH,
        "payload_height": PRODUCTION_HEIGHT,
        "width": PRODUCTION_WIDTH,
        "height": PRODUCTION_HEIGHT,
        "swap_completed": True,
    }
    proof.update(overrides)
    return proof
