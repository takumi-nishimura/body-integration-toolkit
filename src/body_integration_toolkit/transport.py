"""Wire codecs shared by dora adapter nodes."""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
from typing import Any, TypeGuard

import numpy as np


def is_field_dict(value: object) -> TypeGuard[dict[str, Any]]:
    """Narrow a decoded object to named fields without assuming value types."""
    return isinstance(value, dict) and all(isinstance(key, str) for key in value)


def rgb_sha256(rgb: np.ndarray) -> str:
    """Hash the exact C-ordered byte stream of one RGB uint8 image."""
    array = np.ascontiguousarray(rgb, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape) < 1:
        raise ValueError("Expected a nonempty H x W x 3 RGB image")
    return sha256(array.tobytes()).hexdigest()


def viewport_rgb(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return the source RGB pixels at the terminal's nearest-neighbor display size."""
    if rgb.shape[:2] == (height, width):
        return rgb
    from PIL import Image

    return np.asarray(
        Image.fromarray(rgb).resize((width, height), Image.Resampling.NEAREST)
    )


def arrow_packet(payload: Mapping[str, Any], *, binary_key: str | None = None):
    """Encode a JSON-safe payload plus at most one binary field in one Arrow row."""
    import pyarrow as pa

    data = dict(payload)
    binary = b""
    if binary_key is not None:
        value = data.pop(binary_key)
        if not isinstance(value, bytes):
            raise TypeError(f"{binary_key} must be bytes")
        binary = value
    text = json.dumps(data, allow_nan=False, separators=(",", ":"))
    row = {
        "schema_version": 1,
        "message_type": data.get("message_type", ""),
        "json": text,
        "binary": binary,
    }
    return pa.array([row])


def decode_arrow_packet(value: Any, *, binary_key: str | None = None) -> dict:
    """Decode one Arrow row produced by arrow_packet."""
    rows = value.to_pylist()
    if len(rows) != 1:
        raise ValueError("Expected one participant message row")
    row = rows[0]
    if not isinstance(row, dict):
        raise TypeError("Participant envelope must be an object")
    if type(row.get("schema_version")) is not int or row["schema_version"] != 1:
        raise ValueError("Unsupported participant envelope schema")
    payload = json.loads(row["json"])
    if not isinstance(payload, dict):
        raise TypeError("Participant payload must be an object")
    message_type = row.get("message_type")
    if (
        not isinstance(message_type, str)
        or not message_type
        or message_type != payload.get("message_type")
    ):
        raise ValueError("Participant envelope type mismatch")
    if binary_key is not None:
        payload[binary_key] = row["binary"]
    return payload


def encode_png(rgb: np.ndarray) -> bytes:
    """Encode one RGB array as PNG for transport without changing its pixels."""
    from PIL import Image

    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return stream.getvalue()


def decode_png(data: bytes) -> np.ndarray:
    """Decode a transported PNG into the original RGB pixel array."""
    from PIL import Image

    with Image.open(BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
