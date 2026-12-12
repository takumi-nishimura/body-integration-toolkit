"""Shared scheduling and references for pre-command RGB camera captures."""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256

import numpy as np


def positive_capture_interval(value: object, field: str) -> int | None:
    """Validate an optional control-tick capture interval."""
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def configured_capture_every(config: dict, override: int | None = None) -> int | None:
    """Resolve the experiment interval, letting an explicit caller value win."""
    value = override if override is not None else config.get("capture_every_ticks")
    return positive_capture_interval(value, "capture_every_ticks")


def capture_manifest(every_ticks: int | None, *, snapshot_key: str | None) -> dict:
    """Describe when camera snapshots belong in the control causality chain."""
    return {
        "phase": "before_command",
        "every_ticks": every_ticks,
        "snapshot_key": snapshot_key,
        "head_image_alias": "head_center",
    }


def episode_path_segment(episode_id: str) -> str:
    """Encode an episode ID as one lowercase, case-insensitively unique path part."""
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError("Episode IDs used for camera captures must be nonempty")
    raw = episode_id.encode("utf-8")
    parts = []
    for byte in raw:
        if 97 <= byte <= 122 or 48 <= byte <= 57 or byte in (45, 95):
            parts.append(chr(byte))
        else:
            parts.append(f"%{byte:02x}")
    encoded = "".join(parts)
    # Keep the directory component within 255 bytes. A literal tilde is encoded
    # as %7e above, so short IDs cannot use the digest namespace.
    return encoded if len(encoded) <= 255 else "~" + sha256(raw).hexdigest()


def camera_frame_references(
    images: Iterable[str],
    *,
    episode_id: str,
    tick: int,
    source_time_ns: int,
    available_time_ns: int,
    clock_id: str,
) -> dict[str, dict]:
    """Build unique logical references for one simultaneous multi-camera capture.

    The episode ID is encoded only for the filesystem path in a form that is
    unique on case-insensitive filesystems. Logical capture and frame IDs keep
    the recorded episode ID unchanged.
    """
    capture_id = f"{episode_id}/{tick}"
    episode_path = episode_path_segment(episode_id)
    return {
        camera: {
            "camera_id": camera,
            "frame_id": f"{capture_id}/{camera}",
            "capture_id": capture_id,
            "calibration_ref": camera,
            "clock_id": clock_id,
            "source_time_ns": source_time_ns,
            "available_time_ns": available_time_ns,
            "encoding": "rgb8",
            "path": f"images/{episode_path}/{tick:06d}/{camera}.png",
        }
        for camera in images
    }


def capture_head_views(
    body, *, episode_id: str, tick: int, frame: dict, clock_id: str
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Capture all configured head views and describe them on the session clock."""
    capture = getattr(body, "capture_head_rgb", None)
    images = capture() if callable(capture) else {}
    if not images:
        return {}, {}
    refs = camera_frame_references(
        images,
        episode_id=episode_id,
        tick=tick,
        source_time_ns=frame["time_ns"],
        available_time_ns=frame["decision_ns"],
        clock_id=clock_id,
    )
    return images, refs
