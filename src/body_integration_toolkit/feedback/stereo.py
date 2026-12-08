"""Pure left/right camera pairing shared by stereo screens and HMDs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import frame_evidence_error, require_rgb


class StereoPairError(ValueError):
    """Two eye images cannot form one simultaneous stereo presentation."""


@dataclass(frozen=True)
class StereoFrame:
    """One left/right image pair taken from the same capture."""

    capture_id: str
    left: np.ndarray
    right: np.ndarray
    left_metadata: dict[str, Any]
    right_metadata: dict[str, Any]


def capture_key(metadata: dict[str, Any]) -> str:
    """Return the capture that one camera frame belongs to.

    Frames from one simultaneous multi-camera capture share ``capture_id``. Older
    producers without it are paired by episode and tick, never by arrival order.
    """
    capture = metadata.get("capture_id")
    if isinstance(capture, str) and capture:
        return capture
    episode, tick = metadata.get("episode_id"), metadata.get("tick")
    if isinstance(episode, str) and episode and type(tick) is int and tick >= 0:
        return f"{episode}/{tick}"
    raise StereoPairError("A stereo eye frame needs capture_id or episode_id and tick")


# These fields describe one eye image or its file, not the composed stereo pair.
_PER_EYE_METADATA = frozenset(
    {
        "camera_id",
        "camera_sequence",
        "calibration_ref",
        "frame_id",
        "height",
        "path",
        "rgb_sha256",
        "width",
    }
)


def _same_metadata_value(left: Any, right: Any) -> bool:
    try:
        return bool(left == right)
    except ValueError:
        return False


def stereo_pair_metadata(pair: StereoFrame, *, camera_id: str) -> dict[str, Any]:
    """Build pair-level metadata without losing shared stimulus-operation fields.

    Fields that are identical in both eyes (for example a delay node's release
    time) stay at the top level. Per-eye identity, dimensions, hashes and file
    paths remain only under ``left`` and ``right`` because copying them onto the
    composed pair would make false claims about the stereo payload.
    """
    metadata = {
        key: value
        for key, value in pair.left_metadata.items()
        if key not in _PER_EYE_METADATA
        and key in pair.right_metadata
        and _same_metadata_value(value, pair.right_metadata[key])
    }
    episode_id = pair.left_metadata.get("episode_id")
    if episode_id is None:
        episode_id = pair.right_metadata.get("episode_id")
    tick = pair.left_metadata.get("tick")
    if tick is None:
        tick = pair.right_metadata.get("tick")
    metadata.update(
        {
            "camera_id": camera_id,
            "capture_id": pair.capture_id,
            "frame_id": pair.capture_id,
            "episode_id": episode_id,
            "tick": tick,
            "left": pair.left_metadata,
            "right": pair.right_metadata,
        }
    )
    return metadata


class StereoFramePairer:
    """Collect one frame per eye and release a pair once both share a capture.

    A newer capture on either eye discards any older incomplete capture, so a lost
    eye frame never pairs with an image from a different instant. Another frame
    for the capture that was just released is rejected as a duplicate.
    """

    def __init__(
        self,
        left_camera_id: str,
        right_camera_id: str,
        *,
        validate_evidence: bool = True,
    ) -> None:
        if not left_camera_id or not right_camera_id:
            raise StereoPairError("Stereo pairing needs two camera IDs")
        if left_camera_id == right_camera_id:
            raise StereoPairError("Stereo pairing needs distinct left and right IDs")
        self.left_camera_id = left_camera_id
        self.right_camera_id = right_camera_id
        self.validate_evidence = validate_evidence
        self._capture: str | None = None
        self._pending: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        self._completed: set[str] = set()
        self.dropped_captures = 0

    @property
    def camera_ids(self) -> tuple[str, str]:
        return self.left_camera_id, self.right_camera_id

    def eye(self, camera_id: str) -> str:
        """Map one camera ID to ``left`` or ``right``."""
        if camera_id == self.left_camera_id:
            return "left"
        if camera_id == self.right_camera_id:
            return "right"
        raise StereoPairError(f"{camera_id!r} is not part of this stereo pair")

    def add(
        self, camera_id: str, rgb: np.ndarray, metadata: dict[str, Any] | None = None
    ) -> StereoFrame | None:
        """Store one eye image and return the pair when it becomes complete."""
        eye = self.eye(camera_id)
        meta = dict(metadata or {})
        capture = capture_key(meta)
        image = require_rgb(rgb)
        evidence_error = (
            frame_evidence_error(image, meta) if self.validate_evidence else None
        )
        if evidence_error is not None:
            raise StereoPairError(f"{eye} eye frame {evidence_error}")
        if capture in self._completed:
            raise StereoPairError(f"capture {capture!r} was already presented")
        if capture != self._capture:
            if self._pending:
                self.dropped_captures += 1
            self._pending = {}
            self._capture = capture
        if eye in self._pending:
            raise StereoPairError(f"duplicate {eye} eye frame for capture {capture!r}")
        self._pending[eye] = (image, meta)
        if len(self._pending) < 2:
            return None
        left, left_meta = self._pending["left"]
        right, right_meta = self._pending["right"]
        self._pending = {}
        for key in ("dataflow_id", "episode_id", "tick"):
            left_value, right_value = left_meta.get(key), right_meta.get(key)
            if (
                left_value is not None
                and right_value is not None
                and left_value != right_value
            ):
                raise StereoPairError(
                    f"left and right eye {key} values differ within one capture"
                )
        if left.shape != right.shape:
            raise StereoPairError(
                f"left {left.shape} and right {right.shape} eye images differ in size"
            )
        self._completed = {capture}
        return StereoFrame(capture, left, right, left_meta, right_meta)


def side_by_side(pair: StereoFrame) -> np.ndarray:
    """Compose a left|right image for a desktop stereo preview."""
    return np.ascontiguousarray(np.hstack((pair.left, pair.right)))
