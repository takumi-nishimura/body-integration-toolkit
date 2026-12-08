"""Modality-neutral contracts for participant-facing sensory feedback.

Feedback consumers sit downstream of the backend. They observe ``body_state`` and
``camera_frame`` and never return anything that the control loop waits for, so a
presentation condition can be added, removed or delayed in the dataflow alone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
from time import monotonic_ns
from typing import Any, Protocol, runtime_checkable

import numpy as np

FEEDBACK_SCHEMA_VERSION = 1
CAMERA_FRAME_MESSAGE = "camera_frame"
BODY_STATE_MESSAGE = "body_state"
FEEDBACK_ACK_MESSAGE = "feedback_ack"
MODALITIES = ("screen", "hmd", "haptic")
NOT_PRESENTED = "not_presented"
HOST_MONOTONIC_CLOCK = "host_monotonic"
STATUS_TEXT_KEY = "status_text"


class FeedbackError(RuntimeError):
    """A feedback device or presentation surface cannot fulfil its contract."""


def require_rgb(rgb: np.ndarray) -> np.ndarray:
    """Return one contiguous nonempty H x W x 3 uint8 image or reject the input."""
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape) < 1:
        raise ValueError("Expected a nonempty H x W x 3 RGB image")
    if array.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB pixels")
    return np.ascontiguousarray(array)


def frame_digest(rgb: np.ndarray) -> str:
    """Hash the exact C-ordered bytes of one RGB image."""
    return sha256(require_rgb(rgb).tobytes()).hexdigest()


def frame_evidence_error(rgb: np.ndarray, metadata: dict[str, Any]) -> str | None:
    """Return why decoded pixels contradict their transport metadata, if they do."""
    image = require_rgb(rgb)
    digest = metadata.get("rgb_sha256")
    if digest is not None and digest != frame_digest(image):
        return "pixels do not match rgb_sha256"
    width = metadata.get("width")
    if width is not None and width != image.shape[1]:
        return f"width metadata {width!r} does not match {image.shape[1]}"
    height = metadata.get("height")
    if height is not None and height != image.shape[0]:
        return f"height metadata {height!r} does not match {image.shape[0]}"
    return None


def _nonempty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


@dataclass(frozen=True)
class FeedbackConfig:
    """Who receives which modality, from which camera, and on which surface.

    ``stereo_camera_ids`` selects a left/right pair instead of the single
    ``camera_id``. ``destination`` names the presentation surface; it defaults to
    ``participant-<id>`` so evidence from two participants never collides.
    ``clock_id`` names the clock of presentation and expiry times in receipts.
    """

    participant_id: str
    modality: str = "screen"
    camera_id: str = "head_center"
    destination: str = ""
    headless: bool = False
    stereo_camera_ids: tuple[str, str] | None = None
    image_size: tuple[int, int] = (672, 376)
    emit_ack: bool = False
    clock_id: str = HOST_MONOTONIC_CLOCK

    def __post_init__(self) -> None:
        _nonempty(self.participant_id, "participant_id")
        _nonempty(self.camera_id, "camera_id")
        _nonempty(self.clock_id, "clock_id")
        if self.modality not in MODALITIES:
            raise ValueError(f"modality must be one of {MODALITIES}")
        if not self.destination:
            object.__setattr__(
                self, "destination", f"participant-{self.participant_id.lower()}"
            )
        if self.stereo_camera_ids is not None:
            pair = tuple(self.stereo_camera_ids)
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError("stereo_camera_ids needs two distinct camera IDs")
            for camera in pair:
                _nonempty(camera, "stereo camera ID")
            object.__setattr__(self, "stereo_camera_ids", pair)
        width, height = self.image_size
        if type(width) is not int or type(height) is not int or width < 1 or height < 1:
            raise ValueError("image_size must be two positive integers")

    @property
    def camera_ids(self) -> tuple[str, ...]:
        """Return every camera whose frames this feedback consumes."""
        return self.stereo_camera_ids or (self.camera_id,)


@dataclass(frozen=True)
class PresentationReceipt:
    """Evidence of what one feedback surface did with one camera payload.

    ``presented`` with ``swap_completed`` means that the client composed the
    payload and finished its buffer swap. It never means that the participant saw
    or understood the image. A surface that deliberately shows nothing (headless,
    visual occlusion) returns ``presented=False`` with method ``not_presented``.
    """

    participant_id: str
    modality: str
    destination: str
    camera_id: str
    presented: bool
    method: str
    presented_time_ns: int
    swap_completed: bool
    frame_digest: str
    frame_id: str | None = None
    matches_payload: bool | None = None
    reason: str = ""
    clock_id: str = HOST_MONOTONIC_CLOCK
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.presented and not self.swap_completed:
            raise ValueError("A presented receipt needs a completed swap")
        if type(self.presented_time_ns) is not int or self.presented_time_ns < 0:
            raise ValueError("presented_time_ns must be a nonnegative integer")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class Feedback(Protocol):
    """Present body state and camera images to one participant."""

    def present_camera(
        self,
        camera_id: str,
        rgb: np.ndarray,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> PresentationReceipt: ...

    def present_state(self, body_state: dict[str, Any]) -> None: ...

    def close(self) -> None: ...


class NullFeedback:
    """Accept frames but present nothing, and say so in every receipt.

    Use it for headless CI and for experimental conditions without visual
    feedback, where removing the node is not desired because the evidence of the
    absent presentation should still be recorded.
    """

    def __init__(
        self, config: FeedbackConfig, *, reason: str = "headless", clock=monotonic_ns
    ) -> None:
        self.config = config
        self.reason = reason
        self._clock = clock
        self.latest_state: dict[str, Any] | None = None
        self.closed = False

    def present_camera(
        self,
        camera_id: str,
        rgb: np.ndarray,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> PresentationReceipt:
        if self.closed:
            raise FeedbackError("NullFeedback is closed")
        meta = dict(metadata or {})
        return PresentationReceipt(
            participant_id=self.config.participant_id,
            modality=self.config.modality,
            destination=self.config.destination,
            camera_id=camera_id,
            presented=False,
            method=NOT_PRESENTED,
            presented_time_ns=self._clock(),
            swap_completed=False,
            frame_digest=frame_digest(rgb),
            frame_id=meta.get("frame_id"),
            reason=self.reason,
            clock_id=self.config.clock_id,
            metadata=meta,
        )

    def present_state(self, body_state: dict[str, Any]) -> None:
        self.latest_state = dict(body_state)

    def close(self) -> None:
        self.closed = True


def feedback_ack_payload(
    receipt: PresentationReceipt, *, dataflow_id: str
) -> dict[str, Any]:
    """Build the optional ``feedback_ack`` message for one presentation.

    Pass-through frame metadata, such as fields stamped by an upstream delay
    node, is kept so the acknowledgement documents the stimulus that was shown.
    """
    metadata = {k: v for k, v in receipt.metadata.items() if k != STATUS_TEXT_KEY}
    return {
        "message_type": FEEDBACK_ACK_MESSAGE,
        "schema_version": FEEDBACK_SCHEMA_VERSION,
        "dataflow_id": dataflow_id,
        "producer": f"feedback/{receipt.modality}/{receipt.participant_id}",
        "participant_id": receipt.participant_id,
        "destination": receipt.destination,
        "frame_id": receipt.frame_id,
        "episode_id": metadata.get("episode_id"),
        "tick": metadata.get("tick"),
        "receipt": {**receipt.to_dict(), "metadata": metadata},
    }
