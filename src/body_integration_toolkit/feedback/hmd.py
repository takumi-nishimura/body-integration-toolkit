"""Head-mounted display feedback contract and adapter skeleton.

The transport to Unity or an OpenXR runtime is undecided (DESIGN 8.3). This
module therefore fixes only the logical boundary: which participant sees which
left/right camera pair, how eye frames are paired, and what evidence an XR
adapter must return. Without a connected runtime it fails explicitly instead of
silently presenting nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic_ns
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .base import (
    HOST_MONOTONIC_CLOCK,
    NOT_PRESENTED,
    FeedbackConfig,
    FeedbackError,
    PresentationReceipt,
    frame_digest,
)
from .stereo import StereoFrame, StereoFramePairer, side_by_side, stereo_pair_metadata


class XrRuntimeUnavailableError(FeedbackError):
    """No XR runtime is connected for HMD presentation."""


@dataclass(frozen=True)
class HmdFeedbackConfig:
    """Bind one participant to the left/right cameras shown in their HMD."""

    participant_id: str
    left_camera_id: str = "head_left"
    right_camera_id: str = "head_right"
    destination: str = ""
    runtime: str = "unconnected"
    headless: bool = False
    emit_ack: bool = False
    clock_id: str = HOST_MONOTONIC_CLOCK

    def __post_init__(self) -> None:
        for name in (
            "participant_id",
            "left_camera_id",
            "right_camera_id",
            "runtime",
            "clock_id",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty string")
        if self.left_camera_id == self.right_camera_id:
            raise ValueError("An HMD needs distinct left and right cameras")
        if not self.destination:
            object.__setattr__(
                self, "destination", f"participant-{self.participant_id.lower()}-hmd"
            )

    @classmethod
    def from_feedback_config(cls, config: FeedbackConfig) -> HmdFeedbackConfig:
        left, right = config.stereo_camera_ids or ("head_left", "head_right")
        return cls(
            participant_id=config.participant_id,
            left_camera_id=left,
            right_camera_id=right,
            destination=config.destination,
            headless=config.headless,
            emit_ack=config.emit_ack,
            clock_id=config.clock_id,
        )

    @property
    def camera_ids(self) -> tuple[str, str]:
        return self.left_camera_id, self.right_camera_id


@dataclass(frozen=True)
class XrSubmission:
    """What an XR adapter reports after submitting one stereo layer."""

    presented: bool
    method: str
    presented_time_ns: int
    swap_completed: bool
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class XrAdapter(Protocol):
    """Translate logical stereo frames into one runtime's presentation calls."""

    def submit_stereo(self, frame: StereoFrame) -> XrSubmission: ...

    def present_state(self, body_state: dict[str, Any]) -> None: ...

    def close(self) -> None: ...


class NullXrAdapter:
    """Pair and validate eye frames for headless runs without presenting them."""

    def __init__(self, reason: str = "headless", clock=monotonic_ns) -> None:
        self.reason = reason
        self._clock = clock

    def submit_stereo(self, frame: StereoFrame) -> XrSubmission:
        return XrSubmission(False, NOT_PRESENTED, self._clock(), False, self.reason)

    def present_state(self, body_state: dict[str, Any]) -> None:
        return None

    def close(self) -> None:
        return None


def open_xr_adapter(config: HmdFeedbackConfig) -> XrAdapter:
    """Resolve the adapter for this HMD or raise if no runtime can be reached."""
    if config.headless:
        return NullXrAdapter()
    raise XrRuntimeUnavailableError(
        f"No XR runtime adapter is connected for {config.runtime!r}; the Unity/OpenXR "
        "transport is undecided (DESIGN 8.3). Pass an XrAdapter or use --headless."
    )


class HmdFeedback:
    """Present synchronized left/right camera images on one participant's HMD."""

    def __init__(self, config: HmdFeedbackConfig, adapter: XrAdapter | None) -> None:
        if adapter is None:
            raise XrRuntimeUnavailableError(
                f"HMD feedback for participant {config.participant_id} has no XR adapter"
            )
        self.config = config
        self.adapter = adapter
        self.pairer = StereoFramePairer(config.left_camera_id, config.right_camera_id)
        self.closed = False

    def accepts(self, camera_id: str) -> bool:
        return camera_id in self.config.camera_ids

    def present_camera(
        self,
        camera_id: str,
        rgb: np.ndarray,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> PresentationReceipt | None:
        """Buffer one eye image; submit and return a receipt once the pair is whole."""
        if self.closed:
            raise FeedbackError("HMD feedback is closed")
        pair = self.pairer.add(camera_id, rgb, metadata)
        if pair is None:
            return None
        submission = self.adapter.submit_stereo(pair)
        composed = side_by_side(pair)
        pair_camera_id = f"{self.config.left_camera_id}+{self.config.right_camera_id}"
        metadata = {
            **submission.details,
            **stereo_pair_metadata(pair, camera_id=pair_camera_id),
            "left_digest": frame_digest(pair.left),
            "right_digest": frame_digest(pair.right),
        }
        return PresentationReceipt(
            participant_id=self.config.participant_id,
            modality="hmd",
            destination=self.config.destination,
            camera_id=pair_camera_id,
            presented=submission.presented,
            method=submission.method,
            presented_time_ns=submission.presented_time_ns,
            swap_completed=submission.swap_completed,
            frame_digest=frame_digest(composed),
            frame_id=pair.capture_id,
            reason=submission.reason,
            clock_id=self.config.clock_id,
            metadata=metadata,
        )

    def present_state(self, body_state: dict[str, Any]) -> None:
        self.adapter.present_state(body_state)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.adapter.close()
