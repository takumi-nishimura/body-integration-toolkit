"""Participant screen feedback: a GLFW surface and a dora-independent runtime.

``ScreenFeedback`` imports GLFW and MuJoCo only when a window is opened, so the
module stays importable on headless CI. ``ScreenFeedbackRuntime`` holds all
message handling and is tested with ``NullFeedback`` or a recording fake.
"""

from __future__ import annotations

import sys
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from threading import current_thread, main_thread
from time import monotonic_ns
from typing import Any, cast

import numpy as np

from ..transport import decode_png
from .base import (
    STATUS_TEXT_KEY,
    Feedback,
    FeedbackConfig,
    FeedbackError,
    NullFeedback,
    PresentationReceipt,
    frame_digest,
    frame_evidence_error,
    require_rgb,
)
from .layout import (
    QUAD_CAMERAS,
    body_status_lines,
    compose_quad,
    fit_image,
    nearest_resize,
    wrap_status_lines,
)
from .stereo import StereoFramePairer, side_by_side, stereo_pair_metadata

_BACKGROUND = (0.045, 0.055, 0.065)
_HEADER = (0.11, 0.16, 0.19)
_BINARY_KEYS = ("png", "rgb")
SCREEN_METHOD = "glfw_framebuffer_rgb_readback_before_swap"


class FeedbackMessageError(ValueError):
    """A camera frame for feedback is malformed or inconsistent with its digest."""


def frame_rgb(frame: dict[str, Any]) -> np.ndarray:
    """Return the RGB pixels of one decoded camera_frame message."""
    if isinstance(frame.get("rgb"), np.ndarray):
        return require_rgb(frame["rgb"])
    data = frame.get("png")
    if not isinstance(data, bytes | bytearray) or not data:
        raise FeedbackMessageError("camera_frame needs PNG bytes or an RGB array")
    return decode_png(bytes(data))


def frame_metadata(frame: dict[str, Any]) -> dict[str, Any]:
    """Copy every non-pixel field, including stimulus metadata such as delays."""
    return {key: value for key, value in frame.items() if key not in _BINARY_KEYS}


class ScreenFeedback:
    """Own one participant-facing desktop window and its presentation proof.

    The window takes no keyboard input; it opens without focus by default so it
    never steals keys from a teleoperation window. Create, present and close it on
    the Python main thread.
    """

    def __init__(
        self,
        config: FeedbackConfig,
        *,
        focus_on_open: bool = False,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        if current_thread() is not main_thread():
            raise RuntimeError("Create screen feedback on the Python main thread")
        import glfw
        import mujoco

        self.config = config
        self._glfw = glfw
        self._mj = cast(Any, mujoco)
        self._clock = clock
        self._status = ""
        self._model = self._mj.MjModel.from_xml_string("<mujoco/>")
        with ExitStack() as setup:
            if not glfw.init():
                raise FeedbackError("GLFW could not initialize a desktop display")
            setup.callback(glfw.terminate)
            glfw.default_window_hints()
            if not focus_on_open:
                glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
                glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.FALSE)
            if sys.platform == "darwin":
                glfw.window_hint(glfw.SCALE_FRAMEBUFFER, glfw.FALSE)
            image_w, image_h = config.image_size
            cameras = "+".join(config.camera_ids)
            window = glfw.create_window(
                max(image_w * len(config.camera_ids), 720),
                image_h + 72,
                f"Participant {config.participant_id} - {cameras} - "
                f"{config.destination}",
                None,
                None,
            )
            if not window:
                raise FeedbackError("GLFW could not create the feedback window")
            setup.callback(glfw.destroy_window, window)
            self._window = window
            glfw.make_context_current(window)
            glfw.swap_interval(0)
            pixel_width, _ = glfw.get_framebuffer_size(window)
            self._context = self._mj.MjrContext(
                self._model, self._font_scale(pixel_width)
            )
            setup.callback(self._context.free)
            setup.callback(glfw.make_context_current, window)
            self._cleanup = setup.pop_all()

    def _font_scale(self, pixel_width: int) -> int:
        if self._window is None:
            raise FeedbackError("The feedback window is closed")
        screen_width, _ = self._glfw.get_window_size(self._window)
        # MuJoCo fonts are sized in framebuffer pixels, GLFW windows in screen units.
        return min(300, max(100, 50 * round(2 * pixel_width / max(1, screen_width))))

    @property
    def closed(self) -> bool:
        return self._window is None

    def poll(self) -> bool:
        """Process window events and report whether the participant closed it."""
        if self._window is None:
            return True
        self._glfw.poll_events()
        return bool(self._glfw.window_should_close(self._window))

    def present_state(self, body_state: dict[str, Any]) -> None:
        self._status = "\n".join(body_status_lines(body_state))

    def present_camera(
        self,
        camera_id: str,
        rgb: np.ndarray,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> PresentationReceipt:
        """Draw one RGB frame, read back its viewport, then swap buffers.

        ``matches_payload`` compares the read-back pixels with the exact image that
        was drawn before the swap. It does not prove that a participant saw it.
        """
        if self._window is None:
            raise FeedbackError("The feedback window is closed")
        glfw, mj = self._glfw, self._mj
        meta = dict(metadata or {})
        source = require_rgb(rgb)
        source_h, source_w = source.shape[:2]
        width, height = glfw.get_framebuffer_size(self._window)
        if not width or not height:
            raise FeedbackError("The feedback window has no drawable framebuffer")
        glfw.make_context_current(self._window)
        ctx = self._context
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, ctx)
        font_scale = self._font_scale(width)
        if font_scale != ctx.fontScale:
            mj.mjr_changeFont(font_scale, ctx)
        line = ctx.charHeight + max(4, ctx.charHeight // 4)
        status = wrap_status_lines(
            str(meta.get(STATUS_TEXT_KEY, self._status)),
            width,
            lambda c: int(ctx.charWidth[ord(c)]),
        )
        footer = line * len(status)
        x, bottom, view_w, view_h = fit_image(
            (width, height), (source_w, source_h), footer
        )
        image = nearest_resize(source, view_w, view_h)
        mj.mjr_rectangle(mj.MjrRect(0, 0, width, height), *_BACKGROUND, 1)
        viewport = mj.MjrRect(x, bottom, view_w, view_h)
        mj.mjr_drawPixels(np.flipud(image).copy().ravel(), None, viewport, ctx)
        for row, text in enumerate(reversed(status)):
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
        expected_digest = frame_digest(image)
        observed_digest = frame_digest(observed)
        glfw.swap_buffers(self._window)
        presented_time = self._clock()
        meta.update(
            {
                "readback_sha256": observed_digest,
                "expected_sha256": expected_digest,
                "payload_width": source_w,
                "payload_height": source_h,
                "width": view_w,
                "height": view_h,
                "scaling": "none" if image is source else "nearest",
            }
        )
        return PresentationReceipt(
            participant_id=self.config.participant_id,
            modality="screen",
            destination=self.config.destination,
            camera_id=camera_id,
            presented=True,
            method=SCREEN_METHOD,
            presented_time_ns=presented_time,
            swap_completed=True,
            frame_digest=frame_digest(source),
            frame_id=meta.get("frame_id"),
            matches_payload=observed_digest == expected_digest,
            clock_id=self.config.clock_id,
            metadata=meta,
        )

    def close(self) -> None:
        if self._window is not None:
            self._window = None
            self._cleanup.close()


class OverviewScreenFeedback:
    """Tile the overview, center, left and right views into one presentation.

    This is the camera-frame counterpart of the keyboard display's four views. It
    keeps the latest image per camera and forwards the mosaic to ``inner``.
    """

    def __init__(
        self,
        inner: Feedback,
        *,
        cell_size: tuple[int, int],
        camera_ids: Sequence[str] = QUAD_CAMERAS,
    ) -> None:
        if len(camera_ids) != 4 or len(set(camera_ids)) != 4:
            raise ValueError("The four-view display needs four distinct camera IDs")
        self.inner = inner
        self.cell_size = cell_size
        self.camera_ids = tuple(camera_ids)
        self.latest: dict[str, np.ndarray | None] = dict.fromkeys(self.camera_ids)
        self.latest_metadata: dict[str, dict[str, Any]] = {}

    def present_camera(
        self,
        camera_id: str,
        rgb: np.ndarray,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> PresentationReceipt:
        if camera_id not in self.latest:
            raise ValueError(f"{camera_id!r} is not one of {self.camera_ids}")
        self.latest[camera_id] = require_rgb(rgb)
        self.latest_metadata[camera_id] = dict(metadata or {})
        mosaic = compose_quad(
            self.latest, cell_size=self.cell_size, order=self.camera_ids
        )
        meta = {
            **(metadata or {}),
            "updated_camera_id": camera_id,
            "panels": {
                camera: self.latest_metadata.get(camera, {}).get("frame_id")
                for camera in self.camera_ids
            },
        }
        return self.inner.present_camera("quad", mosaic, metadata=meta)

    def present_state(self, body_state: dict[str, Any]) -> None:
        self.inner.present_state(body_state)

    def close(self) -> None:
        self.inner.close()


def open_screen_feedback(config: FeedbackConfig) -> Feedback:
    """Open a desktop screen, or a NullFeedback that records the absent display."""
    return NullFeedback(config) if config.headless else ScreenFeedback(config)


class ScreenFeedbackRuntime:
    """Message handling for one participant screen, independent of dora.

    The runtime filters ``camera_frame`` messages by camera ID, verifies the
    announced pixel digest, pairs stereo eyes, builds a status line from the
    latest ``body_state`` and keeps the receipts. Every non-pixel field of a frame
    is passed through to the receipt unchanged, so a delay or other stimulus node
    inserted upstream stays visible in the evidence. Nothing here waits for, or
    feeds back into, the control loop.
    """

    def __init__(
        self,
        config: FeedbackConfig,
        feedback: Feedback,
        *,
        max_receipts: int = 256,
    ) -> None:
        if max_receipts < 1:
            raise ValueError("max_receipts must be positive")
        self.config = config
        self.feedback = feedback
        self.pairer = (
            StereoFramePairer(*config.stereo_camera_ids, validate_evidence=False)
            if config.stereo_camera_ids
            else None
        )
        self.receipts: deque[PresentationReceipt] = deque(maxlen=max_receipts)
        self.latest_state: dict[str, Any] | None = None
        self.latest_frame: dict[str, Any] | None = None
        self._latest: tuple[str, np.ndarray, dict[str, Any]] | None = None
        self.frames_presented = 0
        self.frames_ignored = 0

    def accepts(self, camera_id: object) -> bool:
        return isinstance(camera_id, str) and camera_id in self.config.camera_ids

    def status_text(self) -> str:
        frame = self.latest_frame
        if frame is None:
            cameras = "+".join(self.config.camera_ids)
            head = f"Participant {self.config.participant_id}  waiting for {cameras}"
        else:
            episode, tick = frame.get("episode_id") or "", frame.get("tick")
            where = f"{episode} tick {tick}" if tick is not None else episode
            head = (
                f"Participant {self.config.participant_id}  "
                f"{frame['camera_id']}  {where}".rstrip()
            )
        return "\n".join([head, *body_status_lines(self.latest_state)])

    def on_body_state(self, body_state: dict[str, Any]) -> None:
        self.latest_state = dict(body_state)
        self.feedback.present_state(self.latest_state)

    def on_camera_frame(self, frame: dict[str, Any]) -> PresentationReceipt | None:
        """Present one accepted frame and return its receipt, else ``None``."""
        camera_id = frame.get("camera_id")
        if not self.accepts(camera_id):
            self.frames_ignored += 1
            return None
        camera_id = cast(str, camera_id)
        rgb = frame_rgb(frame)
        metadata = frame_metadata(frame)
        evidence_error = frame_evidence_error(rgb, metadata)
        if evidence_error is not None:
            raise FeedbackMessageError(
                f"camera_frame {metadata.get('frame_id')!r} {evidence_error}"
            )
        if self.pairer is not None:
            pair = self.pairer.add(camera_id, rgb, metadata)
            if pair is None:
                return None
            camera_id = "+".join(self.pairer.camera_ids)
            rgb = side_by_side(pair)
            metadata = stereo_pair_metadata(pair, camera_id=camera_id)
        self.latest_frame = metadata
        self._latest = camera_id, rgb, metadata
        self.frames_presented += 1
        return self._present(camera_id, rgb, metadata)

    def refresh(self) -> PresentationReceipt | None:
        """Redraw the latest frame with the current status; not a new delivery."""
        if self._latest is None:
            return None
        camera_id, rgb, metadata = self._latest
        return self._present(camera_id, rgb, {**metadata, "refresh": True})

    def _present(
        self, camera_id: str, rgb: np.ndarray, metadata: dict[str, Any]
    ) -> PresentationReceipt:
        receipt = self.feedback.present_camera(
            camera_id, rgb, metadata={**metadata, STATUS_TEXT_KEY: self.status_text()}
        )
        self.receipts.append(receipt)
        return receipt

    def close(self) -> None:
        self.feedback.close()
