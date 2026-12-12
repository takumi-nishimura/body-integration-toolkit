"""External session recorder boundary for the standard dora workflow."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..transport import rgb_sha256
from ..recording import SessionError, SessionWriter
from .control import (
    CONTROL_MANIFEST_MESSAGE,
    SESSION_RECORD_MESSAGE,
    WORKFLOW_SHUTDOWN_RECORD,
)
from .messages import WorkflowMessageError, require_envelope
from .replay import CanonicalReplayEvidenceTracker

RECORD_RECEIPT_MESSAGE = "record_receipt"


class _RecordRejected(SessionError):
    """The recorder explicitly refused a submitted record."""


RecordRejected = _RecordRejected


def _valid_digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _valid_path(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and not value.startswith("/")
        and ".." not in value.split("/")
    )


def body_shutdown_complete(evidence: dict[str, Any]) -> bool:
    """Return whether lifecycle evidence proves one successful stop and disconnect."""
    if not isinstance(evidence, dict):
        return False
    if evidence.get("final_lifecycle_state") != "DISCONNECTED":
        return False
    operations = evidence.get("operations")
    if not isinstance(operations, list):
        return False
    for name, final_state in (("stop", "STOPPED"), ("disconnect", "DISCONNECTED")):
        matching = [entry for entry in operations if entry.get("operation") == name]
        if len(matching) != 1:
            return False
        entry = matching[0]
        if (
            type(entry.get("request_id")) is not int
            or entry.get("acknowledged") is not True
            or entry.get("ok") is not True
            or entry.get("error") is not None
            or entry.get("lifecycle_state") != final_state
        ):
            return False
    return True


def validate_shutdown_record(record: dict[str, Any]) -> None:
    """Validate the terminal lifecycle record before it can order sealing."""
    if record.get("type") != WORKFLOW_SHUTDOWN_RECORD:
        raise WorkflowMessageError("expected a workflow_shutdown record")
    status = record.get("session_status")
    if status not in {"complete", "invalid", "interrupted"}:
        raise WorkflowMessageError("workflow_shutdown needs a valid session_status")
    if type(record.get("control_complete")) is not bool:
        raise WorkflowMessageError("workflow_shutdown needs boolean control_complete")
    if not isinstance(record.get("end_reason"), str) or not record["end_reason"]:
        raise WorkflowMessageError("workflow_shutdown needs a nonempty end_reason")
    primary = record.get("primary_error")
    if primary is not None:
        if not isinstance(primary, dict) or not isinstance(primary.get("type"), str):
            raise WorkflowMessageError("workflow_shutdown primary_error is malformed")
        if not isinstance(primary.get("message"), str):
            raise WorkflowMessageError("workflow_shutdown primary_error is malformed")
    evidence = record.get("body_shutdown")
    if not isinstance(evidence, dict) or not isinstance(
        evidence.get("operations"), list
    ):
        raise WorkflowMessageError("shutdown evidence needs an operation list")
    for entry in evidence["operations"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("operation"), str):
            raise WorkflowMessageError(
                "shutdown evidence contains an invalid operation"
            )
        if (
            type(entry.get("acknowledged")) is not bool
            or type(entry.get("ok")) is not bool
        ):
            raise WorkflowMessageError(
                "shutdown evidence acknowledgement flags are invalid"
            )
    if status == "complete" and (
        record["control_complete"] is not True or not body_shutdown_complete(evidence)
    ):
        raise WorkflowMessageError(
            "shutdown evidence does not prove one successful stop and disconnect"
        )


def validate_record_receipt(
    message: dict[str, Any],
    record: dict[str, Any] | None,
    receipt: dict[str, Any],
    dataflow_id: str,
) -> dict[str, Any]:
    """Validate one recorder acknowledgement against the exact submitted record."""
    sequence = message["record_sequence"]
    require_envelope(receipt, RECORD_RECEIPT_MESSAGE, dataflow_id)
    expected_type = CONTROL_MANIFEST_MESSAGE if record is None else record.get("type")
    checks = {
        "producer": "recorder",
        "record_sequence": sequence,
        "record_type": expected_type,
        "control_sequence": message.get("control_sequence"),
        "episode_id": message.get("episode_id", ""),
        "tick": message.get("tick"),
    }
    for key, expected in checks.items():
        if receipt.get(key) != expected:
            raise SessionError(
                f"record receipt {key} mismatch for {sequence}: "
                f"expected {expected!r}, received {receipt.get(key)!r}"
            )
    if receipt.get("accepted") is not True:
        error = receipt.get("error")
        if (
            isinstance(error, dict)
            and isinstance(error.get("type"), str)
            and isinstance(error.get("message"), str)
        ):
            detail = f"{error['type']}: {error['message']}"
        else:
            detail = repr(error)
        raise _RecordRejected(
            f"recorder rejected {expected_type} record {sequence}: {detail}"
        )
    terminal = record is not None and record.get("type") == WORKFLOW_SHUTDOWN_RECORD
    if receipt.get("sealed") is not terminal:
        raise SessionError(
            f"record receipt sealing mismatch for {sequence}: "
            f"sealed={receipt.get('sealed')!r}"
        )
    if (
        record is not None
        and terminal
        and receipt.get("session_status") != record.get("session_status")
    ):
        raise SessionError(
            f"record receipt session status mismatch for {sequence}: "
            f"expected {record.get('session_status')!r}, "
            f"received {receipt.get('session_status')!r}"
        )
    return receipt


def _exception_payload(exc: BaseException | None) -> dict[str, Any] | None:
    if exc is None:
        return None
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "notes": [str(note) for note in getattr(exc, "__notes__", [])],
    }


@dataclass(frozen=True)
class WorkflowShutdownAssessment:
    """Terminal session decision independent of dora event handling."""

    record: dict[str, Any]
    error: BaseException | None


def assess_workflow_shutdown(
    control_complete: bool,
    primary_error: BaseException | None,
    evidence: dict[str, Any],
) -> WorkflowShutdownAssessment:
    """Combine control completion, the primary failure and lifecycle evidence."""
    shutdown_error = primary_error
    if shutdown_error is None and not body_shutdown_complete(evidence):
        shutdown_error = SessionError(
            "backend stop/disconnect acknowledgements did not prove a complete shutdown"
        )
    interrupted = isinstance(shutdown_error, (KeyboardInterrupt, SystemExit))
    complete = (
        control_complete and shutdown_error is None and body_shutdown_complete(evidence)
    )
    end_reason = "input_end"
    if not complete:
        if shutdown_error is not None:
            end_reason = f"{type(shutdown_error).__name__}: {shutdown_error}"
        elif not control_complete:
            end_reason = "control stream ended before completion"
        else:
            end_reason = "backend shutdown evidence incomplete"
    record = {
        "type": WORKFLOW_SHUTDOWN_RECORD,
        "control_complete": control_complete,
        "session_status": "complete"
        if complete
        else "interrupted"
        if interrupted
        else "invalid",
        "end_reason": end_reason,
        "primary_error": _exception_payload(shutdown_error),
        "body_shutdown": evidence,
    }
    return WorkflowShutdownAssessment(record, shutdown_error)


class WorkflowRecorderSession:
    """Own the SessionWriter lifecycle in the recorder process.

    The writer opens only after the fusion boundary supplies dynamic backend and
    controller evidence. Records are appended by this process, never by the fusion
    or body producer. A session_end record is only control input completion: the
    writer is sealed here solely after the terminal workflow_shutdown record whose
    lifecycle evidence has been validated.
    """

    def __init__(
        self,
        output: Path,
        base_manifest: dict[str, Any],
        *,
        sealed_files: dict[str, bytes] | None = None,
    ) -> None:
        self.output = Path(output)
        self.base_manifest = copy.deepcopy(base_manifest)
        self.sealed_files = sealed_files
        self.writer: SessionWriter | None = None
        self.sealed = False
        self.records = 0
        replay_declaration = self.base_manifest.get("replay_provenance")
        source = (
            replay_declaration.get("source_session")
            if isinstance(replay_declaration, dict)
            else None
        )
        source_session_id = (
            source.get("session_id") if isinstance(source, dict) else None
        )
        self._replay_tracker = (
            CanonicalReplayEvidenceTracker(declared_source_session_id=source_session_id)
            if replay_declaration is not None
            else None
        )

    def open(self, control_manifest: dict[str, Any]) -> None:
        if self.writer is not None:
            raise ValueError("duplicate control manifest")
        if self.output.exists():
            raise FileExistsError(f"Choose a new session directory: {self.output}")
        manifest = copy.deepcopy(self.base_manifest)
        for key in (
            "backend_capabilities",
            "initial_state",
            "initial_hands",
            "camera_calibration",
            "lifecycle_contract",
            "fusion_controller",
            "control",
            "camera_capture",
            "trial_boundary",
        ):
            if key in control_manifest:
                manifest[key] = control_manifest[key]
        writer = SessionWriter(self.output, manifest, sealed_files=self.sealed_files)
        writer.__enter__()
        self.writer = writer

    def append(
        self, record: dict[str, Any], *, rgb_images: dict[str, np.ndarray] | None = None
    ) -> None:
        if self.writer is None:
            raise ValueError("session record arrived before the control manifest")
        if self._replay_tracker is not None:
            self._replay_tracker.accept(record)
        stored = record
        if (
            self._replay_tracker is not None
            and record.get("type") == WORKFLOW_SHUTDOWN_RECORD
        ):
            stored = copy.deepcopy(record)
            stored["replay_evidence"] = self._replay_tracker.finish()
        self.writer.append(stored, rgb_images=rgb_images)
        self.records += 1

    def finish(self) -> None:
        if self.writer is None:
            raise ValueError("session ended before the control manifest")
        if not self.sealed:
            try:
                self.writer.__exit__(None, None, None)
            finally:
                # SessionWriter publishes a receipt even when draining raises.
                self.sealed = True

    def abort(self, exc: BaseException) -> None:
        if self.writer is not None and not self.sealed:
            try:
                self.writer.__exit__(type(exc), exc, exc.__traceback__)
            finally:
                self.sealed = True

    @staticmethod
    def _shutdown_reason(record: dict[str, Any]) -> str:
        primary = record.get("primary_error")
        if isinstance(primary, dict):
            reason = f"{primary.get('type', 'error')}: {primary.get('message', '')}"
            notes = primary.get("notes")
            if isinstance(notes, list) and notes:
                reason += "; " + "; ".join(str(note) for note in notes)
            return reason
        return str(record.get("end_reason", "workflow shutdown failed"))

    def finalize_shutdown(self, record: dict[str, Any]) -> str:
        """Seal according to one already appended and validated shutdown record."""
        validate_shutdown_record(record)
        status = record["session_status"]
        if status == "complete":
            self.finish()
            return status
        reason = self._shutdown_reason(record)
        if status == "interrupted":
            self.abort(KeyboardInterrupt(reason))
        else:
            self.abort(SessionError(reason))
        return status

    def accept(self, message: dict[str, Any]) -> bool:
        """Accept a record-port message; return True for workflow_shutdown."""
        kind = message.get("message_type")
        if kind == CONTROL_MANIFEST_MESSAGE:
            self.open(message)
            return False
        if kind != SESSION_RECORD_MESSAGE:
            raise ValueError(f"unsupported recorder message {kind!r}")
        record = message.get("record")
        if not isinstance(record, dict):
            raise TypeError("session_record needs a record object")
        self.append(record)
        if record.get("type") == WORKFLOW_SHUTDOWN_RECORD:
            self.finalize_shutdown(record)
            return True
        return False


class WorkflowRecordStream:
    """Validate record/camera ordering before acknowledgement by the recorder.

    Fusion normally has one record in flight because it waits for each receipt.
    Therefore at most one camera-bearing record may be pending here. Camera payload
    identity, tick correlation and pixel digest must match the referenced record
    before that record is appended and acknowledged.
    """

    def __init__(
        self, session: WorkflowRecorderSession, *, max_pending_records: int = 1
    ) -> None:
        if max_pending_records < 1:
            raise ValueError("At least one pending record slot is required")
        self.session = session
        self.max_pending_records = max_pending_records
        self._expected_record_sequence = 0
        self._expected_camera_sequence = 0
        self._manifest_open = False
        self._pending: deque[dict[str, Any]] = deque()
        self._images: dict[str, tuple[dict[str, Any], np.ndarray]] = {}
        self._consumed_frames: set[str] = set()
        self._session_end_seen = False
        self._terminal_seen = False

    @property
    def pending_records(self) -> int:
        return len(self._pending)

    def _accept_record_sequence(self, message: dict[str, Any]) -> int:
        value = message.get("record_sequence")
        if type(value) is not int or value < 0:
            raise WorkflowMessageError("record_sequence must be a nonnegative integer")
        expected = self._expected_record_sequence
        if value < expected:
            raise WorkflowMessageError(
                f"duplicate record sequence {value}; expected {expected}"
            )
        if value > expected:
            raise WorkflowMessageError(
                f"record gap: expected sequence {expected}, received {value}"
            )
        self._expected_record_sequence += 1
        return value

    def accept_manifest(self, message: dict[str, Any]) -> None:
        if message.get("message_type") != CONTROL_MANIFEST_MESSAGE:
            raise WorkflowMessageError("expected a control manifest")
        if self._manifest_open or self.session.writer is not None:
            raise WorkflowMessageError("duplicate control manifest")
        if message.get("record_sequence") != 0:
            raise WorkflowMessageError("control manifest must use record_sequence 0")
        self._accept_record_sequence(message)
        self.session.open(message)
        self._manifest_open = True

    @staticmethod
    def _validate_record_envelope(message: dict[str, Any]) -> dict[str, Any]:
        if message.get("message_type") != SESSION_RECORD_MESSAGE:
            raise WorkflowMessageError("expected a session_record message")
        record = message.get("record")
        if not isinstance(record, dict) or not isinstance(record.get("type"), str):
            raise WorkflowMessageError("session_record needs a typed record object")
        control_sequence = message.get("control_sequence")
        if control_sequence is not None and (
            type(control_sequence) is not int or control_sequence < 0
        ):
            raise WorkflowMessageError("record control_sequence must be nonnegative")
        return record

    def _validate_camera_refs(self, record: dict[str, Any]) -> None:
        frames = record.get("camera_frames")
        if frames is None:
            return
        if not isinstance(frames, dict) or not frames:
            raise WorkflowMessageError("camera_frames must be a nonempty object")
        head = record.get("head_image")
        if head != frames.get("head_center"):
            raise WorkflowMessageError("head_image does not match head_center")
        episode = record.get("episode_id")
        tick = record.get("tick")
        if not isinstance(episode, str) or type(tick) is not int:
            raise WorkflowMessageError("a camera record needs episode_id and tick")
        capture_id = f"{episode}/{tick}"
        for camera, ref in frames.items():
            if not isinstance(ref, dict):
                raise WorkflowMessageError("camera frame reference must be an object")
            expectations = {
                "camera_id": camera,
                "capture_id": capture_id,
                "frame_id": f"{capture_id}/{camera}",
                "source_time_ns": record.get("time_ns"),
                "available_time_ns": record.get("decision_ns"),
                "encoding": "rgb8",
            }
            for key, expected in expectations.items():
                if ref.get(key) != expected:
                    raise WorkflowMessageError(
                        f"camera reference {key} does not match its tick"
                    )
            if not isinstance(ref.get("clock_id"), str) or not ref["clock_id"]:
                raise WorkflowMessageError("camera reference needs a clock")
            if not _valid_path(ref.get("path")):
                raise WorkflowMessageError("camera reference path is invalid")
            if type(ref.get("width")) is not int or ref["width"] < 1:
                raise WorkflowMessageError("camera reference width is invalid")
            if type(ref.get("height")) is not int or ref["height"] < 1:
                raise WorkflowMessageError("camera reference height is invalid")
            if not _valid_digest(ref.get("rgb_sha256")):
                raise WorkflowMessageError("camera reference image digest is invalid")

    def accept_record(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        if self._terminal_seen:
            raise WorkflowMessageError("record arrived after workflow_shutdown")
        if not self._manifest_open:
            raise WorkflowMessageError(
                "session record arrived before the control manifest"
            )
        record = self._validate_record_envelope(message)
        self._accept_record_sequence(message)
        self._validate_camera_refs(record)
        if record.get("type") == WORKFLOW_SHUTDOWN_RECORD:
            validate_shutdown_record(record)
            if (
                record.get("session_status") == "complete"
                and not self._session_end_seen
            ):
                raise WorkflowMessageError(
                    "shutdown evidence is complete before session_end was recorded"
                )
        if len(self._pending) >= self.max_pending_records:
            raise WorkflowMessageError("pending record limit exceeded")
        if self._images and not record.get("camera_frames"):
            raise WorkflowMessageError(
                "unmatched camera frame precedes a non-camera record"
            )
        self._pending.append(message)
        return self._drain_ready()

    @staticmethod
    def _validate_image(frame: dict[str, Any], image: np.ndarray) -> None:
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape) < 1
        ):
            raise WorkflowMessageError("camera image payload is not RGB uint8")
        if frame.get("width") != int(image.shape[1]) or frame.get("height") != int(
            image.shape[0]
        ):
            raise WorkflowMessageError(
                "camera image shape does not match its reference"
            )
        if rgb_sha256(image) != frame.get("rgb_sha256"):
            raise WorkflowMessageError(
                "camera image digest does not match its reference"
            )

    def accept_camera(
        self, frame: dict[str, Any], image: np.ndarray
    ) -> list[dict[str, Any]]:
        if self._terminal_seen:
            raise WorkflowMessageError("camera frame arrived after workflow_shutdown")
        sequence = frame.get("camera_sequence")
        if type(sequence) is not int or sequence < 0:
            raise WorkflowMessageError("camera_sequence must be a nonnegative integer")
        if sequence < self._expected_camera_sequence:
            raise WorkflowMessageError(
                f"duplicate camera sequence {sequence}; expected {self._expected_camera_sequence}"
            )
        if sequence > self._expected_camera_sequence:
            raise WorkflowMessageError(
                f"camera gap: expected sequence {self._expected_camera_sequence}, received {sequence}"
            )
        episode = frame.get("episode_id")
        tick = frame.get("tick")
        if not isinstance(episode, str) or not episode or type(tick) is not int:
            raise WorkflowMessageError(
                "camera frame needs valid episode/tick correlation"
            )
        camera = frame.get("camera_id")
        capture_id = frame.get("capture_id")
        if (
            not isinstance(camera, str)
            or not camera
            or capture_id != f"{episode}/{tick}"
            or frame.get("frame_id") != f"{capture_id}/{camera}"
        ):
            raise WorkflowMessageError(
                "camera frame tick does not match capture identity"
            )
        if type(frame.get("request_id")) is not int or frame["request_id"] < 1:
            raise WorkflowMessageError("camera frame needs its capture request_id")
        if (
            type(frame.get("control_sequence")) is not int
            or frame["control_sequence"] < 0
        ):
            raise WorkflowMessageError("camera frame needs a control_sequence")
        if not _valid_path(frame.get("path")):
            raise WorkflowMessageError("camera frame path is invalid")
        if not _valid_digest(frame.get("rgb_sha256")):
            raise WorkflowMessageError("camera frame image digest is invalid")
        self._validate_image(frame, image)
        frame_id = frame["frame_id"]
        if frame_id in self._images or frame_id in self._consumed_frames:
            raise WorkflowMessageError(f"duplicate camera frame {frame_id}")
        self._expected_camera_sequence += 1
        self._images[frame_id] = (frame, image)
        return self._drain_ready()

    @staticmethod
    def _validate_frame_match(
        message: dict[str, Any],
        camera: str,
        ref: dict[str, Any],
        frame: dict[str, Any],
    ) -> None:
        record = message["record"]
        for key in (
            "camera_id",
            "frame_id",
            "capture_id",
            "calibration_ref",
            "clock_id",
            "source_time_ns",
            "available_time_ns",
            "encoding",
            "path",
            "width",
            "height",
            "rgb_sha256",
        ):
            if frame.get(key) != ref.get(key):
                raise WorkflowMessageError(
                    f"camera payload {key} does not match the record reference"
                )
        if frame.get("episode_id") != record.get("episode_id") or frame.get(
            "tick"
        ) != record.get("tick"):
            raise WorkflowMessageError("camera payload tick does not match the record")
        if frame.get("control_sequence") != message.get("control_sequence"):
            raise WorkflowMessageError(
                "camera payload control_sequence does not match the record"
            )
        if frame.get("camera_id") != camera:
            raise WorkflowMessageError("camera payload camera mismatch")

    def _drain_ready(self) -> list[dict[str, Any]]:
        ready: list[dict[str, Any]] = []
        while self._pending:
            message = self._pending[0]
            record = message["record"]
            refs = record.get("camera_frames") or {}
            if any(ref["frame_id"] not in self._images for ref in refs.values()):
                break
            rgb = {}
            for camera, ref in refs.items():
                frame, image = self._images.pop(ref["frame_id"])
                self._validate_frame_match(message, camera, ref, frame)
                self._consumed_frames.add(ref["frame_id"])
                rgb[camera] = image
            self._pending.popleft()
            self.session.append(record, rgb_images=rgb)
            if record.get("type") == "session_end":
                self._session_end_seen = True
            if record.get("type") == WORKFLOW_SHUTDOWN_RECORD:
                self._terminal_seen = True
            ready.append(message)
        return ready


def receipt_for(
    message: dict[str, Any],
    *,
    dataflow_id: str,
    session_status: str | None = None,
    sealed: bool = False,
    accepted: bool = True,
    error: dict[str, str] | None = None,
) -> dict[str, Any]:
    record = message.get("record") or {}
    record_type = record.get("type")
    if record_type is None and message.get("message_type") == CONTROL_MANIFEST_MESSAGE:
        record_type = CONTROL_MANIFEST_MESSAGE
    receipt = {
        "message_type": RECORD_RECEIPT_MESSAGE,
        "schema_version": 1,
        "dataflow_id": dataflow_id,
        "producer": "recorder",
        "record_sequence": message.get("record_sequence"),
        "record_type": record_type,
        "control_sequence": message.get("control_sequence"),
        "episode_id": record.get("episode_id", message.get("episode_id", "")),
        "tick": record.get("tick", message.get("tick")),
        "accepted": accepted,
        "sealed": sealed,
    }
    if error is not None:
        receipt["error"] = error
    if session_status is not None:
        receipt["session_status"] = session_status
    return receipt
