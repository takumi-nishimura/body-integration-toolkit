"""Backend contract shared by simulated, real and mock body backends.

The lifecycle, state and capability types keep their identity from
``body_integration_toolkit.contracts`` so that the workflow, runtime and every
backend exchange the same objects. This module is their backend-facing home.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..bodies.hand import HandCommand, HandSendResult, HandState
from ..contracts import (
    BackendCapabilities,
    BackendLifecycle,
    BodyBackend,
    BodyState,
    Pose,
    SendResult,
)

LIFECYCLE_STATES = (
    "DISCONNECTED",
    "READY",
    "ARMED",
    "RUNNING",
    "HOLD",
    "FAULT",
    "STOPPED",
)

BACKEND_METHODS = (
    "capabilities",
    "connect",
    "prepare",
    "enable",
    "hold",
    "stop",
    "fault",
    "disconnect",
    "observe",
    "send",
    "send_batch",
    "advance",
    "close",
)


@runtime_checkable
class HandBackend(Protocol):
    """Optional hand channel exposed next to the arm contract."""

    def observe_hands(self) -> dict[str, HandState]: ...
    def send_hand(self, target_id: str, command: HandCommand) -> HandSendResult: ...


def conforms_to_body_backend(backend: object) -> bool:
    """Check the structural BodyBackend surface without calling the backend."""
    return hasattr(type(backend), "lifecycle_state") and all(
        callable(getattr(backend, name, None)) for name in BACKEND_METHODS
    )


def raise_or_note_cleanup(
    cleanup_errors: list[tuple[str, BaseException]], primary: BaseException | None
) -> None:
    """Preserve the first interruption and attach other shutdown failures."""
    if not cleanup_errors:
        return
    errors = ([("operation", primary)] if primary is not None else []) + cleanup_errors
    selected_operation, selected = next(
        (entry for entry in errors if not isinstance(entry[1], Exception)),
        errors[0],
    )
    if selected is not primary:
        selected.add_note(f"backend {selected_operation} cleanup failed")
    for operation, error in errors:
        if error is selected:
            continue
        detail = f"{type(error).__name__}: {error}"
        context = (
            "backend operation failed"
            if error is primary
            else f"backend {operation} cleanup failed"
        )
        for note in (f"{context}: {detail}", *getattr(error, "__notes__", ())):
            if note not in getattr(selected, "__notes__", ()):
                selected.add_note(note)
    if selected is not primary:
        raise selected


__all__ = [
    "BACKEND_METHODS",
    "raise_or_note_cleanup",
    "LIFECYCLE_STATES",
    "BackendCapabilities",
    "BackendLifecycle",
    "BodyBackend",
    "BodyState",
    "HandBackend",
    "Pose",
    "SendResult",
    "conforms_to_body_backend",
]
