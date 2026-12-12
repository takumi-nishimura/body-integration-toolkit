"""Shared validation helpers for atomic multi-arm command dispatch."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ..contracts import ArmCommand, ArmCommandResult, BatchSendResult, SendResult


def validated_arm_commands(commands: Iterable[ArmCommand]) -> tuple[ArmCommand, ...]:
    """Return immutable commands after checking target-level batch correlation."""
    items = tuple(commands)
    if not items:
        raise ValueError("An arm dispatch batch needs at least one command")
    ids = []
    for command in items:
        if not isinstance(command, ArmCommand):
            raise TypeError("Every dispatch batch item must be an ArmCommand")
        ids.append(command.target_id)
    if len(set(ids)) != len(ids):
        raise ValueError("An arm dispatch batch cannot repeat a target ID")
    return items


def control_exception_payload(exc: BaseException) -> dict[str, str | int | None]:
    """Encode diagnostics and the exit code for a deferred control interruption."""
    payload: dict[str, str | int | None] = {
        "type": type(exc).__name__,
        "message": "\n".join((str(exc), *getattr(exc, "__notes__", ()))).strip(),
    }
    if isinstance(exc, KeyboardInterrupt):
        payload["interrupt_type"] = "KeyboardInterrupt"
    elif isinstance(exc, SystemExit):
        payload["interrupt_type"] = "SystemExit"
        code = exc.code
        # Non-scalar codes use their display text and still exit with status 1.
        payload["system_exit_code"] = (
            code if code is None or isinstance(code, (int, str)) else str(code)
        )
    elif isinstance(exc, GeneratorExit):
        payload["interrupt_type"] = "GeneratorExit"
    return payload


def restore_control_interrupt(payload: Mapping[str, Any]) -> BaseException | None:
    """Return the deferred interruption represented by a control receipt."""
    interrupt_type = payload.get("interrupt_type", payload.get("type"))
    message = payload["message"]
    if interrupt_type == "KeyboardInterrupt":
        return KeyboardInterrupt(message)
    if interrupt_type == "SystemExit":
        exc = SystemExit(payload.get("system_exit_code", message))
        if message:
            exc.add_note(message)
        return exc
    if interrupt_type == "GeneratorExit":
        return GeneratorExit(message)
    return None


def rejected_arm_result(
    command: ArmCommand,
    reason: str,
    *,
    evidence: dict | None = None,
) -> ArmCommandResult:
    """Build a pre-write rejection receipt for one command."""
    send = SendResult(
        None,
        "tcp_pose_xyzw",
        (),
        reason,
        dict(evidence or {}),
    )
    return ArmCommandResult(
        command.target_id,
        command.command_id,
        "rejected",
        reason,
        send,
        attempted=False,
    )


def not_sent_arm_result(
    command: ArmCommand,
    reason: str,
    *,
    evidence: dict | None = None,
) -> ArmCommandResult:
    """Build a receipt for a command skipped before its write path."""
    send = SendResult(
        None,
        "tcp_pose_xyzw",
        (),
        reason,
        dict(evidence or {}),
    )
    return ArmCommandResult(
        command.target_id,
        command.command_id,
        "not_sent",
        reason,
        send,
        attempted=False,
    )


def correlate_batch_results(
    commands: tuple[ArmCommand, ...], batch: object
) -> dict[str, ArmCommandResult]:
    """Validate the complete batch before any controller consumes its receipt."""
    if not isinstance(batch, BatchSendResult):
        raise TypeError("send_batch must return a BatchSendResult")
    by_target = batch.by_target()
    expected = {command.target_id for command in commands}
    if set(by_target) != expected:
        raise ValueError("send_batch result target coverage mismatch")
    for command in commands:
        result = by_target[command.target_id]
        if result.command_id != command.command_id:
            raise ValueError("send_batch command_id correlation mismatch")
    if not batch.write_authorized and any(
        result.attempted or result.outcome == "accepted" for result in batch.results
    ):
        raise ValueError("unauthorized batch cannot contain an attempted write")
    return by_target
