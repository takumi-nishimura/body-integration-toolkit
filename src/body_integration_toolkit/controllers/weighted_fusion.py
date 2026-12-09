"""Standard weighted incremental fusion behind the Controller contract.

This module is the canonical home of the fusion numerics, state transitions,
Decision type and controller-facing Sample type.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import fsum, hypot, isfinite
from operator import index
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

from ..workflow.sample_alignment import (
    Endpoint,
    Sample,
    SampleHistory,
    relative_rotation,
)
from ..body_safety import RETRIABLE_REJECTION_REASONS
from ..contracts import Pose

__all__ = ["Decision", "Sample", "WEIGHTED_FUSION", "WeightedFusion"]

WEIGHTED_FUSION = "weighted_fusion"

Vector3 = tuple[float, float, float]
_ZERO: Vector3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Contribution:
    """Frozen start, causal end, and the unweighted increment in the common frame."""

    start: Endpoint | None
    end: Endpoint
    delta_position_m: Vector3 | None
    delta_rotvec_rad: Vector3 | None
    reason: str


@dataclass(frozen=True)
class Decision:
    """Both times and the interval start are nanoseconds on the caller's session clock.

    Only CANDIDATE carries a new command ID. pending_command_id identifies an
    outstanding earlier proposal whose frozen end starts this observation interval.
    PENDING awaits that command, SKIPPED denotes an already committed logical tick,
    and HOLD requires explicit re-arming.
    All fields, including source records, can be serialized with dataclasses.asdict.
    """

    time_ns: int
    decision_ns: int
    interval_start_ns: int
    mode: str
    weights: dict[str, float]
    status: str
    reason: str
    inputs: dict[str, Contribution] = field(default_factory=dict)
    reference: Pose | None = None
    delta_position_m: Vector3 | None = None
    delta_rotvec_rad: Vector3 | None = None
    raw_target: Pose | None = None
    limited_target: Pose | None = None
    command_id: int | None = None
    pending_command_id: int | None = None


@dataclass(frozen=True)
class _Command:
    command_id: int
    time_ns: int
    endpoints: dict[str, Endpoint]
    optional: frozenset[str]


def _normalized(weights: Mapping[str, float]) -> dict[str, float]:
    if not weights or any(not isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError(
            "Fusion weights must be finite, nonnegative and have a positive sum"
        )
    scale = max(weights.values())
    if scale == 0:
        raise ValueError("Fusion weights must have a positive sum")
    ratios = {op: float(weights[op] / scale) for op in sorted(weights)}
    total = fsum(ratios.values())
    return {op: ratio / total for op, ratio in ratios.items()}


def _contribution(
    start: Endpoint | None,
    end: Endpoint,
    max_rotation_rad: float,
    *,
    was_optional: bool,
) -> Contribution:
    if end.pose is None or (end.reason and not was_optional):
        return Contribution(start, end, None, None, end.reason)
    if start is None or start.pose is None or end.reason:
        return Contribution(start, end, _ZERO, _ZERO, "baseline")
    dx, dy, dz = (
        b - a for a, b in zip(start.pose.position, end.pose.position, strict=True)
    )
    position = (dx, dy, dz)
    if not all(isfinite(v) for v in position):
        return Contribution(start, end, None, None, "nonfinite_increment")
    rotation = relative_rotation(start.pose, end.pose)
    if rotation.magnitude() > max_rotation_rad:
        return Contribution(start, end, None, None, "rotation_limit")
    return Contribution(start, end, position, tuple(rotation.as_rotvec()), "increment")


def _targets(
    reference: Pose, position: np.ndarray, rotvec: np.ndarray, max_step_m: float
) -> tuple[Pose, Pose] | None:
    if not (np.any(position) or np.any(rotvec)):
        return reference, reference
    length = hypot(*position)
    with np.errstate(over="ignore"):
        raw_position = np.array(reference.position) + position
    if not isfinite(length) or not np.all(np.isfinite(raw_position)):
        return None
    orientation = reference.quaternion_xyzw
    if np.any(rotvec):
        rotation = Rotation.from_rotvec(rotvec) * Rotation.from_quat(orientation)
        assert isinstance(rotation, Rotation)
        orientation = tuple(rotation.as_quat())
    raw = Pose(tuple(raw_position), orientation)
    if length <= max_step_m:
        return raw, raw
    constrained = np.array(reference.position) + (position / length) * max_step_m
    return raw, Pose(tuple(constrained), orientation)


class WeightedFusion:
    """Propose and settle at most one command per target on a single session clock.

    The caller supplies calibrated common-frame poses. A fresh measured pose seeds
    startup and recovery. In measured_pose mode it is required for every new
    candidate. In previous_target mode a successful acknowledgement supplies the
    next reference. max_step_m limits Euclidean translation from that tick's reference.
    max_rotation_rad rejects oversized individual input increments before weighting.
    max_interval_ns bounds the control interval and the sample gaps used for motion
    and interpolation. At decision time max_age_ns bounds the age of an exact or held
    source, or the age of the logical endpoint for a bracketed interpolation.

    To report rejection, failure or an ambiguous timeout, call acknowledge(id, None).
    HOLD is latched for send failures and required input/reference failures. Subsequent
    propose calls emit no command. A matching result can still settle a command
    already outstanding when an input fault occurred. After resolving device commands and
    verifying body state, call reset(), then propose with current samples and a fresh
    measured pose. This creates a zero-increment baseline candidate. Acknowledge its
    actual send before further motion. IDs never repeat within this controller.
    """

    controller_type = WEIGHTED_FUSION
    modes = ("previous_target", "measured_pose")

    @classmethod
    def from_config(cls, config) -> "WeightedFusion":
        """Construct one per-target instance from a weighted-fusion configuration."""
        if config.controller_type != cls.controller_type:
            raise ValueError(
                f"{cls.__name__} cannot use controller type {config.controller_type!r}"
            )
        return cls(**config.controller_kwargs())

    def __init__(
        self,
        *,
        mode: str = "previous_target",
        max_age_ns: int,
        max_interval_ns: int,
        max_rotation_rad: float,
        max_step_m: float,
    ) -> None:
        if mode not in ("previous_target", "measured_pose"):
            raise ValueError(f"Unsupported reference mode: {mode}")
        self._mode = mode
        self._max_age_ns, self._max_interval_ns = (
            index(max_age_ns),
            index(max_interval_ns),
        )
        if self._max_age_ns < 0 or self._max_interval_ns <= 0:
            raise ValueError(
                "Maximum age must be nonnegative and maximum interval must be positive"
            )
        if not all(isfinite(v) and v >= 0 for v in (max_rotation_rad, max_step_m)):
            raise ValueError(
                "Rotation and translation limits must be finite and nonnegative"
            )
        self._max_rotation_rad, self._max_step_m = (
            float(max_rotation_rad),
            float(max_step_m),
        )
        self._lock = Lock()
        self._next_id = 1
        self.reset()

    def reset(self) -> None:
        """Re-arm explicitly, invalidating pending IDs and clearing endpoints, history and reference."""
        with self._lock:
            self._histories: dict[str, SampleHistory] = {}
            self._last_tick: tuple[int, int] | None = None
            self._pending: _Command | None = None
            self._accepted: _Command | None = None
            self._accepted_target: Pose | None = None
            self._hold_reason = ""
            self._optional_losses: dict[str, str] = {}
            self._pending_rebases: set[str] = set()
            self._rebase_baselines: dict[str, Endpoint] = {}
            self._last_settlement_ns: int | None = None

    def note_input_rebase(self, operator: str) -> None:
        """Authorize the next valid input generation as a calibration baseline."""
        if not isinstance(operator, str) or not operator:
            raise ValueError("A rebased operator ID must be a nonempty string")
        with self._lock:
            self._pending_rebases.add(operator)

    @staticmethod
    def _endpoint_epoch(endpoint: Endpoint) -> int | None:
        return endpoint.sources[-1].source_epoch if endpoint.sources else None

    def hold(self, reason: str) -> None:
        """Latch an externally verified hold without erasing a pending command result."""
        if not isinstance(reason, str) or not reason:
            raise ValueError("An external hold requires a nonempty reason")
        with self._lock:
            if not self._hold_reason:
                self._hold_reason = reason

    def acknowledge(
        self,
        command_id: int,
        sent_target: Pose | None,
        *,
        outcome: str | None = None,
        reason: str = "",
        settled_time_ns: int | None = None,
    ) -> bool:
        """Return True if this result settled the pending ID, including a matching failure."""
        if outcome not in (None, "accepted", "rejected", "unknown", "not_sent"):
            raise ValueError(f"Unsupported command outcome: {outcome}")
        if sent_target is not None and outcome not in (None, "accepted"):
            raise ValueError("An accepted target requires the accepted outcome")
        with self._lock:
            pending = self._pending
            if (
                pending is None
                or isinstance(command_id, bool)
                or index(command_id) != pending.command_id
            ):
                return False
            if sent_target is not None and not isinstance(sent_target, Pose):
                raise TypeError("A matching acknowledgement requires a Pose or None")
            self._pending = None
            # A rejection or timeout is still a backend settlement. Runtime passes
            # the completion time of the send call; direct controller users that
            # omit it retain the conservative pending-command start time.
            settlement = (
                pending.time_ns if settled_time_ns is None else index(settled_time_ns)
            )
            self._last_settlement_ns = max(pending.time_ns, settlement)
            if sent_target is None:
                base = {
                    "rejected": "send_rejected",
                    "unknown": "send_unknown",
                    "not_sent": "send_not_sent",
                }.get(outcome, "send_unconfirmed")
                # Operational boundary rejections clear the pending command
                # without latching: the reference stays at the last accepted
                # target and the next tick retries from fresh input. When nothing
                # executed, anchor each input at the endpoint of the unexecutable
                # command. This reuses the rebase baseline path rather than
                # rewriting history: the input stream itself remains continuous,
                # but the virtual displacement accumulated while the backend was
                # refusing motion is no longer part of future commands.
                if outcome == "rejected" and reason in RETRIABLE_REJECTION_REASONS:
                    for op, endpoint in pending.endpoints.items():
                        existing = self._rebase_baselines.get(op)
                        if existing is None or endpoint.time_ns >= existing.time_ns:
                            self._rebase_baselines[op] = endpoint
                else:
                    self._hold_reason = f"{base}:{reason}" if reason else base
            else:
                self._accepted, self._accepted_target = pending, sent_target
            return True

    def _hold(self, decision: Decision, reason: str) -> Decision:
        self._hold_reason = reason
        return replace(decision, status="HOLD", reason=reason)

    def _aligned_inputs(
        self,
        time_ns: int,
        decision_ns: int,
        base: _Command | None,
        optional: frozenset[str],
    ) -> dict[str, Contribution]:
        inputs = {}
        for op, history in self._histories.items():
            start = base.endpoints.get(op) if base is not None else None
            rebase_start = self._rebase_baselines.get(op)
            if rebase_start is not None and (
                start is None or rebase_start.time_ns >= start.time_ns
            ):
                start = rebase_start
            end = history.align(
                time_ns,
                decision_ns,
                previous=start,
                max_age_ns=self._max_age_ns,
                max_interval_ns=self._max_interval_ns,
                max_rotation_rad=self._max_rotation_rad,
            )
            if not end.reason and op in self._optional_losses:
                end = replace(end, reason=self._optional_losses[op])
            was_optional = (
                op in optional
                or op in self._optional_losses
                or (base is not None and op in base.optional)
            )
            if op in self._pending_rebases and end.pose is not None:
                start_epoch = self._endpoint_epoch(start) if start is not None else None
                end_epoch = self._endpoint_epoch(end)
                generation_changed = start_epoch is None or end_epoch != start_epoch
                continuity_error = end.reason not in {"", "epoch_changed"}
                if generation_changed and (not continuity_error or was_optional):
                    self._pending_rebases.remove(op)
                    self._rebase_baselines[op] = end
                    inputs[op] = Contribution(start, end, _ZERO, _ZERO, "baseline")
                    continue
            inputs[op] = _contribution(
                start,
                end,
                self._max_rotation_rad,
                was_optional=was_optional,
            )
        return inputs

    def propose(
        self,
        time_ns: int,
        samples: Mapping[str, Sample],
        weights: Mapping[str, float],
        measured: Pose | None,
        *,
        decision_ns: int | None = None,
    ) -> Decision:
        """Observe newly supplied samples and evaluate the logical endpoint at time_ns.

        decision_ns defaults to time_ns. Both must advance monotonically until reset.
        weights names the current operator set. Include a zero weight to keep tracking
        an optional source. An unavailable optional source contributes nothing. Its
        first valid endpoint after loss seeds its own baseline with zero displacement.
        """
        time_ns = index(time_ns)
        decision_ns = time_ns if decision_ns is None else index(decision_ns)
        normalized = _normalized(weights)
        optional = frozenset(op for op, weight in weights.items() if weight == 0)
        if any(op != sample.operator_id for op, sample in samples.items()):
            raise ValueError("Each sample key must match its operator ID")
        with self._lock:
            if decision_ns < time_ns or (
                self._last_tick is not None
                and (time_ns < self._last_tick[0] or decision_ns < self._last_tick[1])
            ):
                raise ValueError(
                    "Logical and decision times must be ordered on one monotonic session clock"
                )
            self._last_tick = (time_ns, decision_ns)
            self._histories = {
                op: self._histories.get(op) or SampleHistory() for op in normalized
            }
            for op, history in self._histories.items():
                if op in samples:
                    history.add(samples[op])
                history.advance(decision_ns)
            return self._decide(time_ns, decision_ns, normalized, optional, measured)

    def _decide(
        self,
        time_ns: int,
        decision_ns: int,
        normalized: dict[str, float],
        optional: frozenset[str],
        measured: Pose | None,
    ) -> Decision:
        pending = self._pending
        base = pending or self._accepted
        if pending is not None:
            start_ns = pending.time_ns
        elif self._last_settlement_ns is not None:
            start_ns = self._last_settlement_ns
        else:
            start_ns = base.time_ns if base is not None else time_ns
        decision = Decision(
            time_ns,
            decision_ns,
            start_ns,
            self._mode,
            normalized,
            "HOLD",
            self._hold_reason,
            pending_command_id=pending.command_id if pending is not None else None,
        )
        if self._hold_reason:
            return decision
        if pending is None and base is not None and time_ns == start_ns:
            return replace(decision, status="SKIPPED", reason="committed_tick")
        if time_ns - start_ns > self._max_interval_ns:
            return self._hold(decision, "interval_too_long")

        inputs = self._aligned_inputs(time_ns, decision_ns, base, optional)
        decision = replace(decision, inputs=inputs)

        position = np.zeros(3)
        rotvec = np.zeros(3)
        for op, item in inputs.items():
            weight = normalized[op]
            if op in optional:
                if pending is not None and op in pending.endpoints and item.end.reason:
                    self._optional_losses[op] = item.end.reason
                continue
            if item.delta_position_m is None or item.delta_rotvec_rad is None:
                return self._hold(decision, f"{item.reason}:{op}")
            position += np.array(item.delta_position_m) * weight
            rotvec += np.array(item.delta_rotvec_rad) * weight

        if pending is not None:
            return replace(decision, status="PENDING", reason="awaiting_ack")
        reference = (
            measured
            if base is None or self._mode == "measured_pose"
            else self._accepted_target
        )
        if reference is None:
            return self._hold(decision, "missing_measurement")
        decision = replace(decision, reference=reference)
        targets = _targets(reference, position, rotvec, self._max_step_m)
        if targets is None:
            return self._hold(decision, "nonfinite_target")
        raw, limited = targets
        command_id = self._next_id
        self._next_id += 1
        self._pending = _Command(
            command_id,
            time_ns,
            {op: item.end for op, item in inputs.items()},
            optional,
        )
        self._optional_losses.clear()
        return replace(
            decision,
            status="CANDIDATE",
            reason="baseline" if base is None else "increment",
            command_id=command_id,
            raw_target=raw,
            limited_target=limited,
            delta_position_m=tuple(position),
            delta_rotvec_rad=tuple(rotvec),
        )
