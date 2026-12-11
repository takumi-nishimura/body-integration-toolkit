"""Measured-tracking admittance near certified operational boundaries.

The controller remains integrative in free space. Once the backend reports a scaled
or rejected reach/workspace boundary, this layer projects newly dispatched TCP
targets into a bounded position-error ball around the freshest measured TCP. The
projection is positional only; backend certification remains the final arbiter.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np

from ..contracts import Pose

_OPERATIONAL_BOUNDARY_REASONS = frozenset(
    {"ik_no_convergence", "tcp_outside_workspace_bounds"}
)
_PROJECTION_EPSILON_M = 1e-12


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if isfinite(value) else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _prediction_from_evidence(evidence: Mapping[str, Any]) -> Mapping[str, Any]:
    inspection = _mapping(evidence.get("batch_inspection"))
    if inspection:
        return inspection
    guard = _mapping(evidence.get("collision_guard"))
    prediction = _mapping(guard.get("prediction"))
    if prediction:
        return prediction
    return guard


def _motion_scaling(evidence: Mapping[str, Any]) -> Mapping[str, Any]:
    prediction = _prediction_from_evidence(evidence)
    scaling = _mapping(prediction.get("motion_scaling"))
    if scaling:
        return scaling
    return _mapping(_mapping(prediction.get("batch")).get("motion_scaling"))


def _workspace_tcp_bounds(evidence: Mapping[str, Any], arm: str) -> Mapping[str, Any]:
    prediction = _prediction_from_evidence(evidence)
    arms = _mapping(prediction.get("arms"))
    arm_evidence = _mapping(arms.get(arm))
    return _mapping(arm_evidence.get("tcp_bounds"))


def _operational_scaling_involves_arm(
    evidence: Mapping[str, Any], arm: str, original_reason: Any
) -> bool:
    if not isinstance(original_reason, str):
        return False
    scaling = _motion_scaling(evidence)
    original_evidence = _mapping(scaling.get("original_evidence"))
    for key in ("violating_arms", "failed_arms"):
        attributed = original_evidence.get(key)
        if isinstance(attributed, list) and attributed:
            return arm in attributed
    return True


def _workspace_escape_active(evidence: Mapping[str, Any], arm: str) -> bool:
    tcp_bounds = _workspace_tcp_bounds(evidence, arm)
    escape = _mapping(tcp_bounds.get("workspace_escape"))
    return escape.get("allowed") is True


def _workspace_boundary_direction(
    evidence: Mapping[str, Any], arm: str
) -> tuple[float, float, float] | None:
    tcp_bounds = _workspace_tcp_bounds(evidence, arm)
    violations = tcp_bounds.get("current_violations")
    if not isinstance(violations, list) or not violations:
        violations = tcp_bounds.get("violations")
    if not isinstance(violations, list):
        return None
    axes = {"x": 0, "y": 1, "z": 2}
    direction = np.zeros(3, dtype=float)
    for item in violations:
        violation = _mapping(item)
        axis = violation.get("axis")
        limit = violation.get("limit")
        if axis not in axes or limit not in {"minimum", "maximum"}:
            continue
        direction[axes[axis]] += 1.0 if limit == "maximum" else -1.0
    norm = float(np.linalg.norm(direction))
    if norm <= _PROJECTION_EPSILON_M:
        return None
    direction /= norm
    return (float(direction[0]), float(direction[1]), float(direction[2]))


def _translation_direction(
    reference: Pose | None, target: Pose | None
) -> tuple[float, float, float] | None:
    if reference is None or target is None:
        return None
    translation = np.asarray(target.position, dtype=float) - np.asarray(
        reference.position, dtype=float
    )
    norm = float(np.linalg.norm(translation))
    if norm <= _PROJECTION_EPSILON_M:
        return None
    direction = translation / norm
    return (float(direction[0]), float(direction[1]), float(direction[2]))


def _componentwise_retreat_direction(
    intent_direction: tuple[float, float, float],
    boundary_direction: tuple[float, float, float],
) -> bool:
    """Return whether intent stays inside the violated-face retreat cone."""
    inward = False
    for intent, outward in zip(intent_direction, boundary_direction, strict=True):
        if abs(outward) <= _PROJECTION_EPSILON_M:
            continue
        projection = float(intent * outward)
        if projection > _PROJECTION_EPSILON_M:
            return False
        if projection < -_PROJECTION_EPSILON_M:
            inward = True
    return inward


def _pose_record(pose: Pose) -> dict[str, list[float]]:
    return {
        "position": [float(v) for v in pose.position],
        "quaternion_xyzw": [float(v) for v in pose.quaternion_xyzw],
    }


@dataclass
class _ArmAdmittanceState:
    active: bool = False
    reason: str = ""
    activations: int = 0
    close_samples: int = 0
    measured_position: tuple[float, float, float] | None = None
    progress_direction: tuple[float, float, float] | None = None
    progress_monitoring: bool = False
    no_progress_ticks: int = 0
    last_progress_m: float | None = None
    progress_timeout: bool = False
    boundary_direction: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class TrackingAdmittanceShape:
    target: Pose
    evidence: dict[str, Any] | None


class TrackingAdmittance:
    """Boundary-conditioned positional admittance for previous-target control."""

    def __init__(
        self,
        *,
        position_error_m: float,
        exit_position_error_m: float,
        exit_hold_ticks: int = 10,
        progress_timeout_ticks: int = 20,
        progress_minimum_m: float = 1e-5,
    ) -> None:
        if not isfinite(position_error_m) or position_error_m <= 0:
            raise ValueError("admittance position error must be finite and positive")
        if (
            not isfinite(exit_position_error_m)
            or exit_position_error_m <= 0
            or exit_position_error_m >= position_error_m
        ):
            raise ValueError(
                "admittance exit position error must be positive and below the entry limit"
            )
        if isinstance(exit_hold_ticks, bool) or type(exit_hold_ticks) is not int:
            raise TypeError("admittance exit hold ticks must be a positive integer")
        if exit_hold_ticks < 1:
            raise ValueError("admittance exit hold ticks must be a positive integer")
        if (
            isinstance(progress_timeout_ticks, bool)
            or type(progress_timeout_ticks) is not int
        ):
            raise TypeError(
                "admittance progress timeout ticks must be a positive integer"
            )
        if progress_timeout_ticks < 1:
            raise ValueError(
                "admittance progress timeout ticks must be a positive integer"
            )
        if not isfinite(progress_minimum_m) or progress_minimum_m <= 0:
            raise ValueError("admittance progress minimum must be finite and positive")
        self.position_error_m = float(position_error_m)
        self.exit_position_error_m = float(exit_position_error_m)
        self.exit_hold_ticks = exit_hold_ticks
        self.progress_timeout_ticks = progress_timeout_ticks
        self.progress_minimum_m = float(progress_minimum_m)
        self._states: dict[str, _ArmAdmittanceState] = {}

    @staticmethod
    def _clear_progress(state: _ArmAdmittanceState) -> None:
        state.measured_position = None
        state.progress_direction = None
        state.progress_monitoring = False
        state.no_progress_ticks = 0
        state.last_progress_m = None
        state.progress_timeout = False

    @staticmethod
    def _clear_boundary_state(state: _ArmAdmittanceState) -> None:
        TrackingAdmittance._clear_progress(state)
        state.boundary_direction = None

    def reset(self, arm: str | None = None) -> None:
        """Clear admittance state for one re-armed arm, or for every arm."""
        if arm is None:
            self._states.clear()
        else:
            self._states.pop(arm, None)

    def observe_measurement(self, arm: str, measured: Pose) -> bool:
        """Return whether clamped motion has made no measured progress too long."""
        state = self._states.get(arm)
        if (
            state is None
            or not state.active
            or not state.progress_monitoring
            or state.measured_position is None
            or state.progress_direction is None
        ):
            return False
        movement = np.asarray(measured.position, dtype=float) - np.asarray(
            state.measured_position, dtype=float
        )
        progress = float(np.dot(movement, np.asarray(state.progress_direction)))
        state.last_progress_m = progress
        if progress >= self.progress_minimum_m:
            state.no_progress_ticks = 0
        else:
            state.no_progress_ticks += 1
            if state.no_progress_ticks >= self.progress_timeout_ticks:
                state.progress_timeout = True
        return state.progress_timeout

    def progress_evidence(self, arm: str) -> dict[str, Any] | None:
        """Return serializable progress state for a progress-timeout hold."""
        state = self._states.get(arm)
        if state is None or not state.progress_timeout:
            return None
        return {
            "schema_version": 1,
            "implementation": "boundary_conditioned_position_admittance",
            "active": state.active,
            "boundary_reason": state.reason,
            "boundary_direction": list(state.boundary_direction)
            if state.boundary_direction is not None
            else None,
            "progress_timeout": True,
            "progress_timeout_ticks": self.progress_timeout_ticks,
            "progress_minimum_m": self.progress_minimum_m,
            "progress_monitoring": state.progress_monitoring,
            "no_progress_ticks": state.no_progress_ticks,
            "last_progress_m": state.last_progress_m,
            "orientation_paced": False,
        }

    def observe_result(
        self,
        arm: str,
        *,
        outcome: str,
        reason: str,
        evidence: Mapping[str, Any],
        measured_position_error_m: float | None,
        reference: Pose | None = None,
        input_target: Pose | None = None,
    ) -> None:
        """Update boundary hysteresis from one settled backend result."""
        state = self._states.setdefault(arm, _ArmAdmittanceState())
        scaling = _motion_scaling(evidence)
        original_reason = scaling.get("original_reason")
        scaling_boundary = (
            isinstance(original_reason, str)
            and original_reason in _OPERATIONAL_BOUNDARY_REASONS
            and _operational_scaling_involves_arm(evidence, arm, original_reason)
        )
        rejection_boundary = (
            outcome == "rejected" and reason in _OPERATIONAL_BOUNDARY_REASONS
        )
        workspace_escape = _workspace_escape_active(evidence, arm)
        if scaling_boundary or rejection_boundary or workspace_escape:
            if scaling_boundary and isinstance(original_reason, str):
                boundary_reason = original_reason
            elif workspace_escape:
                boundary_reason = "tcp_outside_workspace_bounds"
            else:
                boundary_reason = reason
            if not state.active:
                state.activations += 1
                self._clear_progress(state)
            state.active = True
            state.reason = boundary_reason
            evidence_direction = _workspace_boundary_direction(evidence, arm)
            translation_direction = _translation_direction(reference, input_target)
            if evidence_direction is not None:
                state.boundary_direction = evidence_direction
            elif translation_direction is not None:
                if state.boundary_direction is None:
                    state.boundary_direction = translation_direction
                else:
                    projection = float(
                        np.dot(
                            np.asarray(translation_direction),
                            np.asarray(state.boundary_direction),
                        )
                    )
                    if projection > _PROJECTION_EPSILON_M:
                        state.boundary_direction = translation_direction
            state.close_samples = 0
            return

        if outcome != "accepted":
            self._clear_progress(state)
            state.close_samples = 0
            return

        fraction = _finite(scaling.get("fraction"))
        scaling_is_collision_only = original_reason == "path_clearance_violation"
        scaled = (
            fraction is not None
            and fraction < 1.0 - _PROJECTION_EPSILON_M
            and not scaling_is_collision_only
        )
        close = (
            measured_position_error_m is not None
            and measured_position_error_m <= self.exit_position_error_m
        )
        if not scaled and close:
            state.close_samples += 1
            if state.close_samples >= self.exit_hold_ticks:
                state.active = False
                state.reason = ""
                state.close_samples = 0
                self._clear_boundary_state(state)
        else:
            state.close_samples = 0

    def shape(
        self,
        arm: str,
        target: Pose,
        measured: Pose | None,
        reference: Pose | None = None,
    ) -> TrackingAdmittanceShape:
        """Project an active boundary target into the measured-error budget."""
        state = self._states.get(arm)
        if state is None or not state.active or measured is None:
            return TrackingAdmittanceShape(target, None)
        offset = np.asarray(target.position, dtype=float) - np.asarray(
            measured.position, dtype=float
        )
        distance = float(np.linalg.norm(offset))
        scale = 1.0
        paced = target
        if distance > self.position_error_m + _PROJECTION_EPSILON_M:
            scale = self.position_error_m / distance
            x, y, z = (
                float(value)
                for value in np.asarray(measured.position, dtype=float) + offset * scale
            )
            paced = Pose((x, y, z), target.quaternion_xyzw)
        state.measured_position = measured.position

        def direction(vector) -> tuple[float, float, float] | None:
            array = np.asarray(vector, dtype=float)
            norm = float(np.linalg.norm(array))
            if norm <= _PROJECTION_EPSILON_M:
                return None
            array = array / norm
            return (float(array[0]), float(array[1]), float(array[2]))

        input_direction = None
        if reference is not None:
            input_direction = direction(
                np.asarray(target.position, dtype=float)
                - np.asarray(reference.position, dtype=float)
            )
        outstanding_direction = direction(
            np.asarray(paced.position, dtype=float)
            - np.asarray(measured.position, dtype=float)
        )

        if input_direction is not None:
            intent_direction = input_direction
            intent_source = "input"
        elif outstanding_direction is not None:
            intent_direction = outstanding_direction
            intent_source = "outstanding_error"
        else:
            intent_direction = None
            intent_source = "none"
        progress_direction = outstanding_direction
        progress_aligned = False
        if progress_direction is not None and intent_direction is not None:
            progress_alignment = float(
                np.dot(np.asarray(progress_direction), np.asarray(intent_direction))
            )
            progress_aligned = progress_alignment > _PROJECTION_EPSILON_M
        retreating = True
        if state.boundary_direction is not None and intent_direction is not None:
            retreating = _componentwise_retreat_direction(
                intent_direction, state.boundary_direction
            )
        if (
            intent_direction is not None
            and progress_direction is not None
            and progress_aligned
            and (retreating or state.boundary_direction is None)
        ):
            state.progress_direction = progress_direction
            state.progress_monitoring = True
        else:
            state.progress_direction = None
            state.progress_monitoring = False
            state.no_progress_ticks = 0
        admitted_distance = min(distance, self.position_error_m)
        evidence = {
            "schema_version": 1,
            "implementation": "boundary_conditioned_position_admittance",
            "active": True,
            "boundary_reason": state.reason,
            "boundary_direction": list(state.boundary_direction)
            if state.boundary_direction is not None
            else None,
            "activations": state.activations,
            "applied": scale < 1.0,
            "scale": scale,
            "input_target": _pose_record(target),
            "paced_target": _pose_record(paced),
            "measured_position": [float(v) for v in measured.position],
            "position_error_before_m": distance,
            "position_error_after_m": admitted_distance,
            "admittance_position_error_m": self.position_error_m,
            "exit_position_error_m": self.exit_position_error_m,
            "exit_hold_ticks": self.exit_hold_ticks,
            "close_samples": state.close_samples,
            "progress_timeout_ticks": self.progress_timeout_ticks,
            "progress_minimum_m": self.progress_minimum_m,
            "progress_monitoring": state.progress_monitoring,
            "progress_intent_source": intent_source,
            "no_progress_ticks": state.no_progress_ticks,
            "last_progress_m": state.last_progress_m,
            "progress_timeout": state.progress_timeout,
            "orientation_paced": False,
        }
        return TrackingAdmittanceShape(paced, evidence)
