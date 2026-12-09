"""L1 operation-feel shaping between fusion candidates and backend dispatch.

The layer uses boundary evidence already returned by the backend. Collision response is
scalar and history based because certified closest-point directions are not exported;
axis-aligned TCP bounds, when present in backend evidence, use their supported box
geometry. The layer never inspects collision geometry itself and never replaces backend
certification as the safety arbiter.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any, cast

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..body_safety import RETRIABLE_REJECTION_REASONS
from ..contracts import Pose

_PROJECTION_EPSILON_M = 1e-12
_OPERATIONAL_REASONS = frozenset({"ik_no_convergence", "tcp_outside_workspace_bounds"})
_IMPLEMENTATION = "l1_evidence_based_operation_feel"
_LIMITATIONS = [
    "collision_direction_is_prior_boundary_command_translation_not_a_certified_contact_normal",
    "multi_boundary_geometry_and_pure_rotation_direction_are_not_resolved",
    "batch_level_boundary_evidence_is_not_causally_attributed_to_one_arm",
    "workspace_bounds_use_the_nearest_axis_aligned_face_not_configuration_space_geometry",
    "backend_certification_remains_the_final_safety_arbiter",
]


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if isfinite(value) else None


def _positive_finite(value: Any) -> float | None:
    value = _finite(value)
    return value if value is not None and value > 0.0 else None


def _triplet(value: Any) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    values = tuple(_finite(item) for item in value)
    if any(item is None for item in values):
        return None
    return cast(tuple[float, float, float], values)


def _clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def _smoothstep(value: float) -> float:
    value = _clamp01(value)
    return value * value * (3.0 - 2.0 * value)


def _pose_record(pose: Pose) -> dict[str, list[float]]:
    return {
        "position": [float(v) for v in pose.position],
        "quaternion_xyzw": [float(v) for v in pose.quaternion_xyzw],
    }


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
    if any(
        key in guard
        for key in (
            "batch",
            "batch_status",
            "motion_scaling",
            "minimum_certified_clearance_m",
        )
    ):
        return guard
    return {}


def _batch_from_prediction(prediction: Mapping[str, Any]) -> Mapping[str, Any]:
    batch = _mapping(prediction.get("batch"))
    if batch:
        return batch
    if any(
        key in prediction
        for key in (
            "minimum_certified_clearance_m",
            "collision_margin_m",
            "effective_collision_margin_m",
            "collision_pair",
            "worst_pair",
        )
    ):
        return prediction
    return {}


def _scaling_from_prediction(prediction: Mapping[str, Any]) -> Mapping[str, Any]:
    scaling = _mapping(prediction.get("motion_scaling"))
    if scaling:
        return scaling
    return _mapping(_batch_from_prediction(prediction).get("motion_scaling"))


def _acceptance_kind(prediction: Mapping[str, Any]) -> str:
    acceptance = _mapping(prediction.get("acceptance"))
    kind = acceptance.get("kind")
    if isinstance(kind, str):
        return kind
    if isinstance(prediction.get("escape_acceptance"), Mapping):
        return "escape_non_worsening"
    batch = _batch_from_prediction(prediction)
    if isinstance(batch.get("escape_acceptance"), Mapping):
        return "escape_non_worsening"
    return ""


def _interpolate_pose(origin: Pose, target: Pose, fraction: float) -> Pose:
    if fraction <= 0.0:
        return origin
    if fraction >= 1.0:
        return target
    p0 = np.asarray(origin.position, dtype=float)
    p1 = np.asarray(target.position, dtype=float)
    sx, sy, sz = (float(v) for v in p0 + fraction * (p1 - p0))
    position = (sx, sy, sz)
    q0 = np.asarray(origin.quaternion_xyzw, dtype=float)
    q1 = np.asarray(target.quaternion_xyzw, dtype=float)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    rotations = Rotation.from_quat(np.stack([q0, q1]))
    slerp = Slerp([0.0, 1.0], rotations)
    qx, qy, qz, qw = (float(v) for v in slerp([fraction]).as_quat()[0])
    return Pose(position, (qx, qy, qz, qw))


def _rotation_delta(reference: Pose, target: Pose) -> float:
    rotation = cast(
        Rotation,
        Rotation.from_quat(target.quaternion_xyzw)
        * Rotation.from_quat(reference.quaternion_xyzw).inv(),
    )
    return float(rotation.magnitude())


def _pair_record(batch: Mapping[str, Any]) -> dict[str, Any] | None:
    pair = _mapping(batch.get("collision_pair")) or _mapping(batch.get("worst_pair"))
    if not pair:
        return None
    record: dict[str, Any] = {}
    for key in ("geom1", "geom2", "arm1", "arm2"):
        value = pair.get(key)
        if isinstance(value, str) and value:
            record[key] = value
    for key in ("distance_m", "certified_clearance_m"):
        value = _finite(pair.get(key))
        if value is not None:
            record[key] = value
    return record or None


def _tcp_bounds_record(
    prediction: Mapping[str, Any], arm: str
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    arms = _mapping(prediction.get("arms"))
    arm_evidence = _mapping(arms.get(arm))
    bounds = _mapping(arm_evidence.get("tcp_bounds"))
    if not bounds:
        return None
    if bounds.get("frame", "body_root") != "body_root":
        return None
    if bounds.get("unit", "m") != "m":
        return None
    minimum = _triplet(bounds.get("minimum"))
    maximum = _triplet(bounds.get("maximum"))
    if minimum is None or maximum is None:
        return None
    if not all(lo < hi for lo, hi in zip(minimum, maximum, strict=True)):
        return None
    return minimum, maximum


@dataclass(frozen=True)
class OperationFeelConfig:
    """Strictly validated settings for evidence-based operation-feel shaping."""

    enabled: bool = True
    softening_distance_m: float = 0.02
    free_clearance_ratio: float = 2.0
    retreat_ramp_duration_ns: int = 100_000_000

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("operation_feel enabled must be a boolean")
        softening = _positive_finite(self.softening_distance_m)
        if softening is None:
            raise ValueError(
                "operation_feel softening_distance_m must be finite and positive"
            )
        ratio = _finite(self.free_clearance_ratio)
        if ratio is None or ratio <= 1.0:
            raise ValueError(
                "operation_feel free_clearance_ratio must be finite and above 1"
            )
        if (
            isinstance(self.retreat_ramp_duration_ns, bool)
            or type(self.retreat_ramp_duration_ns) is not int
            or self.retreat_ramp_duration_ns <= 0
        ):
            raise ValueError(
                "operation_feel retreat_ramp_duration_ns must be a positive integer"
            )
        object.__setattr__(self, "softening_distance_m", softening)
        object.__setattr__(self, "free_clearance_ratio", ratio)

    @classmethod
    def from_mapping(cls, value: Any) -> OperationFeelConfig:
        if value is None:
            value = {}
        if not isinstance(value, Mapping):
            raise TypeError("operation_feel must be a mapping")
        allowed = {
            "enabled",
            "softening_distance_m",
            "free_clearance_ratio",
            "retreat_ramp_duration_ns",
        }
        if unknown := set(value) - allowed:
            raise ValueError(f"Unknown operation_feel keys: {sorted(unknown)}")
        return cls(**dict(value))

    def evidence(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "softening_distance_m": self.softening_distance_m,
            "free_clearance_ratio": self.free_clearance_ratio,
            "retreat_ramp_duration_ns": self.retreat_ramp_duration_ns,
        }


@dataclass(frozen=True)
class OperationFeelShape:
    target: Pose
    scale: float
    evidence: dict[str, Any] | None


@dataclass
class _ArmBoundaryState:
    active: bool = False
    contacted: bool = False
    operational: bool = False
    direction: np.ndarray | None = None
    direction_source: str = ""
    distance_m: float = 0.0
    generation: int = 0
    constraint_generation: int = 0
    source_command_id: int | None = None
    source_outcome: str = ""
    source_reason: str = ""
    constraint_reason: str = ""
    clearance_m: float | None = None
    collision_margin_m: float | None = None
    scaling_fraction: float | None = None
    acceptance_kind: str = ""
    collision_pair: dict[str, Any] | None = None
    workspace_minimum: tuple[float, float, float] | None = None
    workspace_maximum: tuple[float, float, float] | None = None
    workspace_generation: int | None = None
    retreat_started_ns: int | None = None


@dataclass(frozen=True)
class _WorkspaceMeasure:
    inside: bool
    distance_m: float
    outside_m: float
    normal: np.ndarray
    axis: str
    limit: str
    limit_value: float


class OperationFeelShaper:
    """Shape per-arm fused targets from previously returned backend evidence."""

    def __init__(self, config: OperationFeelConfig | None = None) -> None:
        self.config = OperationFeelConfig() if config is None else config
        self._states: dict[str, _ArmBoundaryState] = {}

    @staticmethod
    def _translation(reference: Pose, target: Pose) -> np.ndarray:
        return np.asarray(target.position, dtype=float) - np.asarray(
            reference.position, dtype=float
        )

    @staticmethod
    def _projection(
        translation: np.ndarray, direction: np.ndarray | None
    ) -> float | None:
        if direction is None:
            return None
        return float(np.dot(translation, direction))

    @staticmethod
    def _classify_motion(
        translation: np.ndarray,
        translation_norm: float,
        direction: np.ndarray | None,
    ) -> tuple[str, float | None]:
        projection = OperationFeelShaper._projection(translation, direction)
        if direction is None:
            return "unknown_boundary_direction", projection
        if projection is not None and projection > _PROJECTION_EPSILON_M:
            return "inward_like", projection
        if projection is not None and projection < -_PROJECTION_EPSILON_M:
            return "retreat", projection
        if translation_norm > _PROJECTION_EPSILON_M:
            return "lateral_unresolved", projection
        return "rotational_unresolved", projection

    @staticmethod
    def _reset_history(state: _ArmBoundaryState) -> None:
        state.active = False
        state.contacted = False
        state.operational = False
        state.direction = None
        state.direction_source = ""
        state.distance_m = 0.0
        state.constraint_reason = ""
        state.constraint_generation = 0
        state.source_command_id = None
        state.source_outcome = ""
        state.source_reason = ""
        state.scaling_fraction = None
        state.acceptance_kind = ""
        state.collision_pair = None
        state.retreat_started_ns = None

    def _retreat_response(
        self,
        state: _ArmBoundaryState,
        time_ns: int,
        period_ns: int,
    ) -> tuple[float, dict[str, Any]]:
        if isinstance(time_ns, bool) or type(time_ns) is not int:
            raise TypeError("operation_feel time_ns must be an integer")
        if isinstance(period_ns, bool) or type(period_ns) is not int or period_ns < 0:
            raise TypeError("operation_feel period_ns must be a nonnegative integer")
        if state.retreat_started_ns is None or time_ns < state.retreat_started_ns:
            state.retreat_started_ns = time_ns
        elapsed_ns = time_ns - state.retreat_started_ns + period_ns
        fraction = elapsed_ns / self.config.retreat_ramp_duration_ns
        scale = _smoothstep(fraction)
        return scale, {
            "state": "ramping" if scale < 1.0 else "complete",
            "scale": scale,
            "started_ns": state.retreat_started_ns,
            "elapsed_ns": elapsed_ns,
            "duration_ns": self.config.retreat_ramp_duration_ns,
        }

    def _clearance_ratio(self, state: _ArmBoundaryState) -> float | None:
        if state.clearance_m is None or state.collision_margin_m is None:
            return None
        if state.collision_margin_m <= 0.0:
            return None
        return state.clearance_m / state.collision_margin_m

    def _history_response(self, state: _ArmBoundaryState) -> tuple[float, str]:
        responses: list[tuple[float, str]] = []
        if state.contacted:
            fraction = state.distance_m / self.config.softening_distance_m
            responses.append((_smoothstep(fraction), "retreat_distance_scalar"))
        ratio = self._clearance_ratio(state)
        if ratio is not None:
            normalized = (ratio - 1.0) / (self.config.free_clearance_ratio - 1.0)
            responses.append((_smoothstep(normalized), "certified_clearance_scalar"))
        if not responses:
            return 0.0, "conservative_unknown_clearance"
        response, basis = min(responses, key=lambda item: item[0])
        if len(responses) > 1:
            basis = "min_retreat_distance_and_certified_clearance"
        return response, basis

    @staticmethod
    def _workspace_measure(
        reference: Pose, state: _ArmBoundaryState
    ) -> _WorkspaceMeasure | None:
        minimum = state.workspace_minimum
        maximum = state.workspace_maximum
        if minimum is None or maximum is None:
            return None
        best: _WorkspaceMeasure | None = None
        for index, axis in enumerate(("x", "y", "z")):
            value = float(reference.position[index])
            lower = float(minimum[index])
            upper = float(maximum[index])
            normal = np.zeros(3, dtype=float)
            if value < lower or value > upper:
                if value < lower:
                    outside = lower - value
                    normal[index] = -1.0
                    limit = "minimum"
                    limit_value = lower
                else:
                    outside = value - upper
                    normal[index] = 1.0
                    limit = "maximum"
                    limit_value = upper
                candidate = _WorkspaceMeasure(
                    False, 0.0, outside, normal, axis, limit, limit_value
                )
                if best is None or best.inside or outside < best.outside_m:
                    best = candidate
                continue
            lower_distance = value - lower
            upper_distance = upper - value
            if lower_distance <= upper_distance:
                distance = lower_distance
                normal[index] = -1.0
                limit = "minimum"
                limit_value = lower
            else:
                distance = upper_distance
                normal[index] = 1.0
                limit = "maximum"
                limit_value = upper
            candidate = _WorkspaceMeasure(
                True, distance, 0.0, normal, axis, limit, limit_value
            )
            if best is None or (best.inside and distance < best.distance_m):
                best = candidate
        return best

    def _workspace_response(self, measure: _WorkspaceMeasure) -> float:
        fraction = measure.distance_m / self.config.softening_distance_m
        return _smoothstep(fraction)

    def shape(
        self,
        arm: str,
        reference: Pose | None,
        target: Pose,
        *,
        time_ns: int,
        period_ns: int,
    ) -> OperationFeelShape:
        """Attenuate one candidate without ever expanding its displacement."""
        if (
            not self.config.enabled
            or reference is None
            or not isinstance(reference, Pose)
        ):
            return OperationFeelShape(target, 1.0, None)
        state = self._states.get(arm)
        if state is None:
            return OperationFeelShape(target, 1.0, None)

        translation = self._translation(reference, target)
        translation_norm = float(np.linalg.norm(translation))
        rotation_norm = _rotation_delta(reference, target)
        if translation_norm <= _PROJECTION_EPSILON_M and rotation_norm <= 1e-12:
            return OperationFeelShape(target, 1.0, None)

        channels: list[dict[str, Any]] = []
        if state.active:
            response, basis = self._history_response(state)
            motion_class, projection = self._classify_motion(
                translation, translation_norm, state.direction
            )
            retreat_ramp = None
            if motion_class == "retreat":
                scale, retreat_ramp = self._retreat_response(state, time_ns, period_ns)
            else:
                state.retreat_started_ns = None
                scale = _clamp01(response)
            channels.append(
                {
                    "kind": "backend_boundary_history",
                    "scale": scale,
                    "motion_class": motion_class,
                    "projection_m": projection,
                    "response_basis": basis,
                    "response": response,
                    "retreat_ramp": retreat_ramp,
                }
            )

        workspace = self._workspace_measure(reference, state)
        if workspace is not None:
            workspace_response = self._workspace_response(workspace)
            workspace_active = (
                not workspace.inside
                or workspace.distance_m < self.config.softening_distance_m
            )
            if workspace_active:
                motion_class, projection = self._classify_motion(
                    translation, translation_norm, workspace.normal
                )
                scale = (
                    1.0 if motion_class == "retreat" else _clamp01(workspace_response)
                )
                channels.append(
                    {
                        "kind": "workspace_bounds",
                        "scale": scale,
                        "motion_class": motion_class,
                        "projection_m": projection,
                        "response_basis": "axis_aligned_tcp_bounds",
                        "response": workspace_response,
                        "measure": workspace,
                    }
                )

        if not channels:
            return OperationFeelShape(target, 1.0, None)

        scale = _clamp01(min(channel["scale"] for channel in channels))
        dominant = min(channels, key=lambda channel: channel["scale"])
        shaped = _interpolate_pose(reference, target, scale)
        ratio = self._clearance_ratio(state)
        is_workspace = dominant["kind"] == "workspace_bounds"
        constraint_reason = (
            "tcp_workspace_bounds" if is_workspace else state.constraint_reason
        )
        history_constraint = {
            "active": state.active,
            "contacted": state.contacted,
            "operational": state.operational,
            "reason": state.constraint_reason,
            "evidence_generation": state.generation,
            "constraint_generation": state.constraint_generation,
            "source_command_id": state.source_command_id,
            "source_outcome": state.source_outcome,
            "source_reason": state.source_reason,
            "estimated_retreat_distance_m": state.distance_m
            if state.contacted
            else None,
            "clearance_m": state.clearance_m,
            "collision_margin_m": state.collision_margin_m,
            "clearance_ratio": ratio,
            "motion_scaling_fraction": state.scaling_fraction,
            "acceptance_kind": state.acceptance_kind or None,
            "collision_pair": state.collision_pair,
            "direction": [float(v) for v in state.direction]
            if state.direction is not None
            else None,
        }
        workspace_constraint = None
        if workspace is not None:
            workspace_constraint = {
                "inside": workspace.inside,
                "distance_m": workspace.distance_m,
                "outside_m": workspace.outside_m,
                "axis": workspace.axis,
                "limit": workspace.limit,
                "limit_value": workspace.limit_value,
                "normal": [float(v) for v in workspace.normal],
                "minimum": list(state.workspace_minimum)
                if state.workspace_minimum is not None
                else None,
                "maximum": list(state.workspace_maximum)
                if state.workspace_maximum is not None
                else None,
                "evidence_generation": state.workspace_generation,
            }
        constraint = {
            **history_constraint,
            "kind": dominant["kind"],
            "reason": constraint_reason,
            "dominant": dominant["kind"],
        }
        evidence = {
            "schema_version": 1,
            "implementation": _IMPLEMENTATION,
            "config": self.config.evidence(),
            "reference": _pose_record(reference),
            "input_target": _pose_record(target),
            "shaped_target": _pose_record(shaped),
            "scale": scale,
            "attenuation": 1.0 - scale,
            "motion_class": dominant["motion_class"],
            "response_basis": dominant["response_basis"],
            "retreat_ramp": dominant.get("retreat_ramp"),
            "translation_displacement_m": translation_norm,
            "translation_projection_m": dominant["projection_m"],
            "rotation_delta_rad": rotation_norm,
            "direction_model": (
                "nearest_axis_aligned_tcp_bound_normal"
                if is_workspace
                else "prior_boundary_command_translation"
            ),
            "direction_source": (
                "backend_tcp_bounds_evidence"
                if is_workspace
                else state.direction_source or None
            ),
            "constraint": constraint,
            "constraints": {
                "backend_boundary_history": history_constraint,
                "workspace_bounds": workspace_constraint,
            },
            "channel_scales": {
                channel["kind"]: channel["scale"] for channel in channels
            },
            "limitations": list(_LIMITATIONS),
        }
        return OperationFeelShape(shaped, scale, evidence)

    def observe_result(
        self,
        arm: str,
        *,
        reference: Pose | None,
        input_target: Pose | None,
        accepted_target: Pose | None,
        outcome: str,
        reason: str,
        evidence: Mapping[str, Any],
        command_id: int | None,
    ) -> None:
        """Update the scalar boundary memory from one settled backend command."""
        if not self.config.enabled or reference is None or input_target is None:
            return
        prediction = _prediction_from_evidence(evidence)
        if not prediction:
            return
        state = self._states.setdefault(arm, _ArmBoundaryState())
        state.generation += 1

        batch = _batch_from_prediction(prediction)
        scaling = _scaling_from_prediction(prediction)
        state.clearance_m = _finite(batch.get("minimum_certified_clearance_m"))
        margin = _positive_finite(batch.get("collision_margin_m"))
        if margin is None:
            margin = _positive_finite(batch.get("effective_collision_margin_m"))
        state.collision_margin_m = margin
        scaling_fraction = _finite(scaling.get("fraction"))
        if scaling_fraction is not None:
            state.scaling_fraction = scaling_fraction
        acceptance_kind = _acceptance_kind(prediction)
        if acceptance_kind:
            state.acceptance_kind = acceptance_kind
        collision_pair = _pair_record(batch)
        if collision_pair is not None:
            state.collision_pair = collision_pair
        bounds = _tcp_bounds_record(prediction, arm)
        if bounds is not None:
            state.workspace_minimum, state.workspace_maximum = bounds
            state.workspace_generation = state.generation

        original_reason = scaling.get("original_reason")
        evidence_reason = (
            original_reason
            if isinstance(original_reason, str) and original_reason
            else reason
        )
        boundary_reject = (
            outcome == "rejected" and evidence_reason in RETRIABLE_REJECTION_REASONS
        )
        boundary_scaled = (
            scaling_fraction is not None
            and scaling_fraction < 1.0 - _PROJECTION_EPSILON_M
        )
        escape = acceptance_kind == "escape_non_worsening"
        boundary_event = boundary_reject or boundary_scaled or escape

        translation = self._translation(reference, input_target)
        translation_norm = float(np.linalg.norm(translation))
        projection = self._projection(translation, state.direction)
        retreating = projection is not None and projection < -_PROJECTION_EPSILON_M

        if boundary_event:
            state.active = True
            state.contacted = True
            state.operational = evidence_reason in _OPERATIONAL_REASONS
            state.constraint_reason = evidence_reason or "boundary_certificate"
            state.constraint_generation = state.generation
            state.source_command_id = command_id
            state.source_outcome = outcome
            state.source_reason = reason
            if translation_norm > _PROJECTION_EPSILON_M:
                unit = translation / translation_norm
                if escape and state.direction is None:
                    state.direction = -unit
                    state.direction_source = "escape_translation_negated"
                    retreating = True
                elif not (escape and retreating):
                    state.direction = unit
                    state.direction_source = "boundary_command_translation"
            if not (escape and retreating):
                state.distance_m = 0.0
        else:
            ratio = self._clearance_ratio(state)
            low_clearance = (
                ratio is not None and ratio < self.config.free_clearance_ratio
            )
            high_clearance = (
                ratio is not None and ratio >= self.config.free_clearance_ratio
            )
            if low_clearance:
                state.active = True
                if not state.contacted:
                    state.constraint_generation = state.generation
                    state.source_command_id = command_id
                    state.source_outcome = outcome
                    state.source_reason = reason
                if not state.constraint_reason:
                    state.constraint_reason = "certified_clearance_margin"
                if state.direction is None and translation_norm > _PROJECTION_EPSILON_M:
                    state.direction = translation / translation_norm
                    state.direction_source = "clearance_command_translation"
            elif high_clearance and not state.operational:
                self._reset_history(state)

        if (
            outcome == "accepted"
            and accepted_target is not None
            and state.active
            and state.contacted
            and state.direction is not None
        ):
            movement = self._translation(reference, accepted_target)
            projection_m = float(np.dot(movement, state.direction))
            if projection_m < -_PROJECTION_EPSILON_M:
                state.distance_m = min(
                    self.config.softening_distance_m,
                    state.distance_m - projection_m,
                )
            elif projection_m > _PROJECTION_EPSILON_M:
                state.distance_m = max(0.0, state.distance_m - projection_m)

        if state.active and state.contacted:
            ratio = self._clearance_ratio(state)
            collision_still_close = (
                ratio is not None and ratio < self.config.free_clearance_ratio
            )
            if (
                state.distance_m + _PROJECTION_EPSILON_M
                >= self.config.softening_distance_m
                and not collision_still_close
            ):
                self._reset_history(state)
