"""Adapter boundary for geometry-owned batch xArm target inspection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import importlib
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..contracts import ArmCommand, ArmCommandResult, Pose
from .batch import rejected_arm_result

# Rejection reasons caused by the swept-path clearance, where executing a
# shorter prefix of the same motion can still certify. Configuration, inverse
# kinematics, or geometry-contract failures are never scaled: shortening the
# motion does not repair them.
_SCALABLE_REASONS = frozenset(
    {
        "path_clearance_violation",
        "sweep_uncertainty_unresolved",
        "configuration_check_budget_exhausted",
    }
)
# Bisection iterations for the largest certifiable motion fraction. Five
# iterations resolve the fraction to 1/32 of the commanded displacement; every
# candidate is verified by a full certification, so correctness never depends
# on the search, only the fraction's optimality does.
_SCALING_ITERATIONS = 5


def _current_tcp_pose(mirror, arm_id: str) -> Pose:
    """Read one arm's TCP pose straight from the synchronized mirror state."""
    arm = mirror.arms[arm_id]
    position = mirror.data.site_xpos[arm.tcp]
    rotation = Rotation.from_matrix(mirror.data.site_xmat[arm.tcp].reshape(3, 3))
    px, py, pz = (float(v) for v in position)
    qx, qy, qz, qw = (float(v) for v in rotation.as_quat())
    return Pose((px, py, pz), (qx, qy, qz, qw))


def _scaled_pose(origin: Pose, target: Pose, fraction: float) -> Pose:
    """Interpolate between two TCP poses in Cartesian space and rotation."""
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


@dataclass
class XArmMirrorView:
    """Structural mirror facade exposed by the live MuJoCo backend."""

    model: Any
    data: Any
    arms: Any
    grippers: Any
    scratch: Any = None
    _safety_geometry: Any = None

    @property
    def _ik(self):
        """Expose the scratch layout used by the geometry-owned mirror implementation."""
        return self.scratch


@dataclass(frozen=True)
class XArmBatchPreparation:
    """Validated geometry output used before any xArm write."""

    write_authorized: bool
    reason: str
    evidence: dict[str, Any]
    joints: dict[str, tuple[float, ...]]
    rejections: tuple[ArmCommandResult, ...]
    executed_targets: Mapping[str, Any] | None = None


def gripper_motion_model(safety_config) -> str:
    """Read the geometry-owned hand-motion model without depending on its class."""
    if isinstance(safety_config, Mapping):
        value = safety_config.get("gripper_motion_model")
    else:
        value = getattr(safety_config, "gripper_motion_model", None)
    return value if isinstance(value, str) else "unknown"


def resolve_batch_inspector(explicit=None):
    """Resolve the geometry-owned inspector without hiding its absence."""
    if explicit is not None:
        if not callable(explicit):
            raise TypeError("batch_inspector must be callable")
        return explicit
    try:
        from . import xarm_model
    except ImportError:
        return None
    inspector = getattr(xarm_model, "inspect_xarm_batch", None)
    return inspector if callable(inspector) else None


def prepare_batch_geometry(mirror, inspector) -> None:
    """Precompute geometry for the built-in inspector before enabling motion."""
    if inspector is None:
        return
    from . import xarm_model

    if inspector is getattr(xarm_model, "inspect_xarm_batch", None):
        xarm_model.prepare_safety_geometry(mirror)


def _field(container: Any, name: str, default: Any = None) -> Any:
    if isinstance(container, dict):
        return container.get(name, default)
    return getattr(container, name, default)


def _failure(
    commands: tuple[ArmCommand, ...],
    reason: str,
    evidence: dict[str, Any],
) -> XArmBatchPreparation:
    return XArmBatchPreparation(
        False,
        reason,
        evidence,
        {},
        tuple(
            rejected_arm_result(command, reason, evidence=evidence)
            for command in commands
        ),
    )


def prepare_xarm_batch(
    commands: tuple[ArmCommand, ...],
    mirror,
    inspector,
    safety_config,
) -> XArmBatchPreparation:
    """Invoke the geometry inspector once and validate its complete contract."""
    base_evidence: dict[str, Any] = {
        "implementation": "shared_xarm_batch_geometry",
        "inspected_targets": [command.target_id for command in commands],
    }
    if inspector is None:
        return _failure(
            commands,
            "batch_geometry_unavailable",
            {
                **base_evidence,
                "detail": "backends.xarm_model.inspect_xarm_batch missing",
            },
        )
    if safety_config is None:
        return _failure(
            commands,
            "batch_safety_unavailable",
            {**base_evidence, "detail": "body.safety is missing"},
        )
    try:
        body_safety = importlib.import_module("body_integration_toolkit.body_safety")
    except ImportError:
        safety_type = None
    else:
        safety_type = getattr(body_safety, "XArmSafetyConfig", None)
    production_inspector = resolve_batch_inspector()
    if (
        safety_type is not None
        and inspector is production_inspector
        and not isinstance(safety_config, safety_type)
    ):
        return _failure(
            commands,
            "batch_safety_invalid",
            {
                **base_evidence,
                "detail": "batch safety config is not an XArmSafetyConfig",
            },
        )
    targets = {command.target_id: command.target for command in commands}
    try:
        raw = inspector(mirror, targets, safety_config)
    except Exception as exc:  # noqa: BLE001 - geometry failure must fail closed.
        return _failure(
            commands,
            "batch_geometry_error",
            {
                **base_evidence,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            },
        )

    scaling: dict[str, Any] | None = None
    if _field(raw, "reason", "") in _SCALABLE_REASONS:
        # The full motion failed its clearance certificate. Execute the largest
        # certifiable prefix instead of discarding the whole command: every
        # candidate fraction is verified by a complete inspection, so the
        # executed motion is always certified, never approximate.
        currents = {arm_id: _current_tcp_pose(mirror, arm_id) for arm_id in targets}
        original_evidence = dict(_field(raw, "evidence", {}) or {})
        original_reason = _field(raw, "reason", "")
        low, high = 0.0, 1.0
        fraction = 0.0
        scaled_raw = None
        for _ in range(_SCALING_ITERATIONS):
            mid = 0.5 * (low + high)
            scaled_targets = {
                arm_id: _scaled_pose(currents[arm_id], targets[arm_id], mid)
                for arm_id in targets
            }
            try:
                candidate = inspector(mirror, scaled_targets, safety_config)
            except Exception:  # noqa: BLE001 - an erroring candidate fails closed.
                high = mid
                continue
            candidate_clear = _field(candidate, "status") == "clear" and not (
                _field(candidate, "reason", "") or ""
            )
            if candidate_clear:
                arms = _field(candidate, "arms") or {}
                candidate_clear = not any(
                    (_field(entry, "reason", "") or "") for entry in arms.values()
                )
            if candidate_clear:
                fraction = mid
                scaled_raw = candidate
                low = mid
            else:
                high = mid
        scaling = {
            "original_reason": original_reason,
            "original_evidence": original_evidence,
            "fraction": fraction,
            "iterations": _SCALING_ITERATIONS,
            "search": "bisection_tcp_interpolation",
        }
        if scaled_raw is not None:
            raw = scaled_raw

    try:
        status = _field(raw, "status")
        batch_reason = _field(raw, "reason", "") or ""
        batch_evidence = dict(_field(raw, "evidence", {}) or {})
        arms = _field(raw, "arms")
        if not isinstance(status, str) or not status:
            raise ValueError("batch status missing")
        if not isinstance(arms, Mapping) or set(arms) != set(targets):
            raise ValueError("batch arm coverage mismatch")
        reasons: dict[str, str] = {}
        arm_evidence = {}
        joints = {}
        for arm_id in targets:
            entry = arms[arm_id]
            reason = _field(entry, "reason", "") or ""
            evidence = dict(_field(entry, "evidence", {}) or {})
            values = tuple(
                float(v) for v in (_field(entry, "joint_positions", ()) or ())
            )
            if not isinstance(reason, str) or not isinstance(batch_reason, str):
                raise ValueError("invalid batch inspection reason")
            reasons[arm_id] = reason
            arm_evidence[arm_id] = evidence
            joints[arm_id] = values
    except (TypeError, ValueError) as exc:
        return _failure(
            commands,
            "batch_geometry_invalid",
            {
                **base_evidence,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            },
        )

    evidence = {
        **base_evidence,
        "batch": batch_evidence,
        "batch_status": status,
        "arms": arm_evidence,
    }
    if scaling is not None:
        evidence["motion_scaling"] = scaling
    clear = status == "clear" and not batch_reason and not any(reasons.values())
    if clear:
        for arm_id, values in joints.items():
            if len(values) != 7 or not np.all(np.isfinite(values)):
                return _failure(
                    commands,
                    "batch_geometry_invalid",
                    {
                        **evidence,
                        "error": {
                            "type": "ValueError",
                            "message": f"{arm_id}: clear batch needs seven finite joints",
                        },
                    },
                )
        executed = None
        if scaling is not None:
            scaling_fraction = float(scaling["fraction"])
            executed = {
                arm_id: _scaled_pose(
                    currents[arm_id], targets[arm_id], scaling_fraction
                )
                for arm_id in targets
            }
        return XArmBatchPreparation(True, "", evidence, joints, (), executed)

    reason = batch_reason or ("" if status == "clear" else status) or "batch_rejected"
    rejections = []
    for command in commands:
        arm_reason = reasons[command.target_id] or reason
        rejections.append(
            rejected_arm_result(
                command,
                arm_reason,
                evidence={
                    "collision_guard": {
                        "decision": "reject",
                        "prediction": evidence,
                    }
                },
            )
        )
    return XArmBatchPreparation(False, reason, evidence, {}, tuple(rejections))
