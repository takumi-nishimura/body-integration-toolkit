"""Shared safety configuration and batch-inspection result types.

The configuration is deliberately independent of a runtime backend. TCP bounds are
expressed in the body root frame in metres. Geometry inspection certifies a
linear joint-space interpolation model with adaptive subdivision; it does not
promise hard realtime behavior.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite


"""Rejection reasons that describe operational boundaries rather than faults.

A rejection carrying one of these reasons means "this motion cannot certify
from the current state" — routine information when operating near a wall, a
workspace edge, or deep geometric uncertainty. Retrying with fresh input is
safe because every candidate is certified independently, so these rejections
must not latch the arm. Any other rejection indicates a fault in the write or
inspection path and still latches.
"""
RETRIABLE_REJECTION_REASONS = frozenset(
    {
        "path_clearance_violation",
        "sweep_uncertainty_unresolved",
        "configuration_check_budget_exhausted",
        "batch_rejected_by_other_arm",
        "batch_not_evaluated_after_bounds_reject",
        "tcp_outside_workspace_bounds",
        "ik_no_convergence",
    }
)


@dataclass(frozen=True)
class AxisAlignedBounds:
    """Inclusive axis-aligned TCP workspace bounds in the body root frame."""

    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]

    def __post_init__(self) -> None:
        minimum = tuple(float(v) for v in self.minimum)
        maximum = tuple(float(v) for v in self.maximum)
        if len(minimum) != 3 or len(maximum) != 3:
            raise ValueError("TCP bounds must contain exactly three values per corner")
        if not all(isfinite(v) for v in (*minimum, *maximum)):
            raise ValueError("TCP bounds must be finite")
        if not all(lo < hi for lo, hi in zip(minimum, maximum, strict=True)):
            raise ValueError("TCP bounds minimum must be below maximum on every axis")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    def contains(self, position: tuple[float, float, float]) -> bool:
        return all(
            lo <= float(v) <= hi
            for v, lo, hi in zip(position, self.minimum, self.maximum, strict=True)
        )

    def violations(
        self, position: tuple[float, float, float]
    ) -> list[dict[str, object]]:
        violations: list[dict[str, object]] = []
        for axis, value, lo, hi in zip(
            ("x", "y", "z"), position, self.minimum, self.maximum, strict=True
        ):
            value = float(value)
            if value < lo:
                violations.append(
                    {
                        "axis": axis,
                        "value": value,
                        "limit": "minimum",
                        "limit_value": lo,
                    }
                )
            elif value > hi:
                violations.append(
                    {
                        "axis": axis,
                        "value": value,
                        "limit": "maximum",
                        "limit_value": hi,
                    }
                )
        return violations

    def evidence(self) -> dict[str, object]:
        return {"minimum": list(self.minimum), "maximum": list(self.maximum)}


@dataclass(frozen=True)
class XArmSafetyConfig:
    """Validated safety settings consumed by ``inspect_xarm_batch``.

    ``gripper_motion_model`` is one of ``fixed_at_snapshot``,
    ``full_travel_envelope``, ``bounded_at_snapshot`` or ``unmodeled``. The first is valid only when the
    caller verifies that no hand motion is in flight; the second uses the pinned
    gripper four-bar travel envelope independently of hand feedback. The bounded
    model is an opt-in free-space simulation candidate with a settling gate and
    a 0.75 mm per-geom displacement allowance. Active open/close transients that
    cannot be validated inside that allowance remain covered by the full travel
    envelope or by hand-command deferral; they are not certified as bounded.
    """

    tcp_bounds_m: Mapping[str, AxisAlignedBounds]
    collision_margin_m: float = 0.02
    initial_sweep_substeps: int = 2
    max_sweep_substeps: int = 32
    max_configuration_checks: int = 256
    max_distance_queries: int = 4000
    gripper_motion_model: str = "fixed_at_snapshot"

    # Bulk travel after a hand step typically takes 1-2 s. Residual motion is
    # tested per geom against the shared operational displacement allowance.
    settle_time_ns: int = 2_000_000_000
    # The 0.75 mm per-geom allowance divided by this 250 ms window gives a
    # 3.0 mm/s surface-speed scale. A user speed cap can only tighten it. The
    # window covers the measured effective servo settling tail; finger drift is
    # checked against the same fixed budget for the entire window.
    bounded_window_ns: int = 250_000_000
    max_finger_surface_speed_m_s: float | None = None

    def __post_init__(self) -> None:
        if type(self.settle_time_ns) is not int or self.settle_time_ns < 0:
            raise ValueError("settle_time_ns must be a nonnegative integer")
        if type(self.bounded_window_ns) is not int or self.bounded_window_ns <= 0:
            raise ValueError("bounded_window_ns must be a positive integer")
        speed = self.max_finger_surface_speed_m_s
        if speed is not None and (
            isinstance(speed, bool) or not isfinite(speed) or speed <= 0
        ):
            raise ValueError("max_finger_surface_speed_m_s must be finite and positive")
        bounds = dict(self.tcp_bounds_m)
        if not bounds or any(not isinstance(k, str) or not k for k in bounds):
            raise ValueError("TCP bounds must be keyed by nonempty arm IDs")
        if any(not isinstance(v, AxisAlignedBounds) for v in bounds.values()):
            raise TypeError("TCP bound values must be AxisAlignedBounds")
        object.__setattr__(self, "tcp_bounds_m", bounds)
        margin = float(self.collision_margin_m)
        if not isfinite(margin) or margin < 0.0:
            raise ValueError("collision_margin_m must be finite and nonnegative")
        object.__setattr__(self, "collision_margin_m", margin)
        for name in (
            "initial_sweep_substeps",
            "max_sweep_substeps",
            "max_configuration_checks",
            "max_distance_queries",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        for name in ("initial_sweep_substeps", "max_sweep_substeps"):
            value = getattr(self, name)
            if value & (value - 1):
                raise ValueError(f"{name} must be a power of two")
        if self.initial_sweep_substeps > self.max_sweep_substeps:
            raise ValueError("initial_sweep_substeps cannot exceed max_sweep_substeps")
        if self.gripper_motion_model not in {
            "fixed_at_snapshot",
            "bounded_at_snapshot",
            "full_travel_envelope",
            "unmodeled",
        }:
            raise ValueError(
                "gripper_motion_model must be fixed_at_snapshot, "
                "bounded_at_snapshot, full_travel_envelope or unmodeled"
            )


@dataclass(frozen=True)
class XArmBatchTargetInspection:
    """Per-requested-arm result in a batch safety inspection."""

    joint_positions: tuple[float, ...] = ()
    reason: str = ""
    evidence: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class XArmBatchInspection:
    """Batch verdict; ``clear`` is the only status that permits dispatch."""

    status: str
    reason: str
    evidence: dict[str, object]
    arms: dict[str, XArmBatchTargetInspection]
