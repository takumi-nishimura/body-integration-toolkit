"""Unit coverage for boundary-conditioned tracking admittance."""

from __future__ import annotations

import numpy as np
import pytest

from body_integration_toolkit.controllers.tracking_admittance import TrackingAdmittance
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.scenario import tracking_settings


def _scaling_evidence(reason: str, fraction: float = 0.5) -> dict:
    return {
        "batch_inspection": {
            "motion_scaling": {
                "original_reason": reason,
                "fraction": fraction,
            }
        }
    }


def test_operational_boundary_scaling_activates_positional_projection():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    measured = Pose((0.5, 0.2, 1.0))
    target = Pose((0.52, 0.2, 1.0))

    inactive = admittance.shape("left_arm", target, measured)
    assert inactive.target == target
    assert inactive.evidence is None

    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
    )
    active = admittance.shape("left_arm", target, measured)

    assert active.evidence is not None
    assert active.evidence["applied"]
    np.testing.assert_allclose(
        active.target.position, (0.51, 0.2, 1.0), rtol=0.0, atol=1e-12
    )
    assert active.target.quaternion_xyzw == target.quaternion_xyzw
    assert active.evidence["position_error_before_m"] == pytest.approx(0.02)
    assert active.evidence["position_error_after_m"] == pytest.approx(0.010)


def test_collision_guard_prediction_scaling_activates_admittance():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence={
            "collision_guard": {
                "prediction": {
                    "motion_scaling": {
                        "original_reason": "ik_no_convergence",
                        "fraction": 0.5,
                    }
                }
            }
        },
        measured_position_error_m=0.012,
    )

    shaped = admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), Pose((0.5, 0.2, 1.0)))

    assert shaped.evidence is not None
    assert shaped.evidence["boundary_reason"] == "ik_no_convergence"


def test_non_operational_scaling_does_not_activate_admittance():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("path_clearance_violation"),
        measured_position_error_m=0.012,
    )

    shaped = admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), Pose((0.5, 0.2, 1.0)))

    assert shaped.evidence is None
    assert shaped.target.position == (0.52, 0.2, 1.0)


def test_exit_hysteresis_requires_consecutive_close_unscaled_results():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    measured = Pose((0.5, 0.2, 1.0))
    target = Pose((0.52, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("tcp_outside_workspace_bounds"),
        measured_position_error_m=0.012,
    )
    for _ in range(2):
        admittance.observe_result(
            "left_arm",
            outcome="accepted",
            reason="",
            evidence={},
            measured_position_error_m=0.003,
        )
    assert admittance.shape("left_arm", target, measured).evidence is not None

    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence={},
        measured_position_error_m=0.003,
    )

    assert admittance.shape("left_arm", target, measured).evidence is None


def test_boundary_evidence_restarts_exit_hysteresis():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    measured = Pose((0.5, 0.2, 1.0))
    target = Pose((0.52, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
    )
    for _ in range(2):
        admittance.observe_result(
            "left_arm",
            outcome="accepted",
            reason="",
            evidence={},
            measured_position_error_m=0.003,
        )

    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
    )
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence={},
        measured_position_error_m=0.003,
    )
    assert admittance.shape("left_arm", target, measured).evidence is not None

    for _ in range(2):
        admittance.observe_result(
            "left_arm",
            outcome="accepted",
            reason="",
            evidence={},
            measured_position_error_m=0.003,
        )
    assert admittance.shape("left_arm", target, measured).evidence is None


def test_tracking_admittance_defaults_are_derived_below_the_hard_fault_limit():
    settings = tracking_settings({"period_ns": 10_000_000, "tracking": {}})

    assert settings["max_position_error_m"] == pytest.approx(0.030)
    assert settings["admittance_position_error_m"] == pytest.approx(0.015)
    assert settings["admittance_exit_position_error_m"] == pytest.approx(0.005)


@pytest.mark.parametrize(
    "tracking",
    [
        {"admittance_position_error_m": 0.030},
        {
            "admittance_position_error_m": 0.010,
            "admittance_exit_position_error_m": 0.010,
        },
    ],
)
def test_tracking_admittance_settings_reject_non_hierarchical_limits(tracking):
    with pytest.raises(ValueError, match="admittance"):
        tracking_settings({"period_ns": 10_000_000, "tracking": tracking})


def test_non_worsening_workspace_escape_activates_admittance():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    evidence = {
        "batch_inspection": {
            "arms": {
                "left_arm": {
                    "tcp_bounds": {
                        "inside": False,
                        "workspace_escape": {"allowed": True},
                    }
                }
            }
        }
    }
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=evidence,
        measured_position_error_m=0.012,
    )

    shaped = admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), Pose((0.5, 0.2, 1.0)))

    assert shaped.evidence is not None
    assert shaped.evidence["boundary_reason"] == "tcp_outside_workspace_bounds"


def test_clamped_motion_without_measured_progress_times_out():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
        progress_timeout_ticks=3,
    )
    measured = Pose((0.5, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("tcp_outside_workspace_bounds"),
        measured_position_error_m=0.012,
    )
    shaped = admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), measured)
    assert shaped.evidence is not None and shaped.evidence["applied"]

    assert not admittance.observe_measurement("left_arm", measured)
    assert not admittance.observe_measurement("left_arm", measured)
    assert admittance.observe_measurement("left_arm", measured)

    evidence = admittance.progress_evidence("left_arm")
    assert evidence is not None
    assert evidence["progress_timeout"]
    assert evidence["no_progress_ticks"] == 3


def test_repeated_boundary_evidence_does_not_reset_progress_timeout():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
        progress_timeout_ticks=3,
    )
    measured = Pose((0.5, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("tcp_outside_workspace_bounds"),
        measured_position_error_m=0.012,
    )
    shaped = admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), measured)
    assert shaped.evidence is not None and shaped.evidence["progress_monitoring"]
    assert not admittance.observe_measurement("left_arm", measured)
    assert not admittance.observe_measurement("left_arm", measured)

    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence={
            "batch_inspection": {
                "arms": {
                    "left_arm": {
                        "tcp_bounds": {
                            "inside": False,
                            "workspace_escape": {"allowed": True},
                        }
                    }
                }
            }
        },
        measured_position_error_m=0.012,
    )

    assert admittance.observe_measurement("left_arm", measured)


def test_measured_progress_toward_the_clamped_target_resets_timeout():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
        progress_timeout_ticks=3,
    )
    initial = Pose((0.5, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
    )
    admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), initial)

    assert not admittance.observe_measurement("left_arm", initial)
    moved = Pose((0.50002, 0.2, 1.0))
    assert not admittance.observe_measurement("left_arm", moved)
    assert not admittance.observe_measurement("left_arm", moved)
    assert not admittance.observe_measurement("left_arm", moved)
    assert admittance.progress_evidence("left_arm") is None


def test_lateral_boundary_motion_does_not_replace_the_outward_boundary_direction():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    reference = Pose((0.5, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
        reference=reference,
        input_target=Pose((0.51, 0.2, 1.0)),
    )
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
        reference=reference,
        input_target=Pose((0.5, 0.21, 1.0)),
    )

    retreat = admittance.shape(
        "left_arm",
        Pose((0.48, 0.2, 1.0)),
        reference,
        reference=reference,
    )

    assert retreat.evidence is not None
    assert retreat.evidence["boundary_direction"] == [1.0, 0.0, 0.0]
    assert retreat.evidence["progress_monitoring"]


def test_progress_monitor_applies_to_retreat_not_outward_boundary_pressure():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
        progress_timeout_ticks=3,
    )
    reference = Pose((0.5, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
        reference=reference,
        input_target=Pose((0.51, 0.2, 1.0)),
    )

    outward = admittance.shape(
        "left_arm",
        Pose((0.52, 0.2, 1.0)),
        reference,
        reference=reference,
    )
    assert outward.evidence is not None
    assert outward.evidence["applied"]
    assert not outward.evidence["progress_monitoring"]

    retreat = admittance.shape(
        "left_arm",
        Pose((0.48, 0.2, 1.0)),
        reference,
        reference=reference,
    )
    assert retreat.evidence is not None
    assert retreat.evidence["applied"]
    assert retreat.evidence["progress_monitoring"]


def test_lagging_measured_sphere_does_not_turn_outward_input_into_retreat_monitoring():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    reference = Pose((0.512, 0.2, 1.0))
    measured = Pose((0.500, 0.2, 1.0))
    outward_input = Pose((0.516, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
        reference=reference,
        input_target=outward_input,
    )

    shaped = admittance.shape("left_arm", outward_input, measured, reference=reference)

    assert shaped.evidence is not None
    assert shaped.evidence["applied"]
    assert shaped.target.position[0] < reference.position[0]
    assert not shaped.evidence["progress_monitoring"]


def test_unclamped_retreat_input_is_progress_monitored():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    reference = Pose((0.512, 0.2, 1.0))
    measured = Pose((0.510, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
        reference=reference,
        input_target=Pose((0.516, 0.2, 1.0)),
    )

    retreat_input = Pose((0.508, 0.2, 1.0))
    shaped = admittance.shape("left_arm", retreat_input, measured, reference=reference)

    assert shaped.evidence is not None
    assert not shaped.evidence["applied"]
    assert shaped.target == retreat_input
    assert shaped.evidence["progress_monitoring"]


def test_outstanding_retreat_command_remains_progress_monitored_after_input_stops():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    original_reference = Pose((0.512, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
        reference=original_reference,
        input_target=Pose((0.516, 0.2, 1.0)),
    )

    accepted_retreat = Pose((0.508, 0.2, 1.0))
    lagging_measured = Pose((0.510, 0.2, 1.0))
    shaped = admittance.shape(
        "left_arm", accepted_retreat, lagging_measured, reference=accepted_retreat
    )

    assert shaped.evidence is not None
    assert not shaped.evidence["applied"]
    assert shaped.target == accepted_retreat
    assert shaped.evidence["progress_monitoring"]


def test_collision_only_scaling_does_not_block_operational_exit_hysteresis():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("tcp_outside_workspace_bounds"),
        measured_position_error_m=0.012,
    )
    for _ in range(3):
        admittance.observe_result(
            "left_arm",
            outcome="accepted",
            reason="",
            evidence=_scaling_evidence("path_clearance_violation", fraction=0.4),
            measured_position_error_m=0.003,
        )

    shaped = admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), Pose((0.5, 0.2, 1.0)))
    assert shaped.evidence is None


def test_retreat_input_does_not_require_progress_after_the_target_is_reached():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    reference = Pose((0.512, 0.2, 1.0))
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("ik_no_convergence"),
        measured_position_error_m=0.012,
        reference=reference,
        input_target=Pose((0.516, 0.2, 1.0)),
    )

    retreat_input = Pose((0.508, 0.2, 1.0))
    already_reached = Pose((0.507, 0.2, 1.0))
    shaped = admittance.shape(
        "left_arm", retreat_input, already_reached, reference=reference
    )

    assert shaped.evidence is not None
    assert not shaped.evidence["progress_monitoring"]


def test_unattributed_scaling_conservatively_blocks_operational_exit_hysteresis():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_scaling_evidence("tcp_outside_workspace_bounds"),
        measured_position_error_m=0.012,
    )
    unattributed = {
        "batch_inspection": {"motion_scaling": {"fraction": 0.4}},
    }
    for _ in range(3):
        admittance.observe_result(
            "left_arm",
            outcome="accepted",
            reason="",
            evidence=unattributed,
            measured_position_error_m=0.003,
        )

    shaped = admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), Pose((0.5, 0.2, 1.0)))
    assert shaped.evidence is not None


def test_workspace_escape_uses_current_violation_not_retreat_input_as_boundary_direction():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    reference = Pose((0.615, 0.2, 1.0))
    retreat_input = Pose((0.599, 0.2, 1.0))
    evidence = {
        "batch_inspection": {
            "arms": {
                "left_arm": {
                    "tcp_bounds": {
                        "inside": True,
                        "violations": [],
                        "current_violations": [{"axis": "x", "limit": "maximum"}],
                        "workspace_escape": {"allowed": True},
                    }
                }
            }
        }
    }
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=evidence,
        measured_position_error_m=0.012,
        reference=reference,
        input_target=retreat_input,
    )

    shaped = admittance.shape(
        "left_arm", retreat_input, Pose((0.610, 0.2, 1.0)), reference=reference
    )

    assert shaped.evidence is not None
    assert shaped.evidence["boundary_direction"] == [1.0, 0.0, 0.0]
    assert shaped.evidence["progress_monitoring"]


def test_attributed_operational_scaling_activates_only_the_causal_arm():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    evidence = {
        "batch_inspection": {
            "motion_scaling": {
                "original_reason": "ik_no_convergence",
                "original_evidence": {"failed_arms": ["left_arm"]},
                "fraction": 0.5,
            }
        }
    }
    for arm in ("left_arm", "right_arm"):
        admittance.observe_result(
            arm,
            outcome="accepted",
            reason="",
            evidence=evidence,
            measured_position_error_m=0.012,
        )

    left = admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), Pose((0.5, 0.2, 1.0)))
    right = admittance.shape(
        "right_arm", Pose((0.52, -0.2, 1.0)), Pose((0.5, -0.2, 1.0))
    )

    assert left.evidence is not None
    assert right.evidence is None


def test_corner_violation_monitors_retreat_on_any_improving_axis():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
        progress_timeout_ticks=3,
    )
    reference = Pose((1.1, 1.1, 0.5))
    retreat_input = Pose((1.1, 1.0, 0.5))
    evidence = {
        "batch_inspection": {
            "arms": {
                "left_arm": {
                    "tcp_bounds": {
                        "inside": False,
                        "violations": [
                            {"axis": "x", "limit": "maximum"},
                            {"axis": "y", "limit": "maximum"},
                        ],
                        "current_violations": [
                            {"axis": "x", "limit": "maximum"},
                            {"axis": "y", "limit": "maximum"},
                        ],
                        "workspace_escape": {"allowed": True},
                    }
                }
            }
        }
    }
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=evidence,
        measured_position_error_m=0.012,
        reference=reference,
        input_target=retreat_input,
    )

    measured = Pose((1.095, 1.095, 0.5))
    shaped = admittance.shape("left_arm", retreat_input, measured, reference=reference)

    assert shaped.evidence is not None
    assert shaped.evidence["progress_monitoring"]
    assert not admittance.observe_measurement("left_arm", measured)
    assert not admittance.observe_measurement("left_arm", measured)
    assert admittance.observe_measurement("left_arm", measured)


def test_unattributed_scaling_does_not_newly_activate_boundary_admittance():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence={"batch_inspection": {"motion_scaling": {"fraction": 0.4}}},
        measured_position_error_m=0.012,
    )

    shaped = admittance.shape("left_arm", Pose((0.52, 0.2, 1.0)), Pose((0.5, 0.2, 1.0)))
    assert shaped.evidence is None


def test_corner_mixed_inward_outward_input_is_not_retreat_monitoring():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
        progress_timeout_ticks=3,
    )
    reference = Pose((1.1, 1.1, 0.5))
    mixed_input = Pose((0.95, 1.11, 0.5))
    evidence = {
        "batch_inspection": {
            "arms": {
                "left_arm": {
                    "tcp_bounds": {
                        "inside": False,
                        "violations": [
                            {"axis": "x", "limit": "maximum"},
                            {"axis": "y", "limit": "maximum"},
                        ],
                        "current_violations": [
                            {"axis": "x", "limit": "maximum"},
                            {"axis": "y", "limit": "maximum"},
                        ],
                        "workspace_escape": {"allowed": True},
                    }
                }
            }
        }
    }
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=evidence,
        measured_position_error_m=0.012,
        reference=reference,
        input_target=mixed_input,
    )

    measured = Pose((1.095, 1.095, 0.5))
    shaped = admittance.shape("left_arm", mixed_input, measured, reference=reference)

    assert shaped.evidence is not None
    assert not shaped.evidence["progress_monitoring"]
    assert not admittance.observe_measurement("left_arm", measured)
    assert not admittance.observe_measurement("left_arm", measured)
    assert not admittance.observe_measurement("left_arm", measured)


def _corner_escape_evidence(violations: list[dict[str, str]]) -> dict:
    return {
        "batch_inspection": {
            "arms": {
                "left_arm": {
                    "tcp_bounds": {
                        "inside": False,
                        "violations": violations,
                        "current_violations": violations,
                        "workspace_escape": {"allowed": True},
                    }
                }
            }
        }
    }


@pytest.mark.parametrize(
    ("input_position", "expected_monitoring"),
    [
        ((1.0, -1.0, 0.5), True),
        ((1.1, -1.0, 0.5), True),
        ((1.1, -1.1, 0.6), False),
        ((1.2, -1.0, 0.5), False),
    ],
)
def test_mixed_sign_corner_retreat_cone(input_position, expected_monitoring):
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    reference = Pose((1.1, -1.1, 0.5))
    input_target = Pose(input_position)
    violations = [
        {"axis": "x", "limit": "maximum"},
        {"axis": "y", "limit": "minimum"},
    ]
    evidence = _corner_escape_evidence(violations)
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=evidence,
        measured_position_error_m=0.012,
        reference=reference,
        input_target=input_target,
    )

    shaped = admittance.shape(
        "left_arm",
        input_target,
        Pose((1.095, -1.095, 0.5)),
        reference=reference,
    )

    assert shaped.evidence is not None
    assert shaped.evidence["progress_monitoring"] is expected_monitoring


def test_clamped_outstanding_corner_retreat_is_progress_monitored_after_input_stops():
    admittance = TrackingAdmittance(
        position_error_m=0.010,
        exit_position_error_m=0.004,
        exit_hold_ticks=3,
    )
    violations = [
        {"axis": "x", "limit": "maximum"},
        {"axis": "y", "limit": "maximum"},
    ]
    admittance.observe_result(
        "left_arm",
        outcome="accepted",
        reason="",
        evidence=_corner_escape_evidence(violations),
        measured_position_error_m=0.012,
    )

    accepted_retreat = Pose((1.0, 1.0, 0.5))
    lagging_measured = Pose((1.02, 1.0, 0.5))
    shaped = admittance.shape(
        "left_arm", accepted_retreat, lagging_measured, reference=accepted_retreat
    )

    assert shaped.evidence is not None
    assert shaped.evidence["applied"]
    assert shaped.target.position == pytest.approx((1.01, 1.0, 0.5))
    assert shaped.evidence["progress_intent_source"] == "outstanding_error"
    assert shaped.evidence["progress_monitoring"]
