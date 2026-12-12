import pytest


def make_target(
    *,
    outcome="accepted",
    reason="",
    lifecycle="RUNNING",
    decision_status="RUNNING",
    prediction=None,
):
    result = {"outcome": outcome, "reason": reason}
    if prediction is not None:
        result["evidence"] = {"collision_guard": {"prediction": prediction}}
    accepted = outcome == "accepted"
    return {
        "command": {
            "accepted_target": {"position": [0.4, 0.2, 1.0]} if accepted else None,
            "reason": "",
        },
        "command_result": result,
        "decision": {"status": decision_status, "reason": reason},
        "lifecycle": {"state_after": lifecycle},
        "after": {"pose": {"position": [0.4, 0.2, 1.0]}},
    }


def feedback_text(targets):
    from body_integration_toolkit.teleoperators.direct_session import _feedback

    return _feedback(targets)


def test_operational_wall_rejection_is_not_reported_as_latched_hold():
    blocked, text = feedback_text(
        {
            "left_arm": make_target(
                outcome="rejected",
                reason="path_clearance_violation",
                lifecycle="RUNNING",
            )
        }
    )

    assert blocked == []
    assert "HOLD - release motion keys" not in text
    assert "WALL" in text
    assert "path_clearance_violation" in text


def test_lifecycle_hold_controls_the_rearm_banner():
    blocked, text = feedback_text(
        {
            "left_arm": make_target(
                outcome="rejected",
                reason="send_rejected:ik_no_convergence",
                lifecycle="HOLD",
                decision_status="HOLD",
            )
        }
    )

    assert blocked == ["left_arm"]
    assert "HOLD - release motion keys, then press Enter to rearm" in text
    assert "unreachable target (ik_no_convergence)" in text
    assert "IK_LIMIT" in text


@pytest.mark.parametrize(
    "overrides,status",
    [
        ({}, "OK"),
        (
            {
                "prediction": {
                    "batch": {},
                    "motion_scaling": {"fraction": 0.5},
                }
            },
            "SCALED",
        ),
        (
            {
                "outcome": "rejected",
                "reason": "path_clearance_violation",
            },
            "WALL",
        ),
        (
            {
                "prediction": {
                    "batch": {},
                    "escape_acceptance": {"kind": "non_worsening"},
                }
            },
            "ESCAPE",
        ),
        (
            {
                "outcome": "rejected",
                "reason": "ik_no_convergence",
            },
            "IK_LIMIT",
        ),
        ({"lifecycle": "HOLD", "decision_status": "HOLD"}, "HOLD"),
    ],
)
def test_per_arm_status_classification(overrides, status):
    _, text = feedback_text({"left_arm": make_target(**overrides)})

    assert status in text


def test_closest_pair_distance_clearance_geoms_and_gripper_model_are_shown():
    prediction = {
        "batch": {
            "collision_pair": {
                "distance_m": 0.0123,
                "certified_clearance_m": -0.0077,
                "geom1": "left_arm/link7",
                "geom2": "wall_panel",
            },
            "collision_model": {"gripper_motion_model": "full_travel_envelope"},
        }
    }
    _, text = feedback_text(
        {
            "left_arm": make_target(
                outcome="rejected",
                reason="path_clearance_violation",
                prediction=prediction,
            )
        }
    )

    assert "d=12.3mm" in text
    assert "clear=-7.7mm" in text
    assert "left_arm/link7<>wall_panel" in text
    assert "grip=full_travel_envelope" in text


def test_closest_pair_overlay_witness_points_use_the_named_live_geoms():
    mj = pytest.importorskip("mujoco")
    import numpy as np

    from body_integration_toolkit.teleoperators import teleop_window

    model = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom name="first" type="sphere" size="0.1" pos="0 0 0"/>
          <geom name="second" type="sphere" size="0.1" pos="0.3 0 0"/>
        </worldbody></mujoco>
    """)
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    found = teleop_window._closest_pair_points(
        model, data, {"geom1": "first", "geom2": "second"}
    )

    assert found is not None
    first, second, distance = found
    assert distance == pytest.approx(0.1)
    np.testing.assert_allclose(first, [0.1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(second, [0.2, 0, 0], atol=1e-9)
    assert (
        teleop_window._closest_pair_points(
            model, data, {"geom1": "first", "geom2": "missing"}
        )
        is None
    )
