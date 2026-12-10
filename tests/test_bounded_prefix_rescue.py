"""Regression coverage for bounded certification after full-endpoint failure."""

from __future__ import annotations

import json

import pytest

from body_integration_toolkit.contracts import ArmCommand, Pose
from tests.xarm_fixtures import (
    XARM7_ASSETS,
    XARM7_GRIPPER,
    dual_xarm7_arms,
    dual_xarm7_safety,
    prepared_mujoco_backend,
)

mujoco = pytest.importorskip("mujoco")

_LEFT_QPOS = (
    0.23099389820629995,
    1.590366971578347,
    -0.02922056270551017,
    2.717218444039576,
    -0.022441275620939057,
    1.829681172412442,
    -0.07702273964351769,
)
_RIGHT_QPOS = (
    -0.23720225866046593,
    1.314197556486964,
    0.028540984501692707,
    2.3550793566372334,
    0.024434670214810213,
    1.743300938062197,
    0.07555737476610953,
)
_LEFT_TARGET = Pose(
    (0.6154623304038551, 0.15585735751667712, 1.1082548108255035),
    (
        0.6199596293199404,
        -0.14185820741190672,
        -0.34027591082018116,
        0.6926316564515793,
    ),
)
_RIGHT_TARGET = Pose(
    (0.6122712337703441, -0.20838582942091471, 1.1082238407436322),
    (-0.6199423045696609, -0.14184245398877915, 0.3402378729354258, 0.6926690747187114),
)


def test_scaled_prefix_can_remain_bounded_when_the_full_endpoint_is_uncertified(
    monkeypatch,
):
    from body_integration_toolkit.backends.sim import mujoco as backend_mujoco

    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=dual_xarm7_safety(),
    ) as sim:
        sim.advance(65_000_000_000)
        sim.data.qpos[sim._arms["left_arm"].qpos] = _LEFT_QPOS
        sim.data.qpos[sim._arms["right_arm"].qpos] = _RIGHT_QPOS
        sim.data.qvel[:] = 0.0
        mujoco.mj_forward(sim.model, sim.data)
        for binding in sim._arms.values():
            ctrl = sim._hold_controls(binding, sim.data)
            assert ctrl is not None
            sim.data.ctrl[binding.actuators] = ctrl

        preparations = []
        window_calls = []
        rollout_calls = []
        control_calls = []
        original_prepare = backend_mujoco.prepare_xarm_batch
        original_window = sim._window_candidate_diagnostic
        original_rollout = sim._rollout_diagnostic
        original_controls = sim._controls_for_joints

        def preparation_spy(*args):
            preparation = original_prepare(*args)
            preparations.append(preparation)
            return preparation

        def window_spy(items):
            window_calls.append(items)
            return original_window(items)

        def rollout_spy(goals):
            rollout_calls.append(goals)
            return original_rollout(goals)

        def controls_spy(goals):
            control_calls.append(goals)
            return original_controls(goals)

        monkeypatch.setattr(backend_mujoco, "prepare_xarm_batch", preparation_spy)
        monkeypatch.setattr(sim, "_window_candidate_diagnostic", window_spy)
        monkeypatch.setattr(sim, "_rollout_diagnostic", rollout_spy)
        monkeypatch.setattr(sim, "_controls_for_joints", controls_spy)
        sim.set_batch_hand_motion_hint(False)

        batch = sim.send_batch(
            (
                ArmCommand("left_arm", _LEFT_TARGET, 1),
                ArmCommand("right_arm", _RIGHT_TARGET, 2),
            )
        )

        assert [result.outcome for result in batch.results] == [
            "accepted",
            "accepted",
        ]
        prediction = batch.evidence["batch_inspection"]
        assert (
            prediction["batch"]["collision_model"]["gripper_motion_model"]
            == "bounded_at_snapshot"
        )
        scaling = prediction["motion_scaling"]
        assert scaling["original_reason"] == "ik_no_convergence"
        assert 0.0 < scaling["fraction"] < 1.0
        assert len(preparations) == 1
        preparation = preparations[0]
        assert preparation.write_authorized
        assert window_calls == []
        assert rollout_calls == [preparation.joints]
        assert control_calls
        assert all(call == preparation.joints for call in control_calls)
        fallback = prediction["bounded_fallback"]
        assert fallback["schema_version"] == 2
        assert fallback["bounded_attempt"] == {
            "attempted": True,
            "write_authorized": True,
            "certificate": "margin_certified",
            "fraction": scaling["fraction"],
            "original_reason": "ik_no_convergence",
            "fraction_space": scaling["fraction_space"],
            "search": scaling["search"],
            "iterations": scaling["iterations"],
        }
        assert fallback["certified_window_candidate"] == {
            "attempted": True,
            "failed": False,
        }
        assert fallback["full_envelope_fallback"] == {
            "attempted": False,
            "trigger": None,
            "write_authorized": False,
        }
        json.dumps(fallback, allow_nan=False)
