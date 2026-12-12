"""Deterministic regression coverage for the measured slow keyboard tick."""

from __future__ import annotations

from importlib import import_module
from typing import cast

import pytest

from body_integration_toolkit.contracts import ArmCommand, Pose
from tests.test_xarm_escape import _escape_safety
from tests.xarm_fixtures import (
    XARM7_ASSETS,
    XARM7_GRIPPER,
    dual_xarm7_arms,
    prepared_mujoco_backend,
)

mujoco = pytest.importorskip("mujoco")
xarm_certification = import_module(
    "body_integration_toolkit.backends.xarm_certification"
)
xarm_model = import_module("body_integration_toolkit.backends.xarm_model")
XArmBatchCertificationSession = xarm_certification.XArmBatchCertificationSession
XArmMirrorModel = xarm_model.XArmMirrorModel

# Compact deterministic reconstruction of keyboard tick 7574. The recorded
# session only retained two driver joints for each equality-coupled gripper, so
# this fixture intentionally keeps the mechanically consistent initial gripper
# geometry, exactly as the measured reproducer does.
_TICK7574_LEFT_ARM_QPOS = (
    0.25068535785870955,
    1.2353892889892382,
    -0.02375110450934482,
    2.0470623651007234,
    -0.01965068129913447,
    1.5119573636522892,
    -0.057045064498719725,
)
_TICK7574_RIGHT_ARM_QPOS = (
    -0.23176462713445092,
    1.5447573755893726,
    0.028565039575171553,
    2.650361029143204,
    0.023172723638263205,
    1.8056793871439967,
    0.07661641055204158,
)
_TICK7574_LEFT_TARGET = Pose(
    (0.5759493736350817, 0.16097883553657646, 1.1080842046529642),
    (
        0.6203952916991686,
        -0.14083733895480016,
        -0.33934470134779965,
        0.6929067034318596,
    ),
)
_TICK7574_RIGHT_TARGET = Pose(
    (0.6163840390977527, -0.1644589949988818, 1.1080724008830787),
    (
        -0.6203650437524413,
        -0.14094567562177868,
        0.33945395756405633,
        0.6928582392579681,
    ),
)


def test_tick7574_escape_acceptance_is_independently_certified():
    targets = {
        "left_arm": _TICK7574_LEFT_TARGET,
        "right_arm": _TICK7574_RIGHT_TARGET,
    }
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        XARM7_ASSETS,
        batch_safety_config=_escape_safety(),
    ) as sim:
        sim.data.qpos[sim._arms["left_arm"].qpos] = _TICK7574_LEFT_ARM_QPOS
        sim.data.qpos[sim._arms["right_arm"].qpos] = _TICK7574_RIGHT_ARM_QPOS
        sim.data.qvel[:] = 0.0
        mujoco.mj_forward(sim.model, sim.data)
        for binding in sim._arms.values():
            ctrl = sim._hold_controls(binding, sim.data)
            assert ctrl is not None
            sim.data.ctrl[binding.actuators] = ctrl

        batch = sim.send_batch(
            (
                ArmCommand("left_arm", targets["left_arm"], 1),
                ArmCommand("right_arm", targets["right_arm"], 2),
            )
        )

        assert all(result.outcome == "accepted" for result in batch.results)
        assert batch.results[0].send_result is not None
        prediction = batch.results[0].send_result.evidence["batch_inspection"]
        scaling = prediction["motion_scaling"]
        assert scaling["certificate"] == "escape_non_worsening"
        fraction = float(scaling["fraction"])
        assert fraction >= 0.0625

        cold_session = XArmBatchCertificationSession(
            cast(XArmMirrorModel, sim._safety_mirror),
            targets,
            _escape_safety(),
        )
        verification = cold_session.inspect_prefix(
            fraction,
            clearance_margin_override_m=float(scaling["escape_margin_m"]),
        )

        assert verification.status == "clear"
        assert verification.reason == ""
        assert cast(int, verification.evidence["configuration_checks"]) > 0
