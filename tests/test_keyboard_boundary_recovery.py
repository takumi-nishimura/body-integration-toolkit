"""Integrated regressions for keyboard recovery at the outer xArm reach boundary."""

from __future__ import annotations

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from body_integration_toolkit.backends.xarm_model import solve_xarm_tcp_ik
from body_integration_toolkit.bodies.hand import xarm_ctrl_for_opening
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.recording import read_session
from body_integration_toolkit.scenario import Experiment

mujoco = pytest.importorskip("mujoco")

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/keyboard_dual.yaml"


def install_window(monkeypatch, poll):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    window = SimpleNamespace(poll=poll, draw=lambda status: None, close=lambda: None)
    monkeypatch.setattr(teleoperation, "TeleopWindow", lambda body, safety: window)


@pytest.fixture
def wall_clock(monkeypatch):
    from body_integration_toolkit import runtime
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    class Clock:
        ns = 0

        def read(self):
            return self.ns

        def sleep(self, seconds):
            self.ns += round(1e9 * seconds)

    clock = Clock()
    monkeypatch.setattr(teleoperation, "monotonic_ns", clock.read)
    monkeypatch.setattr(teleoperation, "sleep", clock.sleep)
    monkeypatch.setattr(runtime, "monotonic_ns", clock.read)
    return clock


def install_left_reach_boundary(sim, x: float = 0.615) -> None:
    """Place the left TCP just inside its fixed-orientation reach boundary."""
    pose = sim.observe()["left_arm"].pose
    target = Pose((x, pose.position[1], pose.position[2]), pose.quaternion_xyzw)
    binding = sim._arms["left_arm"]
    assert solve_xarm_tcp_ik(sim.model, sim.data, sim._ik, binding, target)
    sim.data.qpos[binding.qpos] = sim._ik.qpos[binding.qpos]
    sim.data.qvel[:] = 0.0
    mujoco.mj_forward(sim.model, sim.data)
    for arm_binding in sim._arms.values():
        ctrl = sim._hold_controls(arm_binding, sim.data)
        assert ctrl is not None
        sim.data.ctrl[arm_binding.actuators] = ctrl
    hand_states = sim.observe_hands()
    for arm_id, hand in sim._hands.items():
        opening = hand_states[arm_id].opening_fraction
        sim.data.ctrl[hand.actuator] = xarm_ctrl_for_opening(opening)
        sim._hand_targets[arm_id] = tuple(
            float(value) for value in sim.data.qpos[hand.qpos]
        )
        sim._hand_stationary_samples[arm_id] = 3


def install_boundary_backend(monkeypatch):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    original_open_backend = teleoperation.open_backend

    def open_boundary_backend(ex, backend, assets, **kwargs):
        body = original_open_backend(ex, backend, assets, **kwargs)
        install_left_reach_boundary(body)
        return body

    monkeypatch.setattr(teleoperation, "open_backend", open_boundary_backend)


def test_keyboard_reversal_at_outer_reach_boundary_recovers_without_tracking_hold(
    tmp_path, monkeypatch, wall_clock
):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    reversal_tick = 16
    recovery_ticks = 50
    end_tick = reversal_tick + recovery_ticks + 5
    keys = {
        0: [("W", True)],
        reversal_tick: [("W", False), ("S", True)],
        reversal_tick + recovery_ticks: [("S", False)],
        end_tick: [("ESCAPE", True)],
    }
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    install_boundary_backend(monkeypatch)

    output = tmp_path / "boundary_reversal"
    teleoperation.run_keyboard(
        Experiment.load(CONFIG), output, assets=ROOT / "models/xarm7"
    )

    _, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    left = [r["targets"]["left_arm"] for r in ticks]
    recovery = left[reversal_tick : reversal_tick + recovery_ticks + 1]
    assert not any(
        target["lifecycle"]["hold_reason"] == "tracking_position_error"
        for target in recovery
    )
    assert not any(
        target["decision"]["status"] == "HOLD"
        and "tracking_position_error" in target["decision"]["reason"]
        for target in recovery
    )
    assert all(target["lifecycle"]["state_after"] == "RUNNING" for target in recovery)
    assert all(not target["lifecycle"]["hold_reason"] for target in recovery)
    assert all(target["command_result"]["outcome"] == "accepted" for target in recovery)
    admittance_evidence = [
        target["tracking_admittance"]
        for target in recovery
        if "tracking_admittance" in target
    ]
    assert admittance_evidence
    assert any(evidence["applied"] for evidence in admittance_evidence)

    positions = [
        target["after"]["pose"]["position"][0]
        for target in recovery
        if target["after"] is not None
    ]
    after_errors = [
        target["tracking"]["after_position_error_m"]
        for target in recovery
        if target["tracking"].get("after_position_error_m") is not None
    ]
    start = positions[0]
    peak = max(positions)
    final = positions[-1]
    assert peak - start < 0.012
    assert start - final >= 0.010
    assert peak - final >= 0.010
    assert max(after_errors) < 0.020


def test_keyboard_pressure_at_outer_reach_boundary_does_not_hold(
    tmp_path, monkeypatch, wall_clock
):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    pressure_ticks = 50
    end_tick = pressure_ticks + 10
    keys = {
        0: [("W", True)],
        pressure_ticks: [("W", False)],
        end_tick: [("ESCAPE", True)],
    }
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    install_boundary_backend(monkeypatch)

    output = tmp_path / "boundary_pressure"
    teleoperation.run_keyboard(
        Experiment.load(CONFIG), output, assets=ROOT / "models/xarm7"
    )

    _, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    left = [r["targets"]["left_arm"] for r in ticks]
    pressure = left[: pressure_ticks + 1]
    assert all(target["lifecycle"]["state_after"] == "RUNNING" for target in pressure)
    assert all(not target["lifecycle"]["hold_reason"] for target in pressure)
    assert all(target["command_result"]["outcome"] == "accepted" for target in pressure)
    admittance_evidence = [
        target["tracking_admittance"]
        for target in pressure
        if "tracking_admittance" in target
    ]
    assert admittance_evidence
    assert any(evidence["applied"] for evidence in admittance_evidence)
    after_errors = [
        target["tracking"]["after_position_error_m"]
        for target in pressure
        if target["tracking"].get("after_position_error_m") is not None
    ]
    assert max(after_errors) < 0.020
