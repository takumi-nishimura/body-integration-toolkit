from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from body_integration_toolkit.recording import read_session
from body_integration_toolkit.scenario import Experiment

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/keyboard_dual.yaml"


def install_window(monkeypatch, poll, draw=lambda status: None, key_states=None):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    window = SimpleNamespace(poll=poll, draw=draw, close=lambda: None)
    if key_states is not None:
        window.key_states = key_states
    monkeypatch.setattr(teleoperation, "TeleopWindow", lambda body, safety: window)


@pytest.fixture
def wall_clock(monkeypatch):
    pytest.importorskip("mujoco")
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


def test_overload_polls_every_tick_and_key_release_stops_bounded_motion(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    keys = {
        0: [("W", True)],
        4: [("W", False)],
        14: [("ESCAPE", True)],
    }
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))

    original_advance = teleoperation.MujocoBackend.advance

    def slow_control_step(body, dt_ns):
        wall_clock.ns += 39_000_000
        original_advance(body, dt_ns)

    monkeypatch.setattr(teleoperation.MujocoBackend, "advance", slow_control_step)
    output = tmp_path / "overload"
    result = teleoperation.run_keyboard(
        Experiment.load(CONFIG), output, assets=ROOT / "models/xarm7"
    )

    assert result["ticks"] == 14
    _, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    w_events = [
        (r["tick"], event["pressed"])
        for r in ticks
        for event in r["key_events"]
        if event["key"] == "W"
    ]
    assert (0, True) in w_events
    assert (4, False) in w_events
    assert not any(
        event["kind"] == "keyboard_stall" for r in ticks for event in r["events"]
    )

    positions = [r["raw_inputs"]["left_arm"]["A"]["pose"]["position"][0] for r in ticks]
    assert max(positions) - min(positions) <= 0.02
    assert all(p == pytest.approx(positions[5]) for p in positions[5:])


def test_unobserved_gap_resynchronizes_current_keys_and_clamps_replay(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    keys = {
        0: [("W", True)],
        3: [("W", False)],
        6: [("ESCAPE", True)],
    }
    polls = count()
    install_window(
        monkeypatch,
        lambda: keys.get(next(polls), []),
        key_states=lambda: {"W": True},
    )

    original_advance = teleoperation.MujocoBackend.advance
    advance_count = 0

    def one_blocking_step(body, dt_ns):
        nonlocal advance_count
        advance_count += 1
        if advance_count == 2:
            wall_clock.ns += 1_000_000_000
        original_advance(body, dt_ns)

    monkeypatch.setattr(teleoperation.MujocoBackend, "advance", one_blocking_step)
    output = tmp_path / "resync"
    teleoperation.run_keyboard(
        Experiment.load(CONFIG), output, assets=ROOT / "models/xarm7"
    )

    _, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    stall_events = [
        event
        for r in ticks
        for event in r["events"]
        if event["kind"] == "keyboard_stall"
    ]
    assert stall_events
    assert stall_events[0]["host_lag_ns"] == pytest.approx(
        1_000_000_000, abs=20_000_000
    )
    assert any(
        event["key"] == "W" and not event["pressed"]
        for r in ticks
        for event in r["key_events"]
    )

    positions = [r["raw_inputs"]["left_arm"]["A"]["pose"]["position"][0] for r in ticks]
    replayed = positions[4] - positions[1]
    assert 0.0005 < replayed < 0.005
    assert all(p == pytest.approx(positions[4]) for p in positions[4:])
