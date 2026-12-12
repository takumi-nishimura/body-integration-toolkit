import json
import os
import sys
from itertools import count, cycle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from body_integration_toolkit.configuration import load_experiment_config
from body_integration_toolkit.recording import read_session, recover_records
from body_integration_toolkit.scenario import Experiment

ROOT = Path(__file__).resolve().parents[1]


def legacy_20ms(ex):
    ex.config["period_ns"] = 20_000_000
    ex.config["controller"].update(
        max_age_ns=40_000_000,
        max_interval_ns=60_000_000,
        max_rotation_rad=0.2,
        max_step_m=0.008,
    )
    for profile in ex.input_profiles.values():
        if profile.get("trajectory_ticks") == 201:
            profile["trajectory_ticks"] = 101
    return ex


CONFIG = ROOT / "configs/experiments/keyboard_dual.yaml"
MIXED = CONFIG.with_name("keyboard_synthetic.yaml")


def install_window(monkeypatch, poll, draw=lambda status: None):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    window = SimpleNamespace(poll=poll, draw=draw, close=lambda: None)
    monkeypatch.setattr(teleoperation, "TeleopWindow", lambda body, safety: window)


def blank_rgb(body):
    return {
        name: np.zeros((*reversed(camera["resolution"]), 3), dtype=np.uint8)
        for name, camera in body.head_camera_calibration().items()
    }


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


def test_keyboard_session_uses_real_control_and_replays_until_user_quits(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    polls = iter(range(22))
    keys = {
        1: [("W", True), ("O", True), ("R", True), ("H", True)],
        12: [("FOCUS_LOST", True), ("P", True), ("P", False)],
        21: [("ESCAPE", True)],
    }
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    captured = []

    def capture(body):
        captured.append(body.observe())
        calibration = body.head_camera_calibration()
        width, height = calibration["head_center"]["resolution"]
        return {
            name: np.full((height, width, 3), i, dtype=np.uint8)
            for i, name in enumerate(("head_left", "head_right", "head_center"))
        }

    monkeypatch.setattr(teleoperation.MujocoBackend, "capture_head_rgb", capture)
    ex = legacy_20ms(Experiment.load(CONFIG))
    ex.config["metadata"] = {"study": "viewer calibration"}
    ex.episodes[0]["metadata"] = {"monitor": "experimenter"}
    result = teleoperation.run_keyboard(
        ex,
        tmp_path / "manual",
        assets=ROOT / "models/xarm7",
        max_ticks=40,
    )
    assert result["ticks"] == 21 and result["rejected"] == 0 and result["rgb_sets"] == 1
    manifest, records = read_session(tmp_path / "manual")
    assert manifest["metadata"] == ex.config["metadata"]
    assert records[0]["metadata"] == ex.episodes[0]["metadata"]
    assert manifest["clock_id"] != "synthetic_session"
    assert all(s["source_id"] == "keyboard/A" for s in manifest["input_streams"])
    assert "visual.xml" in manifest["camera_assets_sha256"]
    assert len(manifest["camera_assets_sha256"]["housing.stl"]) == 64
    assert set(manifest["camera_calibration"]) == {
        "head_left",
        "head_right",
        "head_center",
    }
    ticks = [r for r in records if r["type"] == "tick"]
    (snapshot,) = [r for r in ticks if "camera_frames" in r]
    refs = snapshot["camera_frames"]
    assert snapshot["head_image"] == refs["head_center"]
    assert {ref["capture_id"] for ref in refs.values()} == {"keyboard/12"}
    assert {ref["source_time_ns"] for ref in refs.values()} == {
        12 * manifest["period_ns"]
    }
    assert snapshot["host_capture_interval_ns"][1] <= snapshot["host_receive_ns"]
    assert all((tmp_path / "manual" / ref["path"]).is_file() for ref in refs.values())
    for arm, delta in (("left_arm", [0.022, 0, 0]), ("right_arm", [0, 0, 0.022])):
        initial = np.array(ticks[0]["targets"][arm]["observed"]["pose"]["position"])
        np.testing.assert_array_equal(
            captured[0][arm].joint_positions,
            snapshot["targets"][arm]["observed"]["joint_positions"],
        )
        for tick in (12, 20):
            sent = ticks[tick]["targets"][arm]["command"]["accepted_target"]["position"]
            np.testing.assert_allclose(np.array(sent) - initial, delta, atol=1e-6)
        physical = np.array(ticks[-1]["targets"][arm]["after"]["pose"]["position"])
        assert (physical - initial) @ delta > 0.5 * np.dot(delta, delta)
    for arm in ("left_arm", "right_arm"):
        assert ticks[13]["hands"][arm]["requested"][
            "opening_fraction"
        ] == pytest.approx(ticks[12]["hands"][arm]["requested"]["opening_fraction"])
        assert ticks[13]["hands"][arm]["requested"]["intent"] == "hold"


def test_keyboard_final_disconnect_failure_invalidates_receipt_after_recording(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    install_window(monkeypatch, list)
    calls = 0
    original = teleoperation.MujocoBackend.disconnect

    def fail_disconnect(body):
        nonlocal calls
        calls += 1
        original(body)
        raise RuntimeError("simulated final disconnect failure")

    monkeypatch.setattr(teleoperation.MujocoBackend, "disconnect", fail_disconnect)
    output = tmp_path / "disconnect-failure"
    with pytest.raises(RuntimeError, match="simulated final disconnect failure"):
        teleoperation.run_keyboard(
            legacy_20ms(Experiment.load(CONFIG)),
            output,
            assets=ROOT / "models/xarm7",
            max_ticks=2,
        )

    assert calls == 1
    receipt = json.loads((output / "status.json").read_text())
    assert receipt["status"] == "invalid"
    assert "simulated final disconnect failure" in receipt["reason"]
    rows = list(recover_records(output))
    ticks = [r for r in rows if r["type"] == "tick"]
    assert len(ticks) == 2
    assert any(r["type"] == "session_end" for r in rows)
    assert any(
        target["command_result"]["outcome"] == "accepted"
        for target in ticks[-1]["targets"].values()
    )


def test_idle_modifier_and_close_are_logged_without_extra_control_ticks(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    polls = iter(
        [
            [],
            [("SHIFT", True)],
            [("W", True)],
            [],
            [("SHIFT", False), ("CLOSE", True), ("P", True)],
        ]
    )

    install_window(monkeypatch, lambda: next(polls))
    output = tmp_path / "interactive"
    result = teleoperation.run_keyboard(
        legacy_20ms(Experiment.load(CONFIG)), output, assets=ROOT / "models/xarm7"
    )
    assert (result["ticks"], result["commands"], result["rgb_sets"]) == (2, 4, 0)
    _, records = read_session(output)
    keys = [
        (event["key"], event["pressed"])
        for record in records
        for event in record.get("key_events", [])
    ]
    assert keys == [
        ("SHIFT", True),
        ("W", True),
        ("SHIFT", False),
        ("CLOSE", True),
        ("P", True),
    ]


@pytest.mark.parametrize("slow_display", [False, True], ids=["fast", "jitter"])
@pytest.mark.parametrize("rotate", [False, True], ids=["translation", "rotation"])
def test_held_velocity_follows_wall_time_through_drawing_and_capture(
    tmp_path, monkeypatch, wall_clock, slow_display, rotate
):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    keys = ["W", "A", "O", "R", "H"]
    if rotate:
        keys.insert(0, "SHIFT")
    schedule = [
        (130_000_000, [(key, True) for key in keys]),
        (680_000_000, [(key, False) for key in keys]),
        (950_000_000, [("ESCAPE", True)]),
    ]
    observed = []
    display = []
    draw_ms = cycle([80, 55, 90, 65] if slow_display else [2])

    def poll():
        if schedule and wall_clock.ns >= schedule[0][0]:
            observed.append(wall_clock.ns)
            return schedule.pop(0)[1]
        return []

    def draw(status_text):
        display.append(status_text)
        wall_clock.ns += next(draw_ms) * 1_000_000

    def capture(body):
        wall_clock.ns += 12_000_000
        return blank_rgb(body)

    install_window(monkeypatch, poll, draw)
    monkeypatch.setattr(teleoperation.MujocoBackend, "capture_head_rgb", capture)
    output = tmp_path / "held"
    result = teleoperation.run_keyboard(
        legacy_20ms(Experiment.load(CONFIG)),
        output,
        assets=ROOT / "models/xarm7",
        capture_every=4,
    )
    assert result["rejected"] == 0
    press_ns, release_ns, quit_ns = observed
    manifest, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    assert [r["host_input_sample_ns"] for r in ticks if r["key_events"]] == [
        press_ns,
        release_ns,
    ]
    assert any(
        press_ns + 100_000_000 < r["host_input_sample_ns"] < release_ns - 100_000_000
        for r in ticks
    )
    for arm, direction in [
        ("left_arm", np.array([1, 1, 0]) / np.sqrt(2)),
        ("right_arm", np.array([0, 0, 1])),
    ]:
        start = ticks[0]["targets"][arm]["command"]["accepted_target"]
        for i, tick in enumerate(ticks):
            assert tick["time_ns"] == i * manifest["period_ns"]
            sample_ns = tick["host_input_sample_ns"]
            assert tick["host_poll_ns"] <= sample_ns <= tick["host_receive_ns"]
            held_s = max(0, min(sample_ns, release_ns) - press_ns) / 1e9
            target = tick["targets"][arm]["command"]["accepted_target"]
            displacement = np.subtract(target["position"], start["position"])
            rotation = (
                Rotation.from_quat(target["quaternion_xyzw"])
                * Rotation.from_quat(start["quaternion_xyzw"]).inv()
            )
            assert isinstance(rotation, Rotation)
            np.testing.assert_allclose(
                displacement, direction * (0 if rotate else 0.10) * held_s, atol=1e-9
            )
            np.testing.assert_allclose(
                rotation.as_rotvec(),
                direction * (0.50 if rotate else 0) * held_s,
                atol=1e-9,
            )
            hand_direction = 1.0 if arm == "left_arm" else -1.0
            expected_opening = min(1.0, max(0.0, 1.0 + hand_direction * 0.5 * held_s))
            hand = tick["hands"][arm]
            assert hand["requested"]["opening_fraction"] == pytest.approx(
                expected_opening, abs=1e-9
            )
            key_active = press_ns < sample_ns <= release_ns
            assert hand["requested"]["intent"] == (
                ("open" if arm == "left_arm" else "close") if key_active else "hold"
            )
            assert hand["command_result"]["outcome"] == "accepted"
    assert abs(len(ticks) * manifest["period_ns"] - quit_ns) <= manifest["period_ns"]
    assert result["rgb_sets"] == (len(ticks) + 3) // 4
    mode = "Rotation 0.5 rad/s" if rotate else "Translation 0.1 m/s"
    assert any(
        "Left [W A R]" in s and "Right [O H]" in s and mode in s for s in display
    )
    assert any("Left [-]" in s and "Right [-]" in s for s in display)


@pytest.mark.parametrize("paused_in", ["draw", "capture"])
def test_long_pause_discards_time_and_stale_presses_until_a_fresh_edge(
    tmp_path, monkeypatch, wall_clock, paused_in
):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    keys = {
        0: [("W", True), ("O", True), ("R", True), ("H", True)],
        3: [("SHIFT", True), ("D", True)],
        7: [("I", True)],
        9: [("CLOSE", True)],
    }
    polls = iter(range(10))
    display = []
    if paused_in == "capture":
        keys[2] = [("P", True)]

    def capture(body):
        wall_clock.ns += 1_000_000_000
        return blank_rgb(body)

    def draw(status):
        display.append(status)
        if len(display) == 2 and paused_in == "draw":
            wall_clock.ns += 1_000_000_000

    install_window(monkeypatch, lambda: keys.get(next(polls), []), draw)
    monkeypatch.setattr(teleoperation.MujocoBackend, "capture_head_rgb", capture)
    output = tmp_path / "pause"
    teleoperation.run_keyboard(
        legacy_20ms(Experiment.load(CONFIG)),
        output,
        assets=ROOT / "models/xarm7",
        max_ticks=20,
    )
    _, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    assert len(ticks) == 9
    if paused_in == "capture":
        assert ticks[2]["events"] == [
            {"kind": "keyboard_input_expired", "host_age_ns": 1_000_000_000}
        ]
    assert ticks[3]["events"] == [
        {"kind": "keyboard_stall", "host_lag_ns": 1_000_000_000}
    ]
    assert any(
        "press motion keys again" in status and "Left [-]" in status
        for status in display
    )
    for arm in ("left_arm", "right_arm"):
        before_pause = 1 if paused_in == "capture" else 2
        fixed = ticks[before_pause]["targets"][arm]["command"]["accepted_target"]
        assert all(
            r["targets"][arm]["command"]["accepted_target"] == fixed
            for r in ticks[before_pause + 1 : 8]
        )
        fixed_opening = ticks[before_pause]["hands"][arm]["requested"][
            "opening_fraction"
        ]
        assert all(
            r["hands"][arm]["requested"]["opening_fraction"] == fixed_opening
            for r in ticks[before_pause + 1 : 8]
        )
        assert ticks[8]["hands"][arm]["requested"]["opening_fraction"] == fixed_opening
        final = ticks[8]["targets"][arm]["command"]["accepted_target"]
        expected = (0, 0, 0) if arm == "left_arm" else (0.002, 0, 0)
        np.testing.assert_allclose(
            np.subtract(final["position"], fixed["position"]), expected, atol=1e-9
        )
        np.testing.assert_allclose(final["quaternion_xyzw"], fixed["quaternion_xyzw"])


def test_held_motion_after_a_controller_hold_requires_explicit_rearm(
    tmp_path, monkeypatch, wall_clock
):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    ex = legacy_20ms(Experiment.load(CONFIG))
    ex.config["controller"]["max_rotation_rad"] = 0.004
    keys = {
        0: [("SHIFT", True), ("W", True)],
        2: [("SHIFT", False)],
        4: [("ENTER", True)],
        6: [("W", False), ("W", True)],
    }
    polls = iter(range(8))
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    output = tmp_path / "rearm"
    teleoperation.run_keyboard(ex, output, assets=ROOT / "models/xarm7", max_ticks=8)
    _, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    left = [r["targets"]["left_arm"] for r in ticks]
    assert all(
        t["decision"]["status"] == "HOLD" and t["command"] is None for t in left[1:4]
    )
    assert ticks[4]["events"] == [
        {"kind": "rearm", "targets": ["left_arm"], "reason": "operator_rearm"}
    ]
    baseline = left[4]["observed"]["pose"]
    assert all(t["command"]["accepted_target"] == baseline for t in left[4:7])
    np.testing.assert_allclose(
        np.subtract(
            left[7]["command"]["accepted_target"]["position"], baseline["position"]
        ),
        (0.002, 0, 0),
        atol=1e-9,
    )


@pytest.mark.parametrize("intervene", [False, True])
def test_cli_combines_two_operators_on_both_arms(
    tmp_path, monkeypatch, wall_clock, capsys, intervene
):
    from body_integration_toolkit.cli import main

    # The window delivers edges. Both pose producers, fusion, IK and physics are real.
    keys = {
        0: [("ENTER", True)],
        1: [("ENTER", False)],
        102: [("ENTER", True)],
        105: [("ESCAPE", True)],
    }
    if intervene:
        keys.update({5: [("W", True), ("O", True)], 15: [("W", False), ("O", False)]})
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    output = tmp_path / "shared"
    legacy_config = load_experiment_config(MIXED)
    legacy_config["period_ns"] = 20_000_000
    legacy_config["controller"].update(
        max_age_ns=40_000_000,
        max_interval_ns=60_000_000,
        max_rotation_rad=0.2,
        max_step_m=0.008,
    )
    legacy_config["participants"]["B"]["source"]["trajectory_ticks"] = 101
    legacy_config["body"] = str(ROOT / "configs/bodies/dual_xarm7.yaml")
    legacy_cli_config = tmp_path / "mixed-legacy-20ms.yaml"
    legacy_cli_config.write_text(yaml.safe_dump(legacy_config), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "body-integration",
            "keyboard",
            "--config",
            str(legacy_cli_config),
            "--assets",
            str(ROOT / "models/xarm7"),
            "--output",
            str(output),
        ],
    )
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["input_source"], result["ticks"], result["rejected"]) == (
        "mixed",
        105,
        0,
    )
    manifest, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    streams = {(s["operator_id"], s["target_id"]): s for s in manifest["input_streams"]}
    assert manifest["clock_id"] == "simulation_tick"
    assert len(streams) == 4
    assert {"glfw", "pillow"} <= manifest["packages"].keys()
    assert ticks[5]["keyboard_operator_id"] == "A"
    assert ticks[5]["key_events"] == [
        {"key": key, "pressed": True} for key in ("W", "O") if intervene
    ]
    assert all(
        t["synthetic_reference"] == {"tick": 100, "state": "complete"}
        for t in ticks[100:]
    )
    for arm, keyboard_weight, direction in (
        ("left_arm", 0.75, np.array([1, 0, 0])),
        ("right_arm", 0.25, np.array([0, 0, 1])),
    ):
        for who, source, motion_clock in (
            ("A", "keyboard", "local_monotonic_ns"),
            ("B", "synthetic", "simulation_tick"),
        ):
            stream = streams[who, arm]
            assert (stream["source_id"], stream["stream_id"]) == (
                f"{source}/{who}",
                f"{who}/{arm}",
            )
            assert stream["source_clock_id"] == manifest["clock_id"]
            assert stream["motion_clock_id"] == motion_clock
            sample = ticks[10]["raw_inputs"][arm][who]
            assert (
                sample["operator_id"],
                sample["sequence"],
                sample["session_time_ns"],
            ) == (who, 10, 200_000_000)
        decision = ticks[10]["targets"][arm]["decision"]
        assert (
            decision["weights"]
            == ticks[10]["weights"][arm]
            == {"A": keyboard_weight, "B": 1 - keyboard_weight}
        )
        assert decision["inputs"]["B"]["delta_position_m"][1] > 0
        np.testing.assert_allclose(
            decision["inputs"]["A"]["delta_position_m"], direction * 0.002 * intervene
        )
        origin = ticks[0]["targets"][arm]["observed"]["pose"]["position"]
        target = ticks[35]["targets"][arm]
        reference_delta = np.array([0, 0.020, 0])
        keyboard_delta = 0.020 * direction if intervene else np.zeros(3)
        expected = (
            1 - keyboard_weight
        ) * reference_delta + keyboard_weight * keyboard_delta
        np.testing.assert_allclose(
            np.subtract(target["command"]["accepted_target"]["position"], origin),
            expected,
            atol=1e-9,
        )
        actual = np.subtract(target["after"]["pose"]["position"], origin)
        assert actual @ expected > 0.25 * (expected @ expected)
        assert all(
            t["raw_inputs"][arm]["B"]["pose"]
            == ticks[0]["raw_inputs"][arm]["B"]["pose"]
            for t in ticks[100:]
        )
    monkeypatch.setattr(sys, "argv", ["body-integration", "inspect", str(output)])
    assert main() == 0
    inspection = json.loads(capsys.readouterr().out)
    assert inspection["complete"] and inspection["recording_status"] == "complete"


@pytest.mark.parametrize("interruption", ["capture_stall", "focus_loss"])
def test_mixed_reference_freezes_until_explicit_resume(
    tmp_path, monkeypatch, wall_clock, interruption
):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    keys = {
        0: [("W", True)],
        2: [("P", True), ("ENTER", True)],
        3: [("ENTER", False)],
        4: [("W", True)],
        6: [("ENTER", True)],
    }
    if interruption == "focus_loss":
        keys[2].insert(0, ("FOCUS_LOST", True))

    def capture(body):
        if interruption == "capture_stall":
            wall_clock.ns += 1_000_000_000
        return blank_rgb(body)

    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    monkeypatch.setattr(teleoperation.MujocoBackend, "capture_head_rgb", capture)
    output = tmp_path / "pause"
    teleoperation.run_keyboard(
        legacy_20ms(Experiment.load(MIXED)),
        output,
        assets=ROOT / "models/xarm7",
        max_ticks=9,
    )
    _, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    reference_ticks = [r["synthetic_reference"]["tick"] for r in ticks]
    assert reference_ticks == [0, 1, 1, 1, 1, 1, 1, 2, 3]
    assert all(r["synthetic_reference"]["state"] == "paused" for r in ticks[2:6])
    for arm in ("left_arm", "right_arm"):
        raw = [r["raw_inputs"][arm]["B"] for r in ticks]
        # Nine recorded ticks still use the original 35-interval outbound ramp.
        assert raw[1]["pose"]["position"][1] == pytest.approx(
            0.010 * (1 - np.cos(np.pi / 35))
        )
        assert all(s["pose"] == raw[1]["pose"] for s in raw[2:7])
        assert all(
            s["sequence"] == i and s["session_time_ns"] == i * 20_000_000
            for i, s in enumerate(raw)
        )
        assert raw[7]["pose"]["position"][1] > raw[1]["pose"]["position"][1]
        commands = [r["targets"][arm]["command"]["accepted_target"] for r in ticks]
        assert commands[2] == commands[3]
        if interruption == "capture_stall":
            assert commands[2] == commands[1]


def test_mixed_rearm_establishes_baseline_and_leaves_reference_paused(
    tmp_path, monkeypatch, wall_clock
):
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    ex = legacy_20ms(Experiment.load(MIXED))
    # The operator that needs rearming can use either ID.
    participants = ex.config["participants"]
    participants["A"], participants["B"] = participants["B"], participants["A"]
    ex.config["controller"]["max_rotation_rad"] = 0.004
    keys = {
        0: [("SHIFT", True), ("W", True)],
        2: [("W", False), ("SHIFT", False)],
        4: [("ENTER", True)],
        5: [("ENTER", False)],
        7: [("ENTER", True)],
    }
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    output = tmp_path / "rearm"
    teleoperation.run_keyboard(ex, output, assets=ROOT / "models/xarm7", max_ticks=9)
    _, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    left = [r["targets"]["left_arm"] for r in ticks]
    assert left[1]["decision"]["reason"] == "rotation_limit:B"
    assert all(t["command"] is None for t in left[1:4])
    assert all(
        t["command"]["accepted_target"] == left[4]["observed"]["pose"]
        for t in left[4:8]
    )
    reference_ticks = [r["synthetic_reference"]["tick"] for r in ticks]
    assert reference_ticks == [0, 1, 1, 1, 1, 1, 1, 1, 2]


def two_trial_keyboard_experiment(count=2):
    ex = legacy_20ms(Experiment.load(CONFIG))
    episodes = []
    for index in range(count):
        episodes.append(
            {
                "id": f"trial_{index + 1}",
                "task": f"keyboard acceptance {index + 1}",
                "weights": {"A": 1.0},
                "metadata": {"ordinal": index + 1},
            }
        )
    ex.config["episodes"] = episodes
    return ex


def test_keyboard_records_finite_trials_with_unique_causal_camera_sets(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    keys = {3: [("N", True)]}
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    monkeypatch.setattr(teleoperation.MujocoBackend, "capture_head_rgb", blank_rgb)
    output = tmp_path / "two-finite"
    result = teleoperation.run_keyboard(
        two_trial_keyboard_experiment(),
        output,
        assets=ROOT / "models/xarm7",
        max_ticks=3,
        capture_every=2,
    )
    assert result["episodes"] == 2
    assert result["episodes_started"] == result["episodes_completed"] == 2
    assert result["ticks"] == 6
    assert result["rgb_sets"] == 4

    manifest, records = read_session(output)
    starts = [r for r in records if r["type"] == "episode_start"]
    assert [(r["episode_id"], r["metadata"]) for r in starts] == [
        ("trial_1", {"ordinal": 1}),
        ("trial_2", {"ordinal": 2}),
    ]
    ticks = [r for r in records if r["type"] == "tick"]
    assert [r["time_ns"] for r in ticks] == [
        i * manifest["period_ns"] for i in range(6)
    ]
    for episode_id in ("trial_1", "trial_2"):
        rows = [r for r in ticks if r["episode_id"] == episode_id]
        assert [r["tick"] for r in rows] == [0, 1, 2]
        image_rows = [r for r in rows if "camera_frames" in r]
        assert [r["tick"] for r in image_rows] == [0, 2]
        for row in image_rows:
            assert row["head_image"] == row["camera_frames"]["head_center"]
            for camera, ref in row["camera_frames"].items():
                assert ref["capture_id"] == f"{episode_id}/{row['tick']}"
                assert ref["frame_id"] == f"{episode_id}/{row['tick']}/{camera}"
                assert ref["path"] == (
                    f"images/{episode_id}/{row['tick']:06d}/{camera}.png"
                )
                assert ref["source_time_ns"] == row["time_ns"]
                assert ref["available_time_ns"] == row["decision_ns"]
                assert (output / ref["path"]).is_file()
    paths = [
        ref["path"] for row in ticks for ref in row.get("camera_frames", {}).values()
    ]
    assert len(paths) == len(set(paths)) == 12
    (session_end,) = [r for r in records if r["type"] == "session_end"]
    assert session_end["session_status"] == "complete"
    assert [
        (e["episode_id"], e["trial_status"], e["ticks"])
        for e in session_end["episodes"]
    ] == [("trial_1", "completed", 3), ("trial_2", "completed", 3)]


def test_keyboard_trials_reset_input_and_mark_stopped_and_unstarted_boundaries(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    keys = {
        1: [("W", True)],
        3: [("N", True)],
        4: [("N", False), ("W", False)],
        5: [("N", True)],
        6: [("O", True)],
        8: [("O", False), ("ESCAPE", True)],
    }
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    output = tmp_path / "three-manual"
    result = teleoperation.run_keyboard(
        two_trial_keyboard_experiment(3), output, assets=ROOT / "models/xarm7"
    )
    assert result["episodes"] == 3
    assert result["episodes_started"] == 2
    assert result["episodes_completed"] == 1
    assert result["ticks"] == 5

    manifest, records = read_session(output)
    assert json.loads((output / "status.json").read_text())["status"] == "complete"
    assert [r["episode_id"] for r in records if r["type"] == "episode_start"] == [
        "trial_1",
        "trial_2",
    ]
    ticks = [r for r in records if r["type"] == "tick"]
    assert [(r["episode_id"], r["tick"]) for r in ticks] == [
        ("trial_1", 0),
        ("trial_1", 1),
        ("trial_2", 0),
        ("trial_2", 1),
        ("trial_2", 2),
    ]
    assert [r["time_ns"] for r in ticks] == [
        i * manifest["period_ns"] for i in range(5)
    ]
    first, second = [
        [r for r in ticks if r["episode_id"] == eid] for eid in ("trial_1", "trial_2")
    ]
    assert first[1]["raw_inputs"]["left_arm"]["A"]["pose"]["position"][0] > 0
    assert second[0]["raw_inputs"]["left_arm"]["A"]["pose"]["position"] == [0, 0, 0]
    assert second[0]["raw_inputs"]["right_arm"]["A"]["pose"]["position"] == [0, 0, 0]
    assert all(
        row["targets"][arm]["decision"]["delta_position_m"] == [0, 0, 0]
        for row in [second[0]]
        for arm in ("left_arm", "right_arm")
    )
    assert first[0]["targets"]["left_arm"]["decision"]["command_id"] == 1
    assert second[0]["targets"]["left_arm"]["decision"]["command_id"] == 1

    ends = [r for r in records if r["type"] == "episode_end"]
    assert [
        (r["episode_id"], r["trial_status"], r["end_reason"], r["ticks"]) for r in ends
    ] == [
        ("trial_1", "completed", "operator_next", 2),
        ("trial_2", "stopped", "operator_stop", 3),
    ]
    (session_end,) = [r for r in records if r["type"] == "session_end"]
    assert session_end["session_status"] == "stopped"
    assert session_end["end_reason"] == "operator_stop"
    assert [
        (e["episode_id"], e["trial_status"], e["ticks"])
        for e in session_end["episodes"]
    ] == [
        ("trial_1", "completed", 2),
        ("trial_2", "stopped", 3),
        ("trial_3", "not_started", 0),
    ]


def test_keyboard_close_before_starting_next_trial_marks_it_not_started(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    keys = {1: [("CLOSE", True)]}
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    output = tmp_path / "stopped-before-next"
    result = teleoperation.run_keyboard(
        two_trial_keyboard_experiment(),
        output,
        assets=ROOT / "models/xarm7",
        max_ticks=1,
    )
    assert result["episodes_started"] == 1
    assert result["ticks"] == 1
    _, records = read_session(output)
    starts = [r for r in records if r["type"] == "episode_start"]
    assert [r["episode_id"] for r in starts] == ["trial_1", "trial_2"]
    assert not [
        r for r in records if r["type"] == "tick" and r["episode_id"] == "trial_2"
    ]
    ends = [r for r in records if r["type"] == "episode_end"]
    assert [
        (r["episode_id"], r["trial_status"], r["end_reason"], r["ticks"]) for r in ends
    ] == [
        ("trial_1", "completed", "tick_limit", 1),
        ("trial_2", "not_started", "window_close_before_start", 0),
    ]
    (session_end,) = [r for r in records if r["type"] == "session_end"]
    assert [
        (e["episode_id"], e["trial_status"], e["ticks"])
        for e in session_end["episodes"]
    ] == [("trial_1", "completed", 1), ("trial_2", "not_started", 0)]


def test_mixed_keyboard_trials_restart_references_without_reusing_weights_or_time(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    ex = legacy_20ms(Experiment.load(MIXED))
    ex.config["episodes"] = [
        {
            "id": "shared_first",
            "weights": {"A": 3, "B": 1},
            "metadata": {"ordinal": 1},
        },
        {
            "id": "shared_second",
            "weights": {"A": 1, "B": 3},
            "metadata": {"ordinal": 2},
        },
    ]
    keys = {4: [("N", True)]}
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    output = tmp_path / "two-mixed"
    result = teleoperation.run_keyboard(
        ex, output, assets=ROOT / "models/xarm7", max_ticks=4
    )
    assert result["ticks"] == 8
    manifest, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    first = [r for r in ticks if r["episode_id"] == "shared_first"]
    second = [r for r in ticks if r["episode_id"] == "shared_second"]
    assert [r["synthetic_reference"]["tick"] for r in first] == [0, 1, 2, 3]
    assert [r["synthetic_reference"]["tick"] for r in second] == [0, 1, 2, 3]
    assert (
        first[0]["raw_inputs"]["left_arm"]["B"]["pose"]
        == second[0]["raw_inputs"]["left_arm"]["B"]["pose"]
    )
    assert [r["raw_inputs"]["left_arm"]["B"]["sequence"] for r in ticks] == list(
        range(8)
    )
    assert [r["time_ns"] for r in ticks] == [
        i * manifest["period_ns"] for i in range(8)
    ]
    assert first[0]["weights"]["left_arm"] == {"A": 0.75, "B": 0.25}
    assert second[0]["weights"]["left_arm"] == {"A": 0.25, "B": 0.75}
    assert [r["episode_id"] for r in records if r["type"] == "episode_start"] == [
        "shared_first",
        "shared_second",
    ]


def test_gripper_keys_record_units_intent_and_physical_opening(
    tmp_path, monkeypatch, wall_clock
):
    pytest.importorskip("mujoco")
    from body_integration_toolkit.teleoperators import direct_session as teleoperation

    keys = {
        0: [("R", True), ("H", True)],
        5: [("R", False), ("H", False)],
        6: [("F", True), ("Y", True)],
        12: [("F", False), ("Y", False)],
        14: [("ESCAPE", True)],
    }
    polls = count()
    install_window(monkeypatch, lambda: keys.get(next(polls), []))
    output = tmp_path / "gripper-manual"
    result = teleoperation.run_keyboard(
        legacy_20ms(Experiment.load(CONFIG)),
        output,
        assets=ROOT / "models/xarm7",
        max_ticks=20,
    )
    assert result["ticks"] == 14 and result["rejected"] == 0
    manifest, records = read_session(output)
    ticks = [r for r in records if r["type"] == "tick"]
    assert manifest["initial_hands"]["left_arm"]["opening_fraction"] == pytest.approx(1)
    assert all("hands" in row for row in ticks)
    for row in ticks:
        for arm in ("left_arm", "right_arm"):
            hand = row["hands"][arm]
            assert hand["model"] == "ufactory_xarm_gripper"
            request = hand["requested"]
            assert request["unit"] == "fraction_of_xarm_gripper_driver_travel"
            assert request["convention"] == "1_open_0_closed"
            assert request["intent"] in {"open", "close", "hold"}
            assert request["source"] == {"operator_id": "A", "stream_id": f"A/{arm}"}
            applied = hand["command_result"]
            assert applied["outcome"] == "accepted"
            assert applied["command_space"] == "opening_fraction"
            assert len(applied["sent_values"]) == len(applied["actuator_values"]) == 1
            assert applied["actuator_space"] == "xarm_gripper_ctrl_count"
            assert applied["actuator_values"][0] == pytest.approx(
                255 * (1 - applied["sent_values"][0])
            )
            assert hand["units"]["jaw_opening"] == "m"
            assert hand["observed_before"]["jaw_opening_m"] >= 0
            assert hand["observed_after"]["jaw_opening_m"] >= 0
    first = ticks[1]["hands"]
    assert first["left_arm"]["requested"]["intent"] == "open"
    assert first["right_arm"]["requested"]["intent"] == "close"
    assert first["left_arm"]["requested"]["opening_fraction"] > 1 - 1e-9
    assert first["right_arm"]["requested"]["opening_fraction"] < 1
    after_close = ticks[8]["hands"]
    assert after_close["left_arm"]["requested"]["intent"] == "close"
    assert after_close["right_arm"]["requested"]["intent"] == "open"
    assert (
        after_close["left_arm"]["observed_after"]["opening_fraction"]
        < ticks[5]["hands"]["left_arm"]["observed_after"]["opening_fraction"]
    )
    assert (
        after_close["right_arm"]["requested"]["opening_fraction"]
        > ticks[5]["hands"]["right_arm"]["requested"]["opening_fraction"]
    )
    assert after_close["right_arm"]["observed_after"]["jaw_opening_m"] > 0.05


def test_hold_feedback_gives_rearm_guidance_and_plain_reasons():
    from body_integration_toolkit.teleoperators.direct_session import _feedback

    def held(reason):
        return {
            "command": None,
            "command_result": {"outcome": "rejected", "reason": reason},
            "decision": {"status": "HOLD", "reason": reason},
        }

    blocked, text = _feedback(
        {
            "left_arm": held("send_rejected:ik_no_convergence"),
            "right_arm": held("send_rejected:batch_rejected_by_other_arm"),
        }
    )

    assert blocked == ["left_arm", "right_arm"]
    assert "HOLD - release motion keys, then press Enter to rearm" in text
    assert "left_arm: unreachable target (ik_no_convergence)" in text
    assert "right_arm: held with the other arm (batch_rejected_by_other_arm)" in text


@pytest.mark.skipif(
    os.environ.get("XARM7_TELEOP_WINDOW_TEST") != "1",
    reason="opt-in desktop window",
)
def test_async_keyboard_capture_survives_session_shutdown(tmp_path):
    from body_integration_toolkit.teleoperators.direct_session import run_keyboard

    out = tmp_path / "async"
    run_keyboard(Experiment.load(CONFIG), out, max_ticks=11, capture_every=10)
    manifest, records = read_session(out)
    assert manifest["camera_capture"]["rendering"] == "asynchronous_snapshot"
    ticks = [row for row in records if row["type"] == "tick"]
    assert len(ticks) == 11
    captures = [row for row in ticks if row.get("camera_frames")]
    assert [row["tick"] for row in captures] == [0, 10]
    for row in captures:
        start, end = row["host_snapshot_interval_ns"]
        render_start, render_end = row["host_render_interval_ns"]
        assert start <= end <= row["host_receive_ns"]
        assert start <= render_start <= render_end
        assert set(row["camera_frames"]) == {"head_left", "head_right", "head_center"}
        for ref in row["camera_frames"].values():
            assert ref["source_time_ns"] == row["time_ns"]
            assert (out / ref["path"]).is_file()
