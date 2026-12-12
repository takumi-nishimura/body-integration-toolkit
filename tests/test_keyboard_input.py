import json
from dataclasses import asdict
from math import inf, nan, pi, sqrt

import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.controllers.weighted_fusion import WeightedFusion
from body_integration_toolkit.runtime import samples_for_controller
from body_integration_toolkit.scenario import retarget
from body_integration_toolkit.teleoperators.keyboard_input import KeyboardInput

LEFT, RIGHT = "left_arm", "right_arm"
ARMS = (RIGHT, LEFT)
PERIOD = 100_000_000
ZERO = (0.0, 0.0, 0.0)


def poses_at(keyboard, tick, period=PERIOD):
    samples = keyboard.sample(tick=tick, time_ns=tick * period, period_ns=period)
    return {arm: Pose(**samples[arm]["A"]["pose"]) for arm in ARMS}


def test_independent_keyboard_banks_drive_the_common_controller():
    keyboard = KeyboardInput(ARMS, operator_id="driver")
    controllers = {
        arm: WeightedFusion(
            max_age_ns=PERIOD, max_interval_ns=PERIOD, max_rotation_rad=1, max_step_m=1
        )
        for arm in ARMS
    }
    measured = Pose((0.4, 0.1, 0.2))
    # Add right downward motion while left forward motion is still held.
    for tick, (events, left_dx, right_dz) in enumerate(
        [
            ([("W", True)], 0, 0),
            ([], 0.01, 0),
            ([("U", True)], 0.01, -0.01),
            ([("W", False)], 0, -0.01),
            ([("U", False)], 0, 0),
        ]
    ):
        for key, pressed in events:
            keyboard.handle_key(key, pressed)
        now = tick * PERIOD
        samples = keyboard.sample(tick=tick, time_ns=now, period_ns=PERIOD)
        assert set(samples) == set(ARMS)
        # Replay retargets the recorded raw poses before feeding the controller.
        recorded = json.loads(json.dumps(samples, allow_nan=False))
        mapped = retarget(recorded, {"driver": {}})
        for arm, controller in controllers.items():
            if tick == 0:
                assert samples[arm] == {
                    "driver": {
                        "operator_id": "driver",
                        "source_epoch": 0,
                        "sequence": 0,
                        "session_time_ns": now,
                        "available_time_ns": now,
                        "pose": asdict(Pose()),
                    }
                }
            decision = controller.propose(
                now, samples_for_controller(mapped[arm]), {"driver": 1}, measured
            )
            assert decision.status == "CANDIDATE"
            expected = (left_dx, 0, 0) if arm == LEFT else (0, 0, right_dz)
            assert decision.delta_position_m == pytest.approx(expected)
            assert decision.delta_rotvec_rad == pytest.approx(ZERO)
            assert (
                decision.command_id is not None and decision.limited_target is not None
            )
            if tick == 0:
                assert decision.limited_target == measured
            assert controller.acknowledge(decision.command_id, decision.limited_target)


@pytest.mark.parametrize(
    ("left_key", "right_key", "direction"),
    [
        ("w", "i", (1, 0, 0)),
        ("s", "k", (-1, 0, 0)),
        ("a", "j", (0, 1, 0)),
        ("d", "l", (0, -1, 0)),
        ("e", "o", (0, 0, 1)),
        ("q", "u", (0, 0, -1)),
    ],
)
@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("shift", [False, True], ids=["translate", "rotate"])
def test_each_key_moves_only_its_own_arm(left_key, right_key, direction, arm, shift):
    keyboard = KeyboardInput(ARMS)
    poses_at(keyboard, 0)
    keyboard.handle_key("SHIFT", shift)
    keyboard.handle_key(left_key if arm == LEFT else right_key, True)
    poses = poses_at(keyboard, 1)
    assert poses[RIGHT if arm == LEFT else LEFT] == Pose()
    assert poses[arm].position == pytest.approx(
        ZERO if shift else tuple(0.01 * v for v in direction)
    )
    rotvec = Rotation.from_quat(poses[arm].quaternion_xyzw).as_rotvec()
    assert rotvec == pytest.approx(
        tuple(0.05 * v for v in direction) if shift else ZERO
    )


@pytest.mark.parametrize("shift", [False, True])
def test_diagonals_normalize_per_arm_after_opposite_keys_cancel(shift):
    keyboard = KeyboardInput(ARMS)
    poses_at(keyboard, 0)
    keyboard.handle_key("SHIFT", shift)
    for key in "WAEIKJU":
        keyboard.handle_key(key, True)
    poses = poses_at(keyboard, 1)
    for arm, direction in [(LEFT, (1, 1, 1)), (RIGHT, (0, 1, -1))]:
        pose = poses[arm]
        vector = (
            Rotation.from_quat(pose.quaternion_xyzw).as_rotvec()
            if shift
            else pose.position
        )
        length = sqrt(3) if arm == LEFT else sqrt(2)
        step = 0.05 if shift else 0.01
        assert vector == pytest.approx(tuple(step * v / length for v in direction))


def test_shift_applies_rotations_about_torso_axes_and_focus_loss_stops_both_banks():
    keyboard = KeyboardInput(ARMS, angular_speed_rad_s=pi / 2)
    second = 1_000_000_000
    poses_at(keyboard, 0, second)
    for key in ("shift", "W", "U"):
        keyboard.handle_key(key, True)
    poses_at(keyboard, 1, second)
    keyboard.handle_key("W", False)
    keyboard.handle_key("E", True)
    turned = poses_at(keyboard, 2, second)
    # Rz(90 degrees) after Rx(90 degrees), both in torso axes.
    assert turned[LEFT].quaternion_xyzw == pytest.approx((0.5, 0.5, 0.5, 0.5))
    keyboard.clear_held()
    assert poses_at(keyboard, 3, second) == turned
    keyboard.handle_key("W", True)
    resumed = poses_at(keyboard, 4, second)
    assert resumed[LEFT].position == pytest.approx((0.1, 0, 0))
    assert resumed[LEFT].quaternion_xyzw == pytest.approx(turned[LEFT].quaternion_xyzw)
    assert resumed[RIGHT] == turned[RIGHT]


def test_repeats_retries_and_delays_integrate_only_one_nominal_period():
    keyboard = KeyboardInput(ARMS)
    for key in "123RF":
        keyboard.handle_key(key, True)
    assert poses_at(keyboard, 4) == poses_at(keyboard, 5) == dict.fromkeys(ARMS, Pose())
    keyboard.handle_key("E", True)
    keyboard.handle_key("E", True)
    first = keyboard.sample(tick=6, time_ns=6 * PERIOD, period_ns=PERIOD)
    keyboard.handle_key("I", True)
    duplicate = keyboard.sample(tick=6, time_ns=9 * PERIOD, period_ns=PERIOD)
    assert duplicate == first
    assert first[LEFT]["A"]["pose"]["position"] == pytest.approx((0, 0, 0.01))
    assert first[LEFT]["A"]["sequence"] == 6
    assert (
        first[LEFT]["A"]["available_time_ns"]
        == first[LEFT]["A"]["session_time_ns"]
        == 6 * PERIOD
    )
    late = poses_at(keyboard, 100)
    assert late[LEFT].position == pytest.approx((0, 0, 0.02))
    assert late[RIGHT].position == pytest.approx((0.01, 0, 0))
    keyboard.handle_key("E", False)
    assert poses_at(keyboard, 101)[LEFT] == late[LEFT]


def test_observed_intervals_use_active_speed_once_and_report_held_banks():
    keyboard = KeyboardInput(ARMS, linear_speed_m_s=0.125, angular_speed_rad_s=0.75)
    poses_at(keyboard, 0)
    keyboard.handle_key("W", True)
    keyboard.handle_key("L", True)
    assert keyboard.status_text() == "Left [W]    Right [L]    Translation 0.125 m/s"
    tick = {"tick": 1, "time_ns": PERIOD, "period_ns": PERIOD}
    first = keyboard.sample(**tick, elapsed_ns=32_000_000)
    assert first[LEFT]["A"]["pose"]["position"] == pytest.approx((0.004, 0, 0))
    assert first[RIGHT]["A"]["pose"]["position"] == pytest.approx((0, -0.004, 0))
    keyboard.handle_key("SHIFT", True)
    assert keyboard.sample(**tick, elapsed_ns=12_000_000) == first
    assert keyboard.status_text() == "Left [W]    Right [L]    Rotation 0.75 rad/s"
    keyboard.clear_held()
    assert keyboard.status_text() == "Left [-]    Right [-]    Translation 0.125 m/s"


@pytest.mark.parametrize(
    "arms", [(), (LEFT,), (RIGHT, RIGHT), (LEFT, "foo"), (*ARMS, LEFT)]
)
def test_requires_both_canonical_arm_ids(arms):
    with pytest.raises(ValueError):
        KeyboardInput(arms)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"operator_id": ""},
        {"linear_speed_m_s": -1},
        {"linear_speed_m_s": nan},
        {"angular_speed_rad_s": 0},
        {"angular_speed_rad_s": inf},
    ],
)
def test_rejects_invalid_operator_or_speed(kwargs):
    with pytest.raises(ValueError):
        KeyboardInput(ARMS, **kwargs)


@pytest.mark.parametrize(
    ("tick", "time_ns", "period_ns"),
    [(-1, 10, 1), (2.5, 10, 1), (3, -1, 1), (3, 10, 0), (1, 10, 1), (3, 1, 1)],
)
def test_invalid_tick_or_timing_cannot_advance_the_stream(tick, time_ns, period_ns):
    keyboard = KeyboardInput(ARMS)
    keyboard.sample(tick=2, time_ns=2, period_ns=1)
    keyboard.handle_key("E", True)
    with pytest.raises(ValueError):
        keyboard.sample(tick=tick, time_ns=time_ns, period_ns=period_ns)
    assert poses_at(keyboard, 3)[LEFT].position == pytest.approx((0, 0, 0.01))


def test_gripper_keys_integrate_bounded_opening_independently_without_repeats():
    keyboard = KeyboardInput(
        ARMS,
        grippers=ARMS,
        gripper_speed_fraction_s=0.4,
        initial_opening_fractions={LEFT: 0.5, RIGHT: 0.5},
    )
    keyboard.sample(tick=0, time_ns=0, period_ns=PERIOD)
    for key in ("R", "H", "W", "O"):
        keyboard.handle_key(key, True)
        keyboard.handle_key(key, True)
    first = keyboard.sample(tick=1, time_ns=PERIOD, period_ns=PERIOD)
    assert first[LEFT]["A"]["gripper"]["opening_fraction"] == pytest.approx(0.54)
    assert first[LEFT]["A"]["gripper"]["intent"] == "open"
    assert first[RIGHT]["A"]["gripper"]["opening_fraction"] == pytest.approx(0.46)
    assert first[RIGHT]["A"]["gripper"]["intent"] == "close"
    assert first[LEFT]["A"]["pose"]["position"][0] == pytest.approx(0.01)
    assert first[RIGHT]["A"]["pose"]["position"][2] == pytest.approx(0.01)
    assert "Left [W R] grip 0.54" in keyboard.status_text()
    assert "Right [O H] grip 0.46" in keyboard.status_text()
    retry = keyboard.sample(tick=1, time_ns=PERIOD, period_ns=PERIOD)
    assert retry == first
    keyboard.handle_key("F", True)
    keyboard.handle_key("Y", True)
    cancelled = keyboard.sample(tick=2, time_ns=2 * PERIOD, period_ns=PERIOD)
    assert cancelled[LEFT]["A"]["gripper"]["opening_fraction"] == pytest.approx(0.54)
    assert cancelled[RIGHT]["A"]["gripper"]["opening_fraction"] == pytest.approx(0.46)
    assert cancelled[LEFT]["A"]["gripper"]["intent"] == "hold"
    keyboard.clear_held()
    keyboard.handle_key("F", True)
    for tick in range(3, 18):
        closed = keyboard.sample(tick=tick, time_ns=tick * PERIOD, period_ns=PERIOD)
    assert closed[LEFT]["A"]["gripper"]["opening_fraction"] == 0
    keyboard.handle_key("F", False)
    assert (
        keyboard.sample(tick=18, time_ns=18 * PERIOD, period_ns=PERIOD)[LEFT]["A"][
            "gripper"
        ]["opening_fraction"]
        == 0
    )


def test_gripper_rate_depends_on_elapsed_time_not_input_cadence():
    keyboard = KeyboardInput(
        ARMS,
        grippers=ARMS,
        gripper_speed_fraction_s=0.4,
        initial_opening_fractions={LEFT: 0.5, RIGHT: 0.5},
    )
    keyboard.sample(tick=0, time_ns=0, period_ns=100_000_000)
    keyboard.handle_key("R", True)
    fast = keyboard.sample(
        tick=1, time_ns=50_000_000, period_ns=100_000_000, elapsed_ns=50_000_000
    )
    assert fast[LEFT]["A"]["gripper"]["opening_fraction"] == pytest.approx(0.52)
    slow = keyboard.sample(
        tick=2, time_ns=250_000_000, period_ns=100_000_000, elapsed_ns=200_000_000
    )
    assert slow[LEFT]["A"]["gripper"]["opening_fraction"] == pytest.approx(0.60)
    keyboard.handle_key("R", False)
    keyboard.handle_key("R", True)
    repeated = keyboard.sample(
        tick=3, time_ns=300_000_000, period_ns=100_000_000, elapsed_ns=50_000_000
    )
    assert repeated[LEFT]["A"]["gripper"]["opening_fraction"] == pytest.approx(0.62)
