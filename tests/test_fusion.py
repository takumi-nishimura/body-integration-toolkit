import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from threading import Barrier

import pytest

from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.controllers.weighted_fusion import (
    Decision,
    Sample,
    WeightedFusion,
)


def controller(mode: str = "previous_target", step: float = 20.0) -> WeightedFusion:
    return WeightedFusion(
        mode=mode,
        max_age_ns=15,
        max_interval_ns=20,
        max_rotation_rad=2.0,
        max_step_m=step,
    )


def sample(operator: str, time: int, x: float | None, *, epoch: int = 0) -> Sample:
    return Sample(
        operator, epoch, time, time, time, None if x is None else Pose((x, 0, 0))
    )


def accept(c: WeightedFusion, d: Decision) -> Pose:
    assert (
        d.status == "CANDIDATE"
        and d.command_id is not None
        and d.limited_target is not None
    )
    assert c.acknowledge(d.command_id, d.limited_target)
    return d.limited_target


def test_noncommuting_world_rotations_weighted_in_the_tangent_space():
    c = controller()
    h = math.sqrt(0.5)
    measured = Pose((11, -3, 5), (0, h, 0, h))
    weights = {"a": 2.0, "b": 1.0}
    initial = {
        "a": Sample("a", 0, 0, 0, 0, Pose((1, 2, 3), (h, 0, 0, h))),
        "b": Sample("b", 0, 0, 0, 0, Pose((3, 2, 1))),
    }
    assert accept(c, c.propose(0, initial, weights, measured)) == measured
    # Rz(90) Rx(90) = xyzw (1/2, 1/2, 1/2, 1/2).
    following = {
        "a": Sample("a", 0, 1, 1, 1, Pose((4, 2, 3), (0.5, 0.5, 0.5, 0.5))),
        "b": Sample("b", 0, 1, 1, 1, Pose((3, 8, 1), (h, 0, 0, h))),
    }
    d = c.propose(1, following, weights, None)
    result = accept(c, d)
    assert d.weights == pytest.approx({"a": 2 / 3, "b": 1 / 3})
    assert d.delta_rotvec_rad == pytest.approx((math.pi / 6, 0, math.pi / 3))
    assert result.position == pytest.approx((13, -1, 5))
    half_angle = math.sqrt(5) * math.pi / 12
    s, w = math.sin(half_angle) / math.sqrt(5), math.cos(half_angle)
    assert result.quaternion_xyzw == pytest.approx((-h * s, h * w, 3 * h * s, h * w))
    payload = json.loads(json.dumps(asdict(d), allow_nan=False))
    assert payload["inputs"]["a"]["start"]["sources"][0]["sequence"] == 0
    assert payload["inputs"]["b"]["end"]["sources"][0]["sequence"] == 1


@pytest.mark.parametrize("mode", ["previous_target", "measured_pose"])
def test_reference_modes_and_vector_constraint_use_the_actual_send(mode):
    c = controller(mode, step=1)
    weights = {"a": 1.0}
    accept(c, c.propose(0, {"a": sample("a", 0, 100)}, weights, Pose()))
    d = c.propose(1, {"a": Sample("a", 0, 1, 1, 1, Pose((103, 4, 0)))}, weights, Pose())
    assert d.raw_target == Pose((3, 4, 0))
    assert d.limited_target is not None
    assert d.limited_target.position == pytest.approx((0.6, 0.8, 0))
    sent = Pose((0.3, 0.4, 0))
    assert d.command_id is not None and c.acknowledge(d.command_id, sent)
    measured = Pose((7, 8, 9))
    d = c.propose(
        2, {"a": Sample("a", 0, 2, 2, 2, Pose((102.7, 3.6, 0)))}, weights, measured
    )
    assert d.reference == (sent if mode == "previous_target" else measured)
    expected = (0, 0, 0) if mode == "previous_target" else (6.7, 7.6, 9)
    assert accept(c, d).position == pytest.approx(expected)


def test_zero_weight_operator_is_tracked_and_static_weight_changes_produce_no_motion():
    c = controller()
    a_only, b_only = {"a": 9.0, "b": 0.0}, {"a": 0.0, "b": 5.0}
    for time, a, b, weights, expected in [
        (0, 0, 100, a_only, 0),
        (1, 1, 109, a_only, 1),
        (2, 1, 109, b_only, 1),
        (3, 51, 107, b_only, -1),
    ]:
        d = c.propose(
            time,
            {"a": sample("a", time, a), "b": sample("b", time, b)},
            weights,
            Pose(),
        )
        assert accept(c, d).position == pytest.approx((expected, 0, 0))


def test_missing_optional_input_can_return_at_positive_weight_without_catch_up():
    c = controller()
    optional, both = {"a": 1.0, "b": 0.0}, {"a": 1.0, "b": 1.0}
    assert accept(c, c.propose(0, {"a": sample("a", 0, 0)}, optional, Pose())) == Pose()
    assert accept(
        c,
        c.propose(
            1, {"a": sample("a", 1, 1), "b": sample("b", 1, None)}, optional, None
        ),
    ) == Pose((1, 0, 0))
    d = c.propose(2, {"a": sample("a", 2, 2), "b": sample("b", 2, 200)}, both, None)
    assert d.inputs["b"].delta_position_m == (0.0, 0.0, 0.0)
    assert accept(c, d) == Pose((1.5, 0, 0))
    d = c.propose(3, {"a": sample("a", 3, 3), "b": sample("b", 3, 202)}, both, None)
    assert accept(c, d) == Pose((3, 0, 0))


def test_multiple_rates_late_arrival_and_ack_wait_keep_the_accepted_endpoints_fixed():
    c = controller()
    weights = {"a": 1.0, "b": 1.0}
    accept(
        c, c.propose(0, {name: sample(name, 0, 0) for name in weights}, weights, Pose())
    )
    first = c.propose(4, {"a": sample("a", 4, 4)}, weights, None)
    assert first.inputs["b"].end.method == "held" and first.limited_target == Pose(
        (2, 0, 0)
    )
    late = Sample("b", 0, 3, 3, 6, Pose((3, 0, 0)))
    waiting = c.propose(5, {"b": late}, weights, None, decision_ns=6)
    assert (waiting.status, waiting.command_id, waiting.limited_target) == (
        "PENDING",
        None,
        None,
    )
    assert waiting.pending_command_id == first.command_id
    assert not c.acknowledge(-1, Pose((99, 99, 99)))
    assert (
        c.propose(
            6,
            {name: sample(name, 10, 10) for name in weights},
            weights,
            None,
            decision_ns=10,
        ).status
        == "PENDING"
    )
    accept(c, first)

    d = c.propose(8, {}, weights, None, decision_ns=11)
    assert d.interval_start_ns == 4 and d.time_ns == 8 and d.decision_ns == 11
    assert d.inputs["b"].start == first.inputs["b"].end
    assert d.inputs["b"].end.method == "interpolated"
    assert d.inputs["a"].delta_position_m == (4, 0, 0)
    assert d.inputs["b"].delta_position_m == (8, 0, 0)
    assert accept(c, d) == Pose((8, 0, 0))
    duplicate = Sample("a", 0, 10, 12, 12, Pose((999, 0, 0)))
    assert accept(
        c, c.propose(10, {"a": duplicate}, weights, None, decision_ns=12)
    ) == Pose((10, 0, 0))
    assert accept(c, c.propose(12, {}, weights, None)) == Pose((10, 0, 0))


def test_failed_or_ambiguous_send_latches_hold_until_reset_and_rejects_old_ack():
    c = controller()
    weights = {"a": 1.0}
    accept(c, c.propose(0, {"a": sample("a", 0, 0)}, weights, Pose()))
    candidate = c.propose(1, {"a": sample("a", 1, 1)}, weights, None)
    assert candidate.command_id is not None
    assert c.acknowledge(candidate.command_id, None)
    assert not c.acknowledge(candidate.command_id, candidate.limited_target)
    blocked = c.propose(2, {"a": sample("a", 2, 10)}, weights, Pose())
    assert (blocked.status, blocked.reason, blocked.command_id) == (
        "HOLD",
        "send_unconfirmed",
        None,
    )
    assert blocked.raw_target is None and blocked.limited_target is None

    c.reset()
    measured = Pose((5, 0, 0))
    baseline = c.propose(3, {"a": sample("a", 3, 200)}, weights, measured)
    assert (
        baseline.command_id is not None and baseline.command_id > candidate.command_id
    )
    assert not c.acknowledge(candidate.command_id, Pose((99, 0, 0)))
    assert accept(c, baseline) == measured
    assert accept(c, c.propose(4, {"a": sample("a", 4, 201)}, weights, None)) == Pose(
        (6, 0, 0)
    )


@pytest.mark.parametrize(
    ("time", "second", "reason"),
    [
        (1, sample("b", 1, None), "tracking_lost"),
        (16, None, "stale_input"),
        (21, sample("b", 21, 200), "interval_too_long"),
        (1, sample("b", 1, 200, epoch=1), "epoch_changed"),
        (
            1,
            Sample("b", 0, 1, 1, 1, Pose(quaternion_xyzw=(1, 0, 0, 0))),
            "rotation_limit",
        ),
    ],
)
def test_required_input_failure_holds_shared_output_and_rearm_has_zero_increment(
    time, second, reason
):
    c = controller()
    weights = {"a": 1.0, "b": 1.0}
    accept(
        c, c.propose(0, {name: sample(name, 0, 0) for name in weights}, weights, Pose())
    )
    samples = {"a": sample("a", time, 2)}
    if second is not None:
        samples["b"] = second
    failed = c.propose(time, samples, weights, Pose())
    assert failed.status == "HOLD" and reason in failed.reason
    assert failed.command_id is None and failed.raw_target is None
    recovered = {name: sample(name, time + 1, 100) for name in weights}
    assert c.propose(time + 1, recovered, weights, Pose()).command_id is None
    c.reset()
    assert accept(c, c.propose(time + 1, recovered, weights, Pose((12, 0, 0)))) == Pose(
        (12, 0, 0)
    )


def test_missing_measurement_in_measured_mode_does_not_fall_back():
    c = controller("measured_pose")
    weights = {"a": 1.0}
    accept(c, c.propose(0, {"a": sample("a", 0, 0)}, weights, Pose()))
    d = c.propose(1, {"a": sample("a", 1, 1)}, weights, None)
    assert (d.status, d.reason, d.command_id, d.reference) == (
        "HOLD",
        "missing_measurement",
        None,
        None,
    )


def test_optional_tracking_break_while_pending_seeds_one_new_baseline():
    c = controller()
    optional, both = {"a": 1.0, "b": 0.0}, {"a": 1.0, "b": 1.0}
    baseline = c.propose(
        0, {name: sample(name, 0, 0) for name in both}, optional, Pose()
    )
    assert c.propose(1, {"b": sample("b", 1, None)}, optional, None).status == "PENDING"
    accept(c, baseline)
    returned = c.propose(
        2, {"a": sample("a", 2, 2), "b": sample("b", 2, 100)}, both, None
    )
    assert returned.inputs["b"].delta_position_m == (0, 0, 0)
    assert accept(c, returned) == Pose((1, 0, 0))


@pytest.mark.parametrize("b_weight", [0.0, 1.0])
def test_staleness_observed_while_pending_survives_a_fresh_packet_before_the_next_command(
    b_weight,
):
    c = controller()
    weights = {"a": 1.0, "b": b_weight}
    baseline = c.propose(
        0, {name: sample(name, 0, 0) for name in weights}, weights, Pose()
    )
    expired = c.propose(16, {"a": sample("a", 16, 1)}, weights, None)
    assert expired.command_id is None
    accept(c, baseline)
    returned = c.propose(
        17,
        {"a": sample("a", 17, 2), "b": sample("b", 17, 100)},
        {"a": 1.0, "b": 1.0},
        Pose(),
    )
    if b_weight:
        assert returned.status == "HOLD" and "stale_input" in returned.reason
    else:
        assert accept(c, returned) == Pose((1, 0, 0))


def test_quaternion_sign_and_duplicate_logical_tick_cannot_reapply_a_rotation():
    c = controller()
    weights = {"a": 1.0}
    measured = Pose((4, 5, 6), (0, 1, 0, 0))
    baseline = c.propose(
        0,
        {"a": Sample("a", 0, 0, 0, 0, Pose(quaternion_xyzw=(1, 0, 0, 0)))},
        weights,
        measured,
    )
    accept(c, baseline)
    assert c.propose(0, {}, weights, None).command_id is None
    sign_flip = Sample("a", 0, 1, 1, 1, Pose(quaternion_xyzw=(-1, 0, 0, 0)))
    following = c.propose(1, {"a": sign_flip}, weights, None)
    assert following.delta_rotvec_rad == pytest.approx((0, 0, 0))
    assert accept(c, following) == measured


def test_overlapping_proposals_for_one_tick_issue_one_command():
    c = controller()
    weights = {f"op{i}": 1.0 for i in range(128)}
    accept(c, c.propose(0, {op: sample(op, 0, 0) for op in weights}, weights, Pose()))
    samples = {op: sample(op, 1, 1) for op in weights}
    start = Barrier(4)

    def propose_once(_: int) -> Decision:
        start.wait(timeout=5)
        return c.propose(1, samples, weights, None)

    with ThreadPoolExecutor(max_workers=4) as workers:
        decisions = list(workers.map(propose_once, range(4)))
    assert sorted(d.status for d in decisions) == [
        "CANDIDATE",
        "PENDING",
        "PENDING",
        "PENDING",
    ]


@pytest.mark.parametrize(
    "weights", [{}, {"a": 0}, {"a": -1}, {"a": math.inf}, {"a": math.nan}]
)
def test_invalid_weights_are_a_configuration_error(weights):
    c = controller()
    with pytest.raises(ValueError, match="weight"):
        c.propose(0, {"a": sample("a", 0, 0)}, weights, Pose())
    assert accept(c, c.propose(0, {"a": sample("a", 0, 0)}, {"a": 1}, Pose())) == Pose()


def test_only_an_explicit_zero_weight_makes_a_missing_source_optional():
    c = controller()
    d = c.propose(0, {"a": sample("a", 0, 0)}, {"a": 1e300, "b": 1e-300}, Pose())
    assert (d.status, d.reason, d.command_id) == ("HOLD", "missing_input:b", None)


def test_rebase_while_pending_baselines_once_and_preserves_following_motion():
    c = controller()
    weights = {"a": 1.0}
    accept(c, c.propose(0, {"a": sample("a", 0, 0, epoch=0)}, weights, Pose()))
    pending = c.propose(1, {"a": sample("a", 1, 1, epoch=0)}, weights, None)
    assert pending.command_id is not None

    c.note_input_rebase("a")
    rebased = c.propose(
        2, {"a": sample("a", 2, 100, epoch=1)}, weights, Pose((-4, 0, 0))
    )
    assert rebased.status == "PENDING"
    assert rebased.inputs["a"].reason == "baseline"
    assert rebased.inputs["a"].delta_position_m == (0.0, 0.0, 0.0)

    assert pending.limited_target is not None
    assert c.acknowledge(pending.command_id, pending.limited_target)
    following = c.propose(
        3, {"a": sample("a", 3, 101, epoch=1)}, weights, Pose((-4, 0, 0))
    )
    assert following.inputs["a"].reason == "increment"
    assert following.inputs["a"].delta_position_m == (1.0, 0.0, 0.0)
    assert following.reference == pending.limited_target
    assert accept(c, following) == Pose((2, 0, 0))


def test_all_rebased_inputs_keep_weights_and_previous_target_when_measured_lags():
    c = controller()
    weights = {"a": 1.0, "b": 1.0}
    accept(
        c,
        c.propose(
            0,
            {"a": sample("a", 0, 0, epoch=0), "b": sample("b", 0, 10, epoch=0)},
            weights,
            Pose(),
        ),
    )
    accepted = accept(
        c,
        c.propose(
            1,
            {"a": sample("a", 1, 1, epoch=0), "b": sample("b", 1, 11, epoch=0)},
            weights,
            None,
        ),
    )
    assert accepted == Pose((1, 0, 0))

    c.note_input_rebase("a")
    c.note_input_rebase("b")
    lagging_measurement = Pose()
    rebased = c.propose(
        2,
        {"a": sample("a", 2, 100, epoch=1), "b": sample("b", 2, 200, epoch=1)},
        weights,
        lagging_measurement,
    )

    assert rebased.status == "CANDIDATE"
    assert rebased.weights == {"a": 0.5, "b": 0.5}
    assert rebased.reference == accepted
    assert rebased.delta_position_m == (0.0, 0.0, 0.0)
    assert rebased.limited_target == accepted


def test_rebase_does_not_unblock_an_unrelated_hold():
    c = controller()
    weights = {"a": 1.0}
    accept(c, c.propose(0, {"a": sample("a", 0, 0, epoch=0)}, weights, Pose()))
    failed = c.propose(1, {"a": sample("a", 1, 1, epoch=0)}, weights, None)
    assert failed.command_id is not None
    assert c.acknowledge(failed.command_id, None, outcome="unknown")

    c.note_input_rebase("a")
    blocked = c.propose(2, {"a": sample("a", 2, 100, epoch=1)}, weights, Pose())

    assert blocked.status == "HOLD"
    assert blocked.reason == "send_unknown"
    assert blocked.command_id is None


def test_calibration_does_not_excuse_positive_loss_but_zero_weight_is_optional():
    c = controller()
    weights = {"a": 1.0, "b": 0.0}
    accept(
        c,
        c.propose(
            0,
            {"a": sample("a", 0, 0, epoch=0), "b": sample("b", 0, 10, epoch=0)},
            weights,
            Pose(),
        ),
    )
    c.note_input_rebase("a")
    c.note_input_rebase("b")
    lost = c.propose(
        1,
        {"a": sample("a", 1, None, epoch=1), "b": sample("b", 1, None, epoch=1)},
        weights,
        Pose(),
    )
    assert lost.status == "HOLD"
    assert lost.reason == "tracking_lost:a"

    optional = controller()
    accept(
        optional,
        optional.propose(
            0,
            {"a": sample("a", 0, 0, epoch=0), "b": sample("b", 0, 10, epoch=0)},
            weights,
            Pose(),
        ),
    )
    optional.note_input_rebase("b")
    moved = optional.propose(
        1,
        {"a": sample("a", 1, 1, epoch=0), "b": sample("b", 1, None, epoch=1)},
        weights,
        None,
    )
    assert moved.status == "CANDIDATE"
    assert moved.delta_position_m == (1.0, 0.0, 0.0)


def test_delayed_rebase_generation_does_not_block_unaffected_input_motion():
    c = controller()
    weights = {"a": 1.0, "b": 1.0}
    accept(
        c,
        c.propose(
            0,
            {"a": sample("a", 0, 0, epoch=0), "b": sample("b", 0, 10, epoch=0)},
            weights,
            Pose(),
        ),
    )

    c.note_input_rebase("a")
    delayed = c.propose(1, {"b": sample("b", 1, 11, epoch=0)}, weights, Pose())
    assert delayed.status == "CANDIDATE"
    assert delayed.inputs["a"].delta_position_m == (0.0, 0.0, 0.0)
    assert delayed.delta_position_m == (0.5, 0.0, 0.0)
    accept(c, delayed)

    arrived = c.propose(
        2,
        {"a": sample("a", 2, 100, epoch=1), "b": sample("b", 2, 12, epoch=0)},
        weights,
        Pose(),
    )
    assert arrived.status == "CANDIDATE"
    assert arrived.inputs["a"].reason == "baseline"
    assert arrived.inputs["a"].delta_position_m == (0.0, 0.0, 0.0)
    assert arrived.inputs["b"].delta_position_m == (1.0, 0.0, 0.0)
    assert arrived.delta_position_m == (0.5, 0.0, 0.0)


def realtime_controller() -> WeightedFusion:
    return WeightedFusion(
        mode="previous_target",
        max_age_ns=20_000_000,
        max_interval_ns=30_000_000,
        max_rotation_rad=0.1,
        max_step_m=0.004,
    )


def test_retriable_rejections_refresh_the_watchdog_for_one_second():
    c = realtime_controller()
    weights = {"a": 1.0}
    accept(c, c.propose(0, {"a": sample("a", 0, 0)}, weights, Pose()))

    for tick in range(1, 101):
        time_ns = tick * 10_000_000
        decision = c.propose(time_ns, {"a": sample("a", time_ns, tick)}, weights, None)
        assert decision.status == "CANDIDATE"
        assert decision.command_id is not None
        assert c.acknowledge(
            decision.command_id,
            None,
            outcome="rejected",
            reason="path_clearance_violation",
            settled_time_ns=time_ns,
        )


def test_late_retriable_settlement_starts_the_watchdog_at_settlement_time():
    c = realtime_controller()
    weights = {"a": 1.0}
    accept(c, c.propose(0, {"a": sample("a", 0, 0)}, weights, Pose()))
    pending = c.propose(10_000_000, {"a": sample("a", 10_000_000, 1)}, weights, None)
    assert pending.command_id is not None
    while_pending = c.propose(
        25_000_000, {"a": sample("a", 25_000_000, 1.5)}, weights, None
    )
    assert while_pending.status == "PENDING"
    assert c.acknowledge(
        pending.command_id,
        None,
        outcome="rejected",
        reason="path_clearance_violation",
        settled_time_ns=25_000_000,
    )

    decision = c.propose(45_000_000, {"a": sample("a", 45_000_000, 2)}, weights, None)

    assert decision.status == "CANDIDATE"
    assert decision.reason != "interval_too_long"


def test_unsettled_pending_command_still_trips_the_interval_watchdog():
    c = realtime_controller()
    weights = {"a": 1.0}
    accept(c, c.propose(0, {"a": sample("a", 0, 0)}, weights, Pose()))
    pending = c.propose(10_000_000, {"a": sample("a", 10_000_000, 1)}, weights, None)
    assert pending.status == "CANDIDATE"

    stalled = c.propose(50_000_000, {"a": sample("a", 50_000_000, 2)}, weights, None)

    assert stalled.status == "HOLD"
    assert stalled.reason == "interval_too_long"


def test_full_retriable_rejection_reanchors_input_and_reverse_responds_immediately():
    c = controller()
    weights = {"a": 1.0}
    accept(c, c.propose(0, {"a": sample("a", 0, 0)}, weights, Pose()))

    for tick in range(1, 6):
        decision = c.propose(tick, {"a": sample("a", tick, tick)}, weights, None)
        assert decision.status == "CANDIDATE"
        assert decision.delta_position_m == pytest.approx((1.0, 0.0, 0.0))
        assert decision.command_id is not None
        assert c.acknowledge(
            decision.command_id,
            None,
            outcome="rejected",
            reason="path_clearance_violation",
        )

    reversal = c.propose(6, {"a": sample("a", 6, 4)}, weights, None)

    assert reversal.status == "CANDIDATE"
    assert reversal.delta_position_m == pytest.approx((-1.0, 0.0, 0.0))
    assert reversal.limited_target == Pose((-1.0, 0.0, 0.0))
