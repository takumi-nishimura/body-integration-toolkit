import math

import pytest

from body_integration_toolkit.workflow.sample_alignment import (
    Endpoint,
    Sample,
    SampleHistory,
)
from body_integration_toolkit.contracts import Pose


def test_sample_rejects_unknown_availability_instead_of_using_capture_as_arrival():
    with pytest.raises(TypeError):
        Sample("a", 0, 1, 10, float("nan"), Pose())  # ty: ignore[invalid-argument-type]


def align(
    history: SampleHistory,
    time: int,
    decision: int,
    previous: Endpoint | None = None,
    *,
    age: int = 20,
    interval: int = 20,
    rotation: float = math.pi,
) -> Endpoint:
    return history.align(
        time,
        decision,
        previous=previous,
        max_age_ns=age,
        max_interval_ns=interval,
        max_rotation_rad=rotation,
    )


def test_delayed_decision_interpolates_only_arrived_supports_at_nanosecond_precision():
    history = SampleHistory()
    origin = 2**62
    left = Sample("a", 1, 8, origin, origin + 1, Pose())
    right = Sample("a", 1, 9, origin + 8, origin + 10, Pose((8, 0, 0), (0, 0, 1, 0)))
    history.add(left)
    history.add(right)

    held = align(history, origin + 2, origin + 9)
    assert (held.method, held.pose, held.sources, held.age_ns) == (
        "held",
        left.pose,
        (left,),
        2,
    )
    end = align(history, origin + 2, origin + 10)
    assert end.method == "interpolated"
    assert end.sources == (left, right)
    assert end.pose is not None
    assert end.pose.position == pytest.approx((2, 0, 0))
    assert end.pose.quaternion_xyzw == pytest.approx(
        (0, 0, math.sin(math.pi / 8), math.cos(math.pi / 8))
    )


def test_duplicate_and_reordered_delivery_preserve_identity_and_fixed_endpoint():
    history = SampleHistory()
    left = Sample("a", 0, 0, 0, 0, Pose())
    right = Sample("a", 0, 2, 10, 10, Pose((10, 0, 0)))
    history.add(left)
    history.add(right)
    start = align(history, 5, 10)
    late = Sample("a", 0, 1, 6, 11, Pose((2, 0, 0)))
    history.add(late)
    history.add(Sample("a", 0, 2, 12, 12, Pose((77, 0, 0))))
    end = align(history, 8, 12, start)

    assert start.pose == Pose((5, 0, 0))
    assert start.sources == (left, right)
    assert end.pose == Pose((6, 0, 0))
    assert end.sources == (late, right)
    assert not end.reason


def test_exact_and_held_freshness_checked_at_decision_and_future_capture_excluded():
    history = SampleHistory()
    sample = Sample("a", 0, 1, 10, 8, Pose())
    history.add(sample)
    assert align(history, 8, 8).pose is None
    assert align(history, 10, 20, age=10).method == "exact"
    assert align(history, 20, 20, age=10).method == "held"
    assert align(history, 10, 21, age=10).reason == "stale_input"
    assert align(history, 20, 21, age=10).reason == "stale_input"


def test_invalid_sample_and_long_gap_separate_tracking_segments():
    history = SampleHistory()
    history.add(Sample("a", 0, 4, 0, 0, Pose()))
    start = align(history, 0, 0)
    history.add(Sample("a", 0, 5, 2, 2, None))
    history.add(Sample("a", 0, 6, 4, 4, Pose((1, 0, 0))))
    assert align(history, 3, 4).reason == "tracking_lost"
    recovered = align(history, 4, 4, start)
    assert recovered.pose == Pose((1, 0, 0))
    assert recovered.reason == "tracking_lost"
    history.add(Sample("a", 0, 7, 15, 15, Pose((12, 0, 0))))
    assert align(history, 5, 15, recovered, interval=10).method == "held"
    assert align(history, 15, 15, recovered, interval=10).reason == "source_gap"


def test_epoch_changes_only_when_observable_and_old_packets_cannot_restore_it():
    history = SampleHistory()
    old = Sample("a", 1, 80, 2, 2, Pose())
    new = Sample("a", 2, 0, 4, 8, Pose((100, 0, 0)))
    history.add(old)
    history.add(new)
    start = align(history, 5, 6)
    assert start.sources == (old,)
    assert align(history, 6, 8, start).reason == "epoch_changed"
    history.add(Sample("a", 1, 81, 9, 9, Pose()))
    assert align(history, 9, 9).sources == (new,)


def test_rotation_limit_is_checked_even_on_interpolation_supports():
    history = SampleHistory()
    history.add(Sample("a", 1, 0, 0, 0, Pose()))
    history.add(Sample("a", 1, 1, 10, 10, Pose(quaternion_xyzw=(1, 0, 0, 0))))
    assert align(history, 1, 10, rotation=1).reason == "rotation_limit"


def test_overwritten_history_does_not_hide_breaks_during_an_outstanding_interval():
    history = SampleHistory()
    history.add(Sample("a", 0, 0, 0, 0, Pose()))
    start = align(history, 0, 0)
    for sequence in range(1, 201):
        history.add(
            Sample(
                "a", 0, sequence, sequence, sequence, None if sequence == 1 else Pose()
            )
        )
        history.advance(sequence)
    history.add(Sample("a", 0, 0, 201, 201, Pose((123, 0, 0))))
    end = align(history, 201, 201, start)
    assert end.pose == Pose()
    assert end.reason == "history_overrun"
