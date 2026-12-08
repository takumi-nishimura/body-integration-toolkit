import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_integration_toolkit.clocks import ClockMapping, ClockRegistry
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.bodies.frames import (
    FrameError,
    FrameStore,
    Transform,
    store_from_config,
    transform_between,
    transform_pose,
)
from body_integration_toolkit.geometry import compose

Z90 = tuple(Rotation.from_euler("z", 90, degrees=True).as_quat())


def static(parent, child, pose, authority="calibration", revision="r1"):
    return Transform(
        parent_frame=parent,
        child_frame=child,
        pose=pose,
        authority=authority,
        revision=revision,
    )


def timed(parent, child, pose, time_ns, available_ns, **kwargs):
    return Transform(
        parent_frame=parent,
        child_frame=child,
        pose=pose,
        authority=kwargs.pop("authority", "calibration"),
        revision=kwargs.pop("revision", "r1"),
        time_ns=time_ns,
        available_time_ns=available_ns,
        **kwargs,
    )


def test_static_tree_transforms_positions_rotations_and_inverse_paths():
    store = FrameStore()
    store.add(static("world", "input", Pose((0, 0, 0), Z90), revision="mount-r1"))
    store.add(static("world", "other", Pose((2, 0, 0)), revision="other-r1"))

    rotated = transform_pose(
        store,
        Pose((1, 0, 0)),
        reference_frame="input",
        control_frame="world",
        time_ns=0,
        decision_ns=0,
    )
    np.testing.assert_allclose(rotated.pose.position, [0, 1, 0], atol=1e-12)
    assert rotated.uses[0]["revision"] == "mount-r1"
    assert rotated.uses[0]["direction"] == "direct"

    across = transform_pose(
        store,
        Pose(),
        reference_frame="input",
        control_frame="other",
        time_ns=0,
        decision_ns=0,
    )
    recovered = transform_pose(
        store,
        across.pose,
        reference_frame="other",
        control_frame="input",
        time_ns=0,
        decision_ns=0,
    )
    np.testing.assert_allclose(recovered.pose.position, [0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(
        recovered.pose.quaternion_xyzw, Pose().quaternion_xyzw, atol=1e-12
    )
    assert {use["direction"] for use in across.uses} == {"direct", "inverse"}

    backward, uses = transform_between(store, "world", "input", 0, 0)
    np.testing.assert_allclose(
        compose(backward, rotated.pose).position, [1, 0, 0], atol=1e-12
    )
    assert uses[0]["direction"] == "inverse"


def test_dynamic_transform_selection_never_uses_a_future_arrival():
    store = FrameStore()
    store.add(
        timed(
            "world",
            "input",
            Pose(),
            10,
            10,
            valid_start_ns=10,
            valid_end_ns=20,
            revision="r1",
        )
    )
    store.add(
        timed(
            "world",
            "input",
            Pose((10, 0, 0)),
            20,
            30,
            valid_start_ns=20,
            revision="r2",
        )
    )

    early = transform_pose(
        store,
        Pose(),
        reference_frame="input",
        control_frame="world",
        time_ns=15,
        decision_ns=15,
    )
    assert early.uses[0]["revision"] == "r1"

    # r2 is timestamped at 20 but arrives at 30. At decision 25 it must not
    # resurrect or replace the expired r1 calibration.
    with pytest.raises(FrameError) as expired:
        transform_pose(
            store,
            Pose(),
            reference_frame="input",
            control_frame="world",
            time_ns=20,
            decision_ns=25,
        )
    assert expired.value.reason == "transform_expired"

    arrived = transform_pose(
        store,
        Pose(),
        reference_frame="input",
        control_frame="world",
        time_ns=20,
        decision_ns=30,
    )
    assert arrived.uses[0]["revision"] == "r2"
    np.testing.assert_allclose(arrived.pose.position, [10, 0, 0])


def test_unknown_missing_and_not_yet_available_transforms_are_distinct():
    store = FrameStore()
    with pytest.raises(FrameError) as unknown:
        transform_between(store, "absent", "world", 0, 0)
    assert unknown.value.reason == "unknown_frame"

    store.add(timed("world", "input", Pose(), 10, 20, valid_start_ns=10))
    with pytest.raises(FrameError) as missing:
        transform_pose(
            store,
            Pose(),
            reference_frame="input",
            control_frame="world",
            time_ns=5,
            decision_ns=20,
        )
    assert missing.value.reason == "missing_transform"

    with pytest.raises(FrameError) as future:
        transform_pose(
            store,
            Pose(),
            reference_frame="input",
            control_frame="world",
            time_ns=10,
            decision_ns=10,
        )
    assert future.value.reason == "transform_not_yet_available"


def test_conflicting_parents_authorities_and_same_time_records_are_rejected():
    store = FrameStore()
    store.add(static("world", "input", Pose(), authority="one"))
    with pytest.raises(FrameError) as parent:
        store.add(static("other-root", "input", Pose(), authority="one"))
    assert parent.value.reason == "conflicting_frame_parent"

    with pytest.raises(FrameError) as authority:
        store.add(
            timed("world", "input", Pose(), 1, 1, authority="two", revision="other")
        )
    assert authority.value.reason == "conflicting_transform_authority"
    with pytest.raises(FrameError) as duplicate_static:
        store.add(static("world", "input", Pose(), authority="one", revision="copy"))
    assert duplicate_static.value.reason == "conflicting_transform"

    competing = FrameStore()
    competing.add(timed("world", "input", Pose(), 1, 1, revision="a"))
    with pytest.raises(FrameError) as collision:
        competing.add(timed("world", "input", Pose((1, 0, 0)), 1, 1, revision="b"))
    assert collision.value.reason == "conflicting_transform"


def test_configured_dynamic_transform_preserves_source_clock_provenance():
    registry = ClockRegistry("session")
    registry.add(
        ClockMapping(
            source_clock_id="tracker",
            target_clock_id="session",
            offset_ns=100,
            uncertainty_ns=5,
            revision="sync-r1",
        )
    )
    store = store_from_config(
        {
            "dynamic": [
                {
                    "parent_frame": "world",
                    "child_frame": "input",
                    "pose": {"position": [1, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]},
                    "authority": "calibration/input",
                    "revision": "mount-r1",
                    "time_ns": 10,
                    "clock_id": "tracker",
                    "available_time_ns": 12,
                    "available_clock_id": "tracker",
                    "valid_start_ns": 10,
                    "valid_end_ns": 20,
                }
            ]
        },
        registry,
    )

    transformed = transform_pose(
        store,
        Pose(),
        reference_frame="input",
        control_frame="world",
        time_ns=110,
        decision_ns=112,
    )
    use = transformed.uses[0]
    np.testing.assert_allclose(transformed.pose.position, [1, 0, 0])
    assert use["revision"] == "mount-r1"
    assert use["origin"]["source_time_ns"] == 10
    assert use["origin"]["source_clock_id"] == "tracker"
    assert use["origin"]["clock_uncertainty_ns"] == 10
