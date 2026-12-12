import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from body_integration_toolkit.bodies.configuration import resolve_body
from body_integration_toolkit.bodies.frames import (
    FrameContext,
    FrameError,
    FrameStore,
    Transform,
)
from body_integration_toolkit.clocks import ClockMapping, ClockRegistry
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.scenario import Experiment, frames, retarget
from body_integration_toolkit.workflow.sample_alignment import resolve_sample_times


def registry():
    result = ClockRegistry("session")
    result.add(
        ClockMapping(
            source_clock_id="tracker",
            target_clock_id="session",
            offset_ns=100,
            uncertainty_ns=5,
            revision="sync-r1",
        )
    )
    return result


def legacy_sample(**updates):
    sample = {
        "operator_id": "A",
        "source_epoch": 0,
        "sequence": 1,
        "session_time_ns": 20,
        "available_time_ns": 20,
        "pose": asdict(Pose((0.1, 0, 0))),
    }
    sample.update(updates)
    return sample


def test_clocked_source_and_arrival_times_are_mapped_with_provenance():
    record = legacy_sample(
        source_time_ns=20,
        source_clock_id="tracker",
        available_time_ns=25,
        available_clock_id="tracker",
    )

    resolved = resolve_sample_times(record, registry(), decision_ns=130)

    assert resolved.fields["session_time_ns"] == 120
    assert resolved.fields["available_time_ns"] == 125
    assert resolved.rejection == ""
    assert resolved.provenance["source"]["clock_id"] == "tracker"
    assert resolved.provenance["source"]["mapping_revision"] == "sync-r1"
    assert resolved.provenance["uncertainty_ns"] == 10


def test_future_arrival_is_rejected_before_alignment():
    record = legacy_sample(
        source_time_ns=20,
        source_clock_id="tracker",
        available_time_ns=25,
        available_clock_id="tracker",
    )

    resolved = resolve_sample_times(record, registry(), decision_ns=124)

    assert resolved.rejection == "future_arrival"


def test_undeclared_legacy_times_pass_through_without_new_log_fields():
    record = legacy_sample()

    resolved = resolve_sample_times(record, registry(), decision_ns=20)

    assert resolved.fields == record
    assert resolved.provenance == {}
    assert resolved.rejection == ""


def context_with_mount(pose=None):
    if pose is None:
        pose = Pose()
    clocks = ClockRegistry("session")
    store = FrameStore()
    store.add(
        Transform(
            parent_frame="world",
            child_frame="input/A/left_arm/base",
            pose=pose,
            authority="calibration/A",
            revision="mount-r1",
        )
    )
    return FrameContext("session", clocks, store)


def test_frame_aware_static_mount_matches_legacy_mount_retargeting():
    mount = Pose((0.2, 0, 0))
    raw = {
        "left_arm": {
            "A": legacy_sample(
                reference_frame="input/A/left_arm/base",
                target_frame="input/A/left_arm/controller",
            )
        }
    }
    profiles = {
        "A": {
            "frame": {
                "reference": "input/A/{target}/base",
                "target": "input/A/{target}/controller",
                "control": "world",
            }
        }
    }

    framed = retarget(
        raw,
        profiles,
        context_with_mount(mount),
        decision_ns=20,
        time_ns=20,
    )["left_arm"]["A"]
    legacy = retarget(raw, {"A": {"mount": asdict(mount)}})["left_arm"]["A"]

    np.testing.assert_allclose(framed["pose"]["position"], legacy["pose"]["position"])
    assert framed["frame_transform"]["uses"][0]["revision"] == "mount-r1"
    assert framed["validity"] == "valid"


def test_context_does_not_change_legacy_retarget_output():
    raw = {"left_arm": {"A": legacy_sample()}}
    profiles = {"A": {"motion_scale": 2.0}}

    assert retarget(
        raw, profiles, context_with_mount(), decision_ns=20, time_ns=20
    ) == retarget(raw, profiles)


def test_rebase_applies_scoped_calibration_and_a_new_input_generation():
    context = context_with_mount()
    raw = {
        "left_arm": {
            "A": legacy_sample(
                sequence=10,
                session_time_ns=200,
                available_time_ns=200,
                reference_frame="input/A/left_arm/base",
                target_frame="input/A/left_arm/controller",
            )
        }
    }
    profiles = {
        "A": {
            "frame": {
                "reference": "input/A/{target}/base",
                "target": "input/A/{target}/controller",
                "control": "world",
            }
        }
    }
    event = {
        "tick": 10,
        "kind": "rebase",
        "operator": "A",
        "targets": ["left_arm"],
        "revision": "mount-r2",
        "pose": asdict(Pose((0.5, 0, 0))),
    }

    first = retarget(
        raw,
        profiles,
        context,
        decision_ns=200,
        time_ns=200,
        events=[event],
    )["left_arm"]["A"]
    repeated = retarget(
        raw,
        profiles,
        context,
        decision_ns=200,
        time_ns=200,
        events=[event],
    )["left_arm"]["A"]

    assert first == repeated
    assert first["source_epoch"] == 1
    assert first["frame_transform"]["uses"][0]["revision"] == "mount-r2"
    assert first["frame_transform"]["rebase_generation"] == 1
    np.testing.assert_allclose(first["pose"]["position"], [0.6, 0, 0])


def test_conflicting_rebase_revision_is_rejected_instead_of_replaced():
    context = context_with_mount()
    profiles = {
        "A": {
            "frame": {
                "reference": "input/A/{target}/base",
                "target": "input/A/{target}/controller",
                "control": "world",
            }
        }
    }
    raw = {
        "left_arm": {
            "A": legacy_sample(
                sequence=10,
                session_time_ns=200,
                available_time_ns=200,
                reference_frame="input/A/left_arm/base",
                target_frame="input/A/left_arm/controller",
            )
        }
    }
    event = {
        "tick": 10,
        "kind": "rebase",
        "operator": "A",
        "targets": ["left_arm"],
        "revision": "mount-r2",
        "pose": asdict(Pose((0.5, 0, 0))),
    }
    retarget(raw, profiles, context, decision_ns=200, time_ns=200, events=[event])
    conflicting = copy.deepcopy(event)
    conflicting["tick"] = 11
    conflicting["pose"] = asdict(Pose((0.6, 0, 0)))

    with pytest.raises(FrameError) as failure:
        retarget(
            raw, profiles, context, decision_ns=220, time_ns=220, events=[conflicting]
        )
    assert failure.value.reason == "conflicting_rebase"


def test_clock_only_rejections_invalidate_pose_and_preserve_source_evidence():
    context = FrameContext("session", registry(), FrameStore())
    profiles = {"A": {"motion_scale": 1.0}}
    cases = [
        (
            {"source_clock_id": "unknown", "available_clock_id": "tracker"},
            "unknown_clock",
        ),
        (
            {"source_clock_id": "tracker", "available_clock_id": "tracker"},
            "future_arrival",
        ),
    ]
    for clocks, reason in cases:
        record = legacy_sample(
            source_time_ns=20,
            available_time_ns=25,
            **clocks,
        )
        mapped = retarget(
            {"left_arm": {"A": record}},
            profiles,
            context,
            decision_ns=124,
            time_ns=120,
        )["left_arm"]["A"]
        assert mapped["pose"] is None
        assert mapped["validity"] == "invalid"
        assert mapped["reason"] == reason
        assert mapped["time_mapping"]["source"]["clock_id"] == clocks["source_clock_id"]


def test_clocked_input_cannot_be_available_before_acquisition():
    record = legacy_sample(
        source_time_ns=25,
        source_clock_id="tracker",
        available_time_ns=20,
        available_clock_id="tracker",
    )

    resolved = resolve_sample_times(record, registry(), decision_ns=200)

    assert resolved.rejection == "availability_before_acquisition"
    assert resolved.provenance["source"]["time_ns"] == 25
    assert resolved.provenance["available"]["time_ns"] == 20


def test_stale_source_epoch_is_rejected_without_promoting_retired_generations():
    context = context_with_mount()
    profiles = {
        "A": {
            "frame": {
                "reference": "input/A/{target}/base",
                "target": "input/A/{target}/controller",
                "control": "world",
            }
        }
    }

    def mapped_epoch(epoch, sequence, time_ns):
        raw = {
            "left_arm": {
                "A": legacy_sample(
                    source_epoch=epoch,
                    sequence=sequence,
                    session_time_ns=time_ns,
                    available_time_ns=time_ns,
                    reference_frame="input/A/left_arm/base",
                    target_frame="input/A/left_arm/controller",
                )
            }
        }
        return retarget(raw, profiles, context, decision_ns=time_ns, time_ns=time_ns)[
            "left_arm"
        ]["A"]

    current = mapped_epoch(2, 1, 20)
    stale = mapped_epoch(1, 2, 30)
    still_current = mapped_epoch(2, 3, 40)
    restarted = mapped_epoch(3, 1, 50)

    assert current["source_epoch"] == 2 and current["pose"] is not None
    assert stale["source_epoch"] == 1
    assert stale["pose"] is None
    assert stale["validity"] == "invalid"
    assert stale["reason"] == "stale_epoch"
    assert still_current["source_epoch"] == 2
    assert still_current["pose"] is not None
    assert restarted["source_epoch"] == 3
    assert restarted["pose"] is not None


def test_configured_body_root_is_used_for_retarget_and_rebase():
    original = Experiment.load(
        Path(__file__).resolve().parents[1]
        / "configs"
        / "experiments"
        / "timed_frames.yaml"
    )
    config = copy.deepcopy(original.config)
    body_config = copy.deepcopy(original.body_config)
    config["frames"]["dynamic"] = [
        {**transform, "parent_frame": "lab/trunk"}
        for transform in config["frames"]["dynamic"]
    ]
    body_config["root_frame"] = "lab/trunk"
    for component in body_config["components"]:
        component["parent_frame"] = "lab/trunk"
    ex = Experiment(
        original.path,
        config,
        body_config,
        resolve_body(body_config, original.body.models),
    )
    ex.validate()
    episode = ex.episodes[0]
    frame = next(item for item in frames(ex, episode) if item["tick"] == 20)
    context = ex.frame_context()

    mapped = retarget(
        frame["samples"],
        ex.input_profiles,
        context,
        decision_ns=frame["decision_ns"],
        time_ns=frame["time_ns"],
        events=frame["events"],
    )["left_arm"]["A"]

    assert mapped["pose"] is not None
    assert mapped["frame_transform"]["control_frame"] == "lab/trunk"
    assert mapped["frame_transform"]["uses"][0]["revision"] == "a-left-mount-r2"


def test_frame_configuration_rejects_unknown_timing_clock():
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "experiments"
        / "timed_frames.yaml"
    )
    ex = Experiment.load(path)
    ex.input_profiles["A"]["timing"]["source_clock"] = "unknown"
    with pytest.raises(ValueError, match="Unknown clock"):
        ex.validate()


def test_frame_configuration_rejects_a_missing_frame_path():
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "experiments"
        / "timed_frames.yaml"
    )
    ex = Experiment.load(path)
    ex.input_profiles["A"]["frame"]["control"] = "unconnected/world"
    with pytest.raises(ValueError, match="already has parent"):
        ex.validate()


def test_rebase_configuration_requires_pose_revision_and_frame_input():
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "experiments"
        / "timed_frames.yaml"
    )
    ex = Experiment.load(path)
    event = ex.config["episodes"][0]["events"][0]
    assert event["kind"] == "rebase"
    event.pop("pose")
    with pytest.raises(ValueError, match="Rebase requires the new calibration pose"):
        ex.validate()
