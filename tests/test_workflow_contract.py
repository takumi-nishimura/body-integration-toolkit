import pytest

from body_integration_toolkit.scenario import Experiment, packets
from body_integration_toolkit.workflow.alignment import (
    WorkflowAligner,
    require_aligned_frame,
)
from body_integration_toolkit.workflow.messages import WorkflowMessageError
from body_integration_toolkit.sources import ScriptedSource
from body_integration_toolkit.workflow.trial import trial_control_messages

ROOT_CONFIG = "configs/experiments/dual_xarm7_demo.yaml"


def experiment():
    from pathlib import Path

    return Experiment.load(Path(ROOT_CONFIG))


def produce_aligned(episode_id="equal"):
    ex = experiment()
    episodes = ex.select(episode_id)
    controls = trial_control_messages(ex, episodes, dataflow_id="test")
    producers = {
        who: ScriptedSource.from_experiment(ex, who, dataflow_id="test")
        for who in ("A", "B")
    }
    aligner = WorkflowAligner(ex, dataflow_id="test")
    frames = []
    for control in controls:
        result = aligner.accept_control(control)
        if result is not None:
            frames.append(result.frame)
        for producer in producers.values():
            pose = producer.handle_control(control)
            if pose:
                result = aligner.accept_pose(pose)
                if result is not None:
                    frames.append(result.frame)
    return ex, episodes, frames


def test_trial_driven_independent_inputs_match_legacy_raw_samples():
    ex, episodes, frames = produce_aligned()
    legacy = list(packets(ex, episodes))
    legacy_ticks = [item for item in legacy if item["type"] == "tick"]
    workflow_ticks = [item for item in frames if item["type"] == "tick"]
    assert len(workflow_ticks) == len(legacy_ticks) == 200
    for direct, distributed in zip(legacy_ticks, workflow_ticks, strict=True):
        assert distributed["samples"] == direct["samples"]
        assert distributed["weights"] == direct["weights"]
        assert distributed["events"] == direct["events"]


def test_alignment_rejects_duplicate_and_foreign_tick_inputs():
    ex = experiment()
    episodes = ex.select("equal")
    controls = trial_control_messages(ex, episodes, dataflow_id="test")
    start, tick = controls[0], controls[1]
    producer = ScriptedSource.from_experiment(ex, "A", dataflow_id="test")
    producer.handle_control(start)
    pose = producer.handle_control(tick)
    assert pose is not None
    aligner = WorkflowAligner(ex, dataflow_id="test")
    aligner.accept_control(start)
    aligner.accept_control(tick)
    aligner.accept_pose(pose)
    with pytest.raises(WorkflowMessageError, match="duplicate operator pose"):
        aligner.accept_pose(pose)
    foreign = dict(pose)
    foreign["tick"] = 99
    with pytest.raises(WorkflowMessageError, match="does not match|duplicate"):
        aligner.accept_pose(foreign)


def test_alternate_producer_changes_raw_input_contract_values():
    ex = experiment()
    episodes = ex.select("equal")
    controls = trial_control_messages(ex, episodes, dataflow_id="test")
    start, tick = controls[0], controls[10]
    standard = ScriptedSource.from_experiment(ex, "B", dataflow_id="test")
    alternate = ScriptedSource.from_experiment(
        ex, "B", dataflow_id="test", alternate=True
    )
    for producer in (standard, alternate):
        producer.handle_control(start)
    base = standard.handle_control(tick)
    replacement = alternate.handle_control(tick)
    assert base is not None and replacement is not None
    assert (
        base["samples"]["left_arm"]["pose"]
        != replacement["samples"]["left_arm"]["pose"]
    )
    assert replacement["input_adapter"] == "alternate_deterministic"


def test_early_pose_must_belong_to_the_control_sequence_when_the_tick_arrives():
    ex = experiment()
    start, tick, *_ = trial_control_messages(
        ex, ex.select("left_only"), dataflow_id="test"
    )
    pose = ScriptedSource.from_experiment(ex, "A", dataflow_id="test").handle_control(
        tick
    )
    assert pose is not None
    aligner = WorkflowAligner(ex, dataflow_id="test")
    aligner.accept_control(start)
    aligner.accept_pose({**pose, "control_sequence": tick["control_sequence"] + 1})
    with pytest.raises(WorkflowMessageError, match="control sequence"):
        aligner.accept_control(tick)


def aligned_envelope(frame, **overrides):
    payload = {
        "message_type": "aligned_input",
        "schema_version": 1,
        "dataflow_id": "test",
        "producer": "align",
        "control_sequence": 3,
        "control_kind": frame.get("type"),
        "episode_id": frame.get("episode_id", ""),
        "frame": frame,
    }
    if "tick" in frame:
        payload["tick"] = frame["tick"]
    payload.update(overrides)
    return payload


def test_aligned_frame_validation_accepts_matching_tick_and_boundary():
    tick_frame = {"type": "tick", "episode_id": "equal", "tick": 2}
    assert require_aligned_frame(aligned_envelope(tick_frame), "test") is tick_frame

    boundary_frame = {"type": "session_end"}
    assert (
        require_aligned_frame(aligned_envelope(boundary_frame), "test")
        is boundary_frame
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("control_kind", "episode_end"),
        ("episode_id", "unequal"),
        ("tick", 3),
    ],
)
def test_aligned_frame_validation_rejects_envelope_frame_mismatch(field, value):
    frame = {"type": "tick", "episode_id": "equal", "tick": 2}
    payload = aligned_envelope(frame, **{field: value})

    with pytest.raises(WorkflowMessageError, match="envelope/frame mismatch"):
        require_aligned_frame(payload, "test")
