from dataclasses import asdict
from types import SimpleNamespace
from pathlib import Path

import pytest

from body_integration_toolkit.contracts import Pose, SendResult
from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.recording import read_session
from body_integration_toolkit.runtime import backend_lifecycle, run_session
from body_integration_toolkit.scenario import Experiment, packets
from body_integration_toolkit.workflow.alignment import WorkflowAligner
from body_integration_toolkit.workflow.backend_client import RemoteBodyBackend
from body_integration_toolkit.workflow.body_server import WorkflowBodyServer
from body_integration_toolkit.workflow.control import WorkflowControlRunner
from body_integration_toolkit.sources import ScriptedSource
from body_integration_toolkit.workflow.trial import trial_control_messages
from tests.control_compare import first_control_difference

CONFIG = Path("configs/experiments/dual_xarm7_demo.yaml")


def aligned_frames(ex, episodes):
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
    return frames


def run_workflow_memory(ex, episodes, body):
    records = []
    frames = aligned_frames(ex, episodes)
    with backend_lifecycle(body) as backend:
        runner = WorkflowControlRunner(
            ex,
            episodes,
            backend,
            emit_manifest=lambda _manifest: None,
            emit_record=records.append,
            emit_decision=lambda _frame, _arm, _decision: None,
        )
        runner.start()
        for frame in frames:
            runner.handle(frame)
    return records


def test_shared_control_episode_matches_direct_mock_control_sequence(tmp_path):
    ex = Experiment.load(CONFIG)
    episodes = ex.select("equal")
    workflow_records = run_workflow_memory(
        ex,
        episodes,
        MockBackend(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0),
    )
    output = tmp_path / "direct"
    run_session(ex, episodes, packets(ex, episodes), output, backend="mock")
    _, direct_records = read_session(output)
    # In-memory workflow values did not cross JSON serialization in this unit test;
    # compare the same JSON-safe values that dora and SessionWriter both use.
    import json

    normalized = json.loads(json.dumps(workflow_records))
    assert first_control_difference(direct_records, normalized) is None


class FailSecondArm(MockBackend):
    def send(self, target_id: str, target: Pose) -> SendResult:
        if target_id == "right_arm":
            raise RuntimeError("injected second-arm transport failure")
        return super().send(target_id, target)


def test_remote_body_failure_preserves_one_arm_already_sent(tmp_path):
    ex = Experiment.load(CONFIG)
    episodes = ex.select("equal")
    failing = FailSecondArm(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    server = WorkflowBodyServer(failing)

    def rpc(request):
        return server.handle(request).response

    records = []
    frames = aligned_frames(ex, episodes)
    with (
        pytest.raises(RuntimeError, match="injected second-arm"),
        backend_lifecycle(RemoteBodyBackend(rpc)) as backend,
    ):
        runner = WorkflowControlRunner(
            ex,
            episodes,
            backend,
            emit_manifest=lambda _manifest: None,
            emit_record=records.append,
            emit_decision=lambda _frame, _arm, _decision: None,
        )
        runner.start()
        for frame in frames:
            runner.handle(frame)
    first_tick = next(record for record in records if record["type"] == "tick")
    assert first_tick["control_fault"]["operation"] == "send"
    left = first_tick["targets"]["left_arm"]["command_result"]
    right = first_tick["targets"]["right_arm"]["command_result"]
    assert left["outcome"] == "accepted"
    assert left["accepted_target"] is not None
    assert right["outcome"] == "unknown"
    assert right["attempted"] is True
    assert right["command_id"] is not None
    assert asdict(Pose(**left["accepted_target"])) == left["accepted_target"]


class EvidenceRejectingBackend(MockBackend):
    def send(self, target_id: str, target: Pose) -> SendResult:
        return SendResult(
            None,
            "tcp_pose_xyzw",
            (),
            "test_rejection",
            evidence={"test_evidence": {"target_id": target_id, "distance_m": -0.001}},
        )


def test_send_result_evidence_round_trips_through_the_body_server_and_client():
    evidence_backend = EvidenceRejectingBackend(
        Experiment.load(CONFIG).body.arms,
        clock_id="test_clock",
        clock_epoch=0,
    )
    server = WorkflowBodyServer(evidence_backend)

    def rpc(request):
        return server.handle(request).response

    remote = RemoteBodyBackend(rpc)
    remote.connect()
    remote.prepare()
    remote.enable()
    remote.note_decision("left_arm", SimpleNamespace(command_id=1))
    result = remote.send("left_arm", Pose((0.1, 0.2, 0.3)))
    assert result.reason == "test_rejection"
    assert result.evidence["test_evidence"]["distance_m"] == -0.001
    remote.close()


def test_empty_send_result_evidence_is_omitted_from_the_wire_result():
    plain_backend = MockBackend(
        Experiment.load(CONFIG).body.arms,
        clock_id="test_clock",
        clock_epoch=0,
    )
    server = WorkflowBodyServer(plain_backend)

    def rpc(request):
        return server.handle(request).response

    responses = []

    def capturing_rpc(request):
        response = rpc(request)
        responses.append(response)
        return response

    remote = RemoteBodyBackend(capturing_rpc)
    remote.connect()
    remote.prepare()
    remote.enable()
    remote.note_decision("left_arm", SimpleNamespace(command_id=1))
    result = remote.send("left_arm", Pose((0.1, 0.2, 0.3)))
    assert result.accepted_target is not None
    assert result.evidence == {}
    send_response = next(
        response for response in responses if response["operation"] == "send"
    )
    assert "evidence" not in send_response["send_result"]
    remote.close()
