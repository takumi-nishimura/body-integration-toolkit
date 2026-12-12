"""Correlation, idempotency and shutdown evidence tests for the dora workflow."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.transport import arrow_packet, rgb_sha256
from body_integration_toolkit.recording import SessionWriter
from body_integration_toolkit.workflow.backend_client import (
    RemoteBackendError,
    RemoteBodyBackend,
    validate_body_response,
    validate_capture_references,
)
from body_integration_toolkit.workflow.body_server import WorkflowBodyServer
from body_integration_toolkit.workflow.control import (
    CONTROL_MANIFEST_MESSAGE,
    SESSION_RECORD_MESSAGE,
    WORKFLOW_SHUTDOWN_RECORD,
)
from body_integration_toolkit.workflow.dora_io import DoraInputMux
from body_integration_toolkit.workflow.messages import (
    WorkflowMessageError,
    WorkflowShutdown,
)
from body_integration_toolkit.workflow.recorder import (
    WorkflowRecorderSession,
    WorkflowRecordStream,
)


def make_server_backend():
    from body_integration_toolkit.scenario import Experiment

    ex = Experiment.load(Path("configs/experiments/dual_xarm7_demo.yaml"))
    return MockBackend(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)


def lifecycle_request(request_id, operation, **fields):
    return {"operation": operation, "request_id": request_id, **fields}


def prepare_running_server(server):
    server.handle(lifecycle_request(1, "connect"))
    server.handle(lifecycle_request(2, "prepare"))
    server.handle(lifecycle_request(3, "enable"))


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda response: response.update(target_id="right_arm"), "target"),
        (lambda response: response.update(command_id=99), "command"),
    ],
)
def test_remote_send_does_not_accept_a_wrong_target_or_command_reply(mutation, match):
    body = make_server_backend()
    server = WorkflowBodyServer(body)

    def rpc(request):
        response = copy.deepcopy(server.handle(request).response)
        if request["operation"] == "send":
            mutation(response)
        return response

    remote = RemoteBodyBackend(rpc)
    remote.connect()
    remote.prepare()
    remote.enable()
    remote.note_decision("left_arm", SimpleNamespace(command_id=7))
    with pytest.raises(RemoteBackendError, match=match):
        remote.send("left_arm", Pose())


def test_body_response_validation_replies_to_the_same_tick():
    request = {
        "operation": "advance",
        "request_id": 4,
        "control_sequence": 8,
        "episode_id": "equal",
        "tick": 2,
    }
    response = {**request, "ok": True, "error": None, "lifecycle_state": "RUNNING"}
    assert validate_body_response(request, response) is response
    wrong = {**response, "tick": 3}
    with pytest.raises(RemoteBackendError, match="tick"):
        validate_body_response(request, wrong)


@pytest.mark.parametrize("bad_ok", ["false", 1, None])
def test_malformed_status_cannot_acknowledge_or_change_lifecycle(bad_ok):
    remote = RemoteBodyBackend(
        lambda request: {
            **request,
            "ok": bad_ok,
            "lifecycle_state": "CONNECTED",
        }
    )
    before = remote.lifecycle_state
    with pytest.raises(RemoteBackendError, match="ok"):
        remote.connect()
    assert remote.lifecycle_state == before
    report = remote.operation_report()
    assert len(report) == 1
    assert report[0]["acknowledged"] is False
    assert report[0]["ok"] is False


@pytest.mark.parametrize(
    "key,wrong",
    [
        ("request_id", True),
        ("control_sequence", 1.0),
        ("tick", False),
        ("command_id", True),
    ],
)
def test_rpc_echo_requires_exact_scalar_types(key, wrong):
    request = lifecycle_request(
        1, "send", target_id="left", command_id=1, control_sequence=1, tick=0
    )
    with pytest.raises(RemoteBackendError, match="mismatch"):
        validate_body_response(request, {**request, "ok": True, key: wrong})


@pytest.mark.parametrize(
    "ok,error",
    [
        (False, "failed"),
        (False, None),
        (False, {"type": "failure", "message": 1}),
        (True, {"type": "failure", "message": "unexpected"}),
    ],
)
def test_malformed_error_is_logged_as_transport_failure(ok, error):
    remote = RemoteBodyBackend(lambda request: {**request, "ok": ok, "error": error})
    with pytest.raises(RemoteBackendError, match="transport"):
        remote.connect()
    report = remote.operation_report()
    assert len(report) == 1
    assert report[0]["acknowledged"] is False


def test_well_formed_rejection_remains_acknowledged():
    error = {"type": "Unavailable", "message": "offline"}
    remote = RemoteBodyBackend(lambda request: {**request, "ok": False, "error": error})
    with pytest.raises(RemoteBackendError, match="Unavailable: offline"):
        remote.connect()
    (entry,) = remote.operation_report()
    assert entry["acknowledged"] is True
    assert entry["ok"] is False
    assert entry["error"] == error


def test_batch_echo_checks_each_command_id_type():
    request = lifecycle_request(
        1, "send_batch", commands=[{"target_id": "left", "command_id": 1}]
    )
    with pytest.raises(RemoteBackendError, match="batch command mismatch"):
        validate_body_response(
            request, {**request, "ok": True, "command_ids": {"left": True}}
        )


def test_capture_reference_rejects_boolean_timestamp():
    _, ref, _ = rgb_frame()
    ref["source_time_ns"] = False
    with pytest.raises(RemoteBackendError, match="source_time_ns"):
        validate_capture_references(
            {"head_center": ref},
            episode_id="equal",
            tick=0,
            time_ns=0,
            decision_ns=0,
            clock_id="test",
        )


def test_exact_duplicate_body_rpc_is_not_executed_twice():
    class CountingSend(MockBackend):
        sends = 0

        def send(self, target_id, target):
            self.sends += 1
            return super().send(target_id, target)

    from body_integration_toolkit.scenario import Experiment

    ex = Experiment.load(Path("configs/experiments/dual_xarm7_demo.yaml"))
    body = CountingSend(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    server = WorkflowBodyServer(body)
    prepare_running_server(server)
    target = Pose((0.01, 0.0, 0.2))
    request = lifecycle_request(
        4,
        "send",
        target_id="left_arm",
        target={
            "position": list(target.position),
            "quaternion_xyzw": list(target.quaternion_xyzw),
        },
        command_id=7,
        control_sequence=3,
        episode_id="equal",
        tick=0,
    )

    first = server.handle(request)
    duplicate = server.handle(copy.deepcopy(request))

    assert first.response["ok"] and duplicate.response["ok"]
    assert duplicate.response == first.response
    assert body.sends == 1
    assert body._targets["left_arm"] == target
    # A second logical request for the same command is rejected without reexecution.
    retry = copy.deepcopy(request)
    retry["request_id"] = 5
    rejected = server.handle(retry)
    assert not rejected.response["ok"]
    assert rejected.response["error"]["type"] == "WorkflowMessageError"
    assert "duplicate" in rejected.response["error"]["message"]
    assert body.sends == 1
    assert body._targets["left_arm"] == target


def test_mux_bounds_unmatched_inputs_while_waiting_for_correlation(monkeypatch):
    class FakeNode:
        def __init__(self):
            self.events = [
                {
                    "type": "INPUT",
                    "id": "unrelated",
                    "value": {"to_pylist": list},
                }
                for _ in range(20)
            ]

        def next(self, timeout=None):
            return self.events.pop(0)

    mux = DoraInputMux(FakeNode(), dataflow_id="flow", max_buffered_per_port=2)
    from body_integration_toolkit.workflow import dora_io

    monkeypatch.setattr(
        dora_io, "decode_arrow_packet", lambda _value: {"dataflow_id": "flow"}
    )
    with pytest.raises(WorkflowMessageError, match="too many unmatched"):
        mux.wait_input("wanted", timeout_s=1)


def test_mux_drains_buffered_input_after_its_port_closes():
    pytest.importorskip("pyarrow")
    buffered = {"dataflow_id": "flow", "message_type": "test", "value": "last"}
    wanted = {**buffered, "value": "still open"}
    events = iter(
        [
            {"type": "INPUT", "id": "closing", "value": arrow_packet(buffered)},
            {"type": "INPUT_CLOSED", "id": "closing"},
            {"type": "INPUT", "id": "wanted", "value": arrow_packet(wanted)},
        ]
    )

    class Node:
        def next(self, timeout):
            assert timeout is None
            return next(events)

    mux = DoraInputMux(Node(), dataflow_id="flow")
    assert mux.wait_input("wanted", timeout_s=None) == wanted
    with pytest.raises(
        WorkflowShutdown, match="INPUT_CLOSED while waiting for closing"
    ):
        mux.wait_input("closing", lambda payload: payload == wanted, timeout_s=None)
    assert mux.wait_input("closing", timeout_s=None) == buffered


def test_exact_duplicate_advance_is_cached_and_a_semantic_retry_is_rejected():
    class CountingMock(MockBackend):
        advances = 0

        def advance(self, dt_ns: int) -> None:
            self.advances += 1
            super().advance(dt_ns)

    from body_integration_toolkit.scenario import Experiment

    ex = Experiment.load(Path("configs/experiments/dual_xarm7_demo.yaml"))
    body = CountingMock(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    server = WorkflowBodyServer(body)
    prepare_running_server(server)
    request = lifecycle_request(
        4,
        "advance",
        dt_ns=20_000_000,
        control_sequence=3,
        episode_id="equal",
        tick=0,
    )
    first = server.handle(request)
    duplicate = server.handle(copy.deepcopy(request))
    assert first.response["ok"] and duplicate.response["ok"]
    assert body.advances == 1

    retry = copy.deepcopy(request)
    retry["request_id"] = 5
    rejected = server.handle(retry)
    assert not rejected.response["ok"]
    assert "duplicate" in rejected.response["error"]["message"]
    assert body.advances == 1


def test_server_close_never_repeats_an_attempted_disconnect():
    class CountingDisconnect(MockBackend):
        disconnects = 0

        def disconnect(self) -> None:
            self.disconnects += 1
            super().disconnect()
            raise RuntimeError("simulated final disconnect failure")

    from body_integration_toolkit.scenario import Experiment

    ex = Experiment.load(Path("configs/experiments/dual_xarm7_demo.yaml"))
    body = CountingDisconnect(ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0)
    server = WorkflowBodyServer(body)
    prepare_running_server(server)
    server.handle(lifecycle_request(4, "stop"))
    response = server.handle(lifecycle_request(5, "disconnect")).response
    assert not response["ok"]
    server.close()
    assert body.disconnects == 1


def manifest_message(sequence=0):
    return {
        "message_type": CONTROL_MANIFEST_MESSAGE,
        "schema_version": 1,
        "dataflow_id": "test-flow",
        "producer": "controller",
        "record_sequence": sequence,
        "control_sequence": None,
        "backend_capabilities": {},
    }


def record_message(sequence, record):
    return {
        "message_type": SESSION_RECORD_MESSAGE,
        "schema_version": 1,
        "dataflow_id": "test-flow",
        "producer": "controller",
        "record_sequence": sequence,
        "control_sequence": sequence,
        "episode_id": record.get("episode_id", ""),
        "record": record,
    }


def recorder_stream(tmp_path):
    session = WorkflowRecorderSession(tmp_path / "session", {"clock_id": "test"})
    return session, WorkflowRecordStream(session)


def test_existing_output_rejects_manifest_with_an_actionable_error(tmp_path):
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    session = WorkflowRecorderSession(occupied, {"clock_id": "test"})

    with pytest.raises(FileExistsError, match="Choose a new session directory"):
        session.open({})

    assert session.writer is None


def test_failed_manifest_open_does_not_close_an_unstarted_writer(tmp_path, monkeypatch):
    session = WorkflowRecorderSession(tmp_path / "session", {"clock_id": "test"})

    def fail_enter(_writer):
        raise OSError("simulated writer open failure")

    monkeypatch.setattr(SessionWriter, "__enter__", fail_enter)
    with pytest.raises(OSError, match="simulated writer open failure"):
        session.open({})

    assert session.writer is None
    session.abort(RuntimeError("workflow stopped before the session opened"))


def test_record_sequence_rejects_duplicates_gaps_and_late_manifest(tmp_path):
    session, stream = recorder_stream(tmp_path)
    stream.accept_manifest(manifest_message())
    start = {"type": "episode_start", "episode_id": "equal", "task": "equal"}
    assert stream.accept_record(record_message(1, start)) == [record_message(1, start)]
    with pytest.raises(WorkflowMessageError, match="duplicate record"):
        stream.accept_record(record_message(1, start))
    with pytest.raises(WorkflowMessageError, match="record gap"):
        stream.accept_record(record_message(3, start))
    with pytest.raises(WorkflowMessageError, match="manifest"):
        stream.accept_manifest(manifest_message(4))
    assert session.records == 1


def rgb_frame(episode="equal", tick=0, camera="head_center", value=20):
    image = np.full((3, 4, 3), value, dtype=np.uint8)
    capture_id = f"{episode}/{tick}"
    ref = {
        "camera_id": camera,
        "frame_id": f"{capture_id}/{camera}",
        "capture_id": capture_id,
        "calibration_ref": camera,
        "clock_id": "test",
        "source_time_ns": 0,
        "available_time_ns": 0,
        "encoding": "rgb8",
        "path": f"images/{episode}/{tick:06d}/{camera}.png",
        "width": 4,
        "height": 3,
        "rgb_sha256": rgb_sha256(image),
    }
    frame = {
        "message_type": "camera_frame",
        "schema_version": 1,
        "dataflow_id": "test-flow",
        "producer": "backend",
        "camera_sequence": 0,
        "request_id": 9,
        "control_sequence": 1,
        "episode_id": episode,
        "tick": tick,
        **ref,
    }
    return frame, ref, image


def test_camera_payload_is_matched_to_the_pending_tick_record(tmp_path):
    session, stream = recorder_stream(tmp_path)
    stream.accept_manifest(manifest_message())
    frame, ref, image = rgb_frame()
    record = {
        "type": "tick",
        "episode_id": "equal",
        "tick": 0,
        "time_ns": 0,
        "decision_ns": 0,
        "camera_frames": {"head_center": ref},
        "head_image": ref,
    }
    message = record_message(1, record)
    assert stream.accept_record(message) == []
    assert stream.accept_camera(frame, image) == [message]
    assert session.records == 1


def test_camera_tick_duplicate_and_image_substitution_are_correlation_errors(tmp_path):
    _session, stream = recorder_stream(tmp_path)
    stream.accept_manifest(manifest_message())
    frame, ref, image = rgb_frame()
    wrong = np.full((3, 4, 3), 99, dtype=np.uint8)
    record = {
        "type": "tick",
        "episode_id": "equal",
        "tick": 0,
        "time_ns": 0,
        "decision_ns": 0,
        "camera_frames": {"head_center": ref},
        "head_image": ref,
    }
    stream.accept_record(record_message(1, record))
    with pytest.raises(WorkflowMessageError, match="image"):
        stream.accept_camera(frame, wrong)

    _session2, stream2 = recorder_stream(tmp_path / "second")
    stream2.accept_manifest(manifest_message())
    foreign = dict(frame)
    foreign["tick"] = 1
    with pytest.raises(WorkflowMessageError, match="tick"):
        stream2.accept_camera(foreign, image)
    with pytest.raises(WorkflowMessageError, match="duplicate camera"):
        stream2.accept_camera(frame, image)
        stream2.accept_camera(frame, image)


def test_pending_camera_record_bound_and_camera_sequence_gap_are_detected(tmp_path):
    session, stream = recorder_stream(tmp_path)
    stream.accept_manifest(manifest_message())
    frame, ref, image = rgb_frame()
    first = {
        "type": "tick",
        "episode_id": "equal",
        "tick": 0,
        "time_ns": 0,
        "decision_ns": 0,
        "camera_frames": {"head_center": ref},
        "head_image": ref,
    }
    assert stream.accept_record(record_message(1, first)) == []
    with pytest.raises(WorkflowMessageError, match="pending record limit"):
        stream.accept_record(record_message(2, first))
    assert stream.pending_records == 1

    gapped = dict(frame, camera_sequence=1)
    with pytest.raises(WorkflowMessageError, match="camera gap"):
        stream.accept_camera(gapped, image)
    assert stream.pending_records == 1
    assert session.records == 0


def shutdown_record(status="complete", *, disconnect_ok=True):
    disconnect = {
        "operation": "disconnect",
        "request_id": 11,
        "acknowledged": True,
        "ok": disconnect_ok,
        "error": None
        if disconnect_ok
        else {"type": "RuntimeError", "message": "simulated final disconnect failure"},
        "lifecycle_state": "DISCONNECTED",
    }
    return {
        "type": WORKFLOW_SHUTDOWN_RECORD,
        "control_complete": True,
        "session_status": status,
        "end_reason": "input_end" if status == "complete" else "cleanup_failed",
        "primary_error": None,
        "body_shutdown": {
            "final_lifecycle_state": "DISCONNECTED",
            "operations": [
                {
                    "operation": "stop",
                    "request_id": 10,
                    "acknowledged": True,
                    "ok": True,
                    "error": None,
                    "lifecycle_state": "STOPPED",
                },
                disconnect,
            ],
        },
    }


def append_control_completion(stream):
    stream.accept_record(
        record_message(
            1, {"type": "episode_start", "episode_id": "equal", "task": "equal"}
        )
    )
    stream.accept_record(
        record_message(
            2,
            {
                "type": "episode_end",
                "episode_id": "equal",
                "trial_status": "completed",
                "end_reason": "input_end",
                "ticks": 0,
            },
        )
    )
    stream.accept_record(
        record_message(
            3,
            {
                "type": "session_end",
                "session_status": "complete",
                "end_reason": "input_end",
                "episodes": [],
            },
        )
    )


def test_session_end_does_not_seal_before_validated_body_shutdown(tmp_path):
    session, stream = recorder_stream(tmp_path)
    stream.accept_manifest(manifest_message())
    append_control_completion(stream)
    assert (
        json.loads((session.output / "status.json").read_text())["status"]
        == "recording"
    )

    terminal = shutdown_record()
    message = record_message(4, terminal)
    assert stream.accept_record(message) == [message]
    assert session.finalize_shutdown(terminal) == "complete"
    sealed = json.loads((session.output / "status.json").read_text())
    assert sealed["status"] == "complete"
    assert sealed["submitted"] == sealed["written"] == 4


def test_shutdown_evidence_must_show_one_successful_stop_and_disconnect(tmp_path):
    session, stream = recorder_stream(tmp_path)
    stream.accept_manifest(manifest_message())
    append_control_completion(stream)
    terminal = shutdown_record(disconnect_ok=False)
    terminal["session_status"] = "complete"
    with pytest.raises(WorkflowMessageError, match="shutdown evidence"):
        stream.accept_record(record_message(4, terminal))
    assert (
        json.loads((session.output / "status.json").read_text())["status"]
        == "recording"
    )


def test_invalid_shutdown_is_sealed_invalid_with_the_original_reason(tmp_path):
    session, stream = recorder_stream(tmp_path)
    stream.accept_manifest(manifest_message())
    append_control_completion(stream)
    terminal = shutdown_record(status="invalid", disconnect_ok=False)
    terminal["primary_error"] = {
        "type": "RemoteBackendError",
        "message": "RuntimeError: simulated final disconnect failure",
        "notes": [],
    }
    message = record_message(4, terminal)
    assert stream.accept_record(message) == [message]
    assert session.finalize_shutdown(terminal) == "invalid"
    sealed = json.loads((session.output / "status.json").read_text())
    assert sealed["status"] == "invalid"
    assert "RemoteBackendError" in sealed["reason"]
    assert "simulated final disconnect failure" in sealed["reason"]
