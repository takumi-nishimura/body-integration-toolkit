import shutil
from pathlib import Path

import pytest

from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.participants import ParticipantInputAssembler
from body_integration_toolkit.provenance import capture_dora_dataflow, make_manifest
from body_integration_toolkit.recording import SessionError
from body_integration_toolkit.runtime import rearm_requested
from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.teleoperators.terminal import (
    ParticipantTerminalRuntime,
    load_participant_script,
)
from body_integration_toolkit.workflow.alignment import WorkflowAligner
from body_integration_toolkit.workflow.control import WorkflowControlRunner
from body_integration_toolkit.workflow.trial import LiveTrialDriver

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/keyboard_synthetic.yaml"


def test_held_rearm_respects_the_requested_targets():
    frame = {
        "events": [
            {"kind": "rearm", "target_selection": "held", "targets": ["left_arm"]}
        ]
    }
    assert rearm_requested(frame, "left_arm", held=True)
    assert not rearm_requested(frame, "left_arm", held=False)
    assert not rearm_requested(frame, "right_arm", held=True)


@pytest.mark.parametrize("operator", ["A", "B"])
def test_finite_script_origin_gripper_samples_and_validation_injection_origin(operator):
    script = load_participant_script(
        ROOT / f"examples/participant_script_{operator.lower()}.json"
    )
    ex = Experiment.load(CONFIG)
    runtime = ParticipantTerminalRuntime(
        operator,
        "test",
        ex.arm_ids,
        dataflow_id="flow",
        period_ns=ex.config["period_ns"],
        scripted_events=script.events,
        script_identity=script.identity,
        grippers=ex.arm_ids,
        initial_opening_fractions=dict.fromkeys(ex.arm_ids, 1.0),
    )
    first = runtime.sample_input([])
    assert first["input_origin"]["kind"] == "scripted_file"
    assert first["input_origin"]["sha256"] == script.sha256
    assert first["input_origin"]["event_count"] == len(script.events)
    assert first["samples"]["left_arm"]["gripper"]["opening_fraction"] == 1.0
    injected = runtime.sample_input(
        [("W", True, first["client_time_ns"], "automated_validation_injection")]
    )
    assert injected["key_events"][-1]["origin"] == "automated_validation_injection"


def test_live_trial_driver_requests_rearm_and_rejections():
    ex = Experiment.load(CONFIG)
    driver = LiveTrialDriver(ex, ex.episodes, dataflow_id="flow")

    def request(kind, sequence, operator="A"):
        key = {
            "trial_start": "N",
            "trial_end": "N",
            "rearm": "ENTER",
            "session_stop": "ESCAPE",
        }[kind]
        return {
            "message_type": "trial_request",
            "schema_version": 1,
            "dataflow_id": "flow",
            "producer": f"keyboard-input/{operator}",
            "operator_id": operator,
            "request_sequence": sequence,
            "request_kind": kind,
            "source_epoch": 7,
            "input_sequence": sequence,
            "client_time_ns": sequence * 20_000_000,
            "client_clock_id": "terminal",
            "key_event": {
                "key": key,
                "pressed": True,
                "client_time_ns": sequence * 20_000_000,
            },
        }

    assert (
        driver.accept_request(request("trial_start", 0, "B"))["reason"]
        == "unknown_operator"
    )
    assert driver.accept_request(request("trial_start", 0))["accepted"]
    start = driver.next_control()
    assert start is not None
    assert start["control_kind"] == "episode_start"
    tick = driver.next_control()
    assert tick is not None
    assert tick["control_kind"] == "tick" and tick["weights"]["left_arm"] == {
        "A": 0.75,
        "B": 0.25,
    }
    assert driver.accept_request(request("rearm", 1))["accepted"]
    tick = driver.next_control()
    assert tick is not None
    assert tick["events"][0]["kind"] == "rearm"
    assert tick["events"][0]["target_selection"] == "held"
    assert (
        driver.accept_request({**request("rearm", 2), "source_epoch": 6})["reason"]
        == "stale_request_epoch"
    )
    assert (
        driver.accept_request(
            {**request("trial_end", 2), "key_event": {"key": "N", "pressed": False}}
        )["reason"]
        == "invalid_request_evidence"
    )
    assert (
        driver.accept_request(request("rearm", 1))["reason"] == "stale_request_sequence"
    )
    assert driver.accept_request(request("trial_end", 2))["accepted"]
    end = driver.next_control()
    assert end is not None
    assert end["trial_status"] == "completed"
    assert end["end_reason"] == "operator_finish"
    session_end = driver.next_control()
    assert session_end is not None
    assert session_end["session_status"] == "complete"
    assert driver.finished


def test_input_assembler_unknown_lost_expiry_style_and_session_mismatch():
    assembler = ParticipantInputAssembler(
        ("left_arm", "right_arm"), ("A",), dataflow_id="flow", session_id="session"
    )
    ex = Experiment.load(CONFIG)
    runtime = ParticipantTerminalRuntime(
        "A", "test", ex.arm_ids, dataflow_id="flow", period_ns=ex.config["period_ns"]
    )
    packet = runtime.sample_input([])
    packet["session_id"] = "session"
    unknown = dict(packet, participant="Z")
    assert (
        assembler.ingest(unknown, receive_host_ns=1)["reason"] == "unknown_participant"
    )
    foreign = dict(packet, session_id="old")
    assert assembler.ingest(foreign, receive_host_ns=2)["reason"] == "session_mismatch"
    assert assembler.ingest(packet, receive_host_ns=15_000_000)["accepted"]
    overtaken = dict(packet)
    assert (
        assembler.ingest(overtaken, receive_host_ns=16_000_000)["reason"]
        == "stale_sequence"
    )
    samples = assembler.frame_samples(20_000_000, ("A",), tick_host_ns=20_000_000)
    assert samples["left_arm"]["A"]["pose"] is not None
    # Absence of a newer packet is deliberately represented by reusing the causal
    # last sample; fusion stale_input/expiry policy, not retiming, decides HOLD.
    assert samples["left_arm"]["A"]["session_time_ns"] == 15_000_000


def test_manifest_uses_wired_operator_and_content_after_renaming(tmp_path):
    pytest.importorskip("dora")
    ex = Experiment.load(CONFIG)
    external = tmp_path / "lab_controller.py"
    external.write_text("print('external controller')\n")
    renamed_alternate = tmp_path / "renamed_producer.py"
    shutil.copy(ROOT / "nodes/sources/scripted.py", renamed_alternate)
    descriptor = {
        "nodes": [
            {
                "id": "align",
                "path": str(ROOT / "nodes/align.py"),
                "inputs": {
                    "trial_control": "experiment/trial_control",
                    "participant_pose_a": "agent/participant_pose",
                    "participant_pose_b": {"source": "other/participant_pose"},
                },
            },
            {"id": "agent", "path": str(external)},
            {"id": "other", "path": str(renamed_alternate), "args": "B"},
        ]
    }
    capture = capture_dora_dataflow(descriptor, cwd=tmp_path)
    manifest = make_manifest(
        ex, "mock", "dora", ex.control_parameters, ex.episodes, Path(), None, capture
    )
    streams = {item["operator_id"]: item for item in manifest["input_streams"]}
    assert streams["A"]["trajectory_generator"].startswith("external_content:")
    assert streams["A"]["producer"]["implementation"] == "unrecognized_content"
    assert streams["A"]["motion_clock_id"] is None
    assert streams["B"]["trajectory_generator"] == "deterministic_cosine_with_dwell"
    assert streams["B"]["producer"]["implementation"] == "synthetic_input"
    assert streams["B"]["motion_clock_id"] == ex.session_clock_id


def test_stop_before_start_keeps_requests_and_unstarted_trials():
    ex = Experiment.load(CONFIG)
    records = []
    runner = WorkflowControlRunner(
        ex,
        ex.episodes,
        MockBackend(ex.body.arms),
        emit_manifest=lambda _: None,
        emit_record=records.append,
        emit_decision=lambda *_: None,
    )
    with pytest.raises(SessionError, match="episode"):
        runner.handle({"type": "session_end", "session_status": "complete"})
    evidence = [
        {
            "request_kind": "session_stop",
            "key_event": {"key": "ESCAPE", "pressed": True},
        }
    ]
    runner.handle(
        {
            "type": "session_end",
            "session_status": "stopped",
            "end_reason": "operator_stop",
            "operator_requests": evidence,
        }
    )
    assert records[-1]["operator_requests"] == evidence
    assert records[-1]["episodes"][0]["trial_status"] == "not_started"
    aligner = WorkflowAligner(ex, dataflow_id="local")
    stopped = aligner.accept_control(
        {
            "control_kind": "session_end",
            "control_sequence": 0,
            "session_status": "stopped",
            "end_reason": "operator_stop",
            "operator_requests": evidence,
        }
    )
    assert stopped is not None and stopped.frame["operator_requests"] == evidence


def test_episode_start_records_operator_request():
    ex = Experiment.load(CONFIG)
    body = MockBackend(ex.body.arms)
    body.connect()
    body.prepare()
    try:
        records = []
        runner = WorkflowControlRunner(
            ex,
            ex.episodes,
            body,
            emit_manifest=lambda _: None,
            emit_record=records.append,
            emit_decision=lambda *_: None,
        )
        aligner = WorkflowAligner(ex, dataflow_id="local")
        origin = {
            "request_kind": "trial_start",
            "key_event": {"key": "N", "pressed": True},
        }
        control = {
            "schema_version": 1,
            "message_type": "trial_control",
            "producer": "experiment",
            "dataflow_id": "local",
            "control_kind": "episode_start",
            "control_sequence": 0,
            "episode_id": ex.episodes[0]["id"],
            "start_request": origin,
        }
        result = aligner.accept_control(control)
        assert result is not None
        runner.handle(result.frame)
        assert records[0]["start_request"] == origin
    finally:
        body.disconnect()
