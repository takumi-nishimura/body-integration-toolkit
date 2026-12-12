import pytest

from body_integration_toolkit.recording import SessionError
from body_integration_toolkit.workflow.control import (
    CONTROL_MANIFEST_MESSAGE,
    SESSION_RECORD_MESSAGE,
    WORKFLOW_SHUTDOWN_RECORD,
)
from body_integration_toolkit.workflow.recorder import (
    RecordRejected,
    assess_workflow_shutdown,
    receipt_for,
    validate_record_receipt,
)

DATAFLOW_ID = "record-validation-test"


def manifest_message():
    return {
        "message_type": CONTROL_MANIFEST_MESSAGE,
        "schema_version": 1,
        "dataflow_id": DATAFLOW_ID,
        "producer": "controller",
        "record_sequence": 0,
        "control_sequence": None,
        "episode_id": "",
    }


def tick_message():
    record = {"type": "tick", "episode_id": "equal", "tick": 2}
    return {
        "message_type": SESSION_RECORD_MESSAGE,
        "schema_version": 1,
        "dataflow_id": DATAFLOW_ID,
        "producer": "controller",
        "record_sequence": 1,
        "control_sequence": 8,
        "episode_id": "equal",
        "tick": 2,
        "record": record,
    }


def test_record_receipt_validation_accepts_matching_manifest_and_tick_receipts():
    manifest = manifest_message()
    manifest_receipt = receipt_for(manifest, dataflow_id=DATAFLOW_ID)
    assert (
        validate_record_receipt(manifest, None, manifest_receipt, DATAFLOW_ID)
        is manifest_receipt
    )

    tick = tick_message()
    tick_receipt = receipt_for(tick, dataflow_id=DATAFLOW_ID)
    assert (
        validate_record_receipt(tick, tick["record"], tick_receipt, DATAFLOW_ID)
        is tick_receipt
    )


@pytest.mark.parametrize(
    "key,wrong",
    [
        ("schema_version", True),
        ("record_sequence", True),
        ("tick", 2.0),
    ],
)
def test_receipt_rejects_equal_values_with_wrong_wire_type(key, wrong):
    message = tick_message()
    receipt = receipt_for(message, dataflow_id=DATAFLOW_ID)
    receipt[key] = wrong
    with pytest.raises((ValueError, SessionError), match="schema|mismatch"):
        validate_record_receipt(message, message["record"], receipt, DATAFLOW_ID)


def test_record_receipt_validation_preserves_recorder_rejection_details():
    message = manifest_message()
    receipt = receipt_for(
        message,
        dataflow_id=DATAFLOW_ID,
        accepted=False,
        error={
            "type": "FileExistsError",
            "message": "Choose a new session directory",
        },
    )

    with pytest.raises(
        RecordRejected,
        match="recorder rejected control_manifest record 0: "
        "FileExistsError: Choose a new session directory",
    ):
        validate_record_receipt(message, None, receipt, DATAFLOW_ID)


def test_record_receipt_validation_rejects_tick_and_sealing_mismatches():
    message = tick_message()
    wrong_tick = receipt_for(message, dataflow_id=DATAFLOW_ID)
    wrong_tick["tick"] = 3
    with pytest.raises(SessionError, match="record receipt tick mismatch"):
        validate_record_receipt(message, message["record"], wrong_tick, DATAFLOW_ID)

    sealed_nonterminal = receipt_for(message, dataflow_id=DATAFLOW_ID, sealed=True)
    with pytest.raises(SessionError, match="record receipt sealing mismatch"):
        validate_record_receipt(
            message, message["record"], sealed_nonterminal, DATAFLOW_ID
        )


def test_terminal_record_receipt_requires_matching_status_and_seal():
    record = {"type": WORKFLOW_SHUTDOWN_RECORD, "session_status": "invalid"}
    message = {
        "message_type": SESSION_RECORD_MESSAGE,
        "schema_version": 1,
        "dataflow_id": DATAFLOW_ID,
        "producer": "controller",
        "record_sequence": 2,
        "control_sequence": None,
        "episode_id": "",
        "record": record,
    }
    receipt = receipt_for(
        message,
        dataflow_id=DATAFLOW_ID,
        session_status="invalid",
        sealed=True,
    )
    assert validate_record_receipt(message, record, receipt, DATAFLOW_ID) is receipt

    wrong_status = receipt_for(
        message,
        dataflow_id=DATAFLOW_ID,
        session_status="complete",
        sealed=True,
    )
    with pytest.raises(SessionError, match="record receipt session status mismatch"):
        validate_record_receipt(message, record, wrong_status, DATAFLOW_ID)


def lifecycle_evidence(*, disconnect_ok=True):
    return {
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
            {
                "operation": "disconnect",
                "request_id": 11,
                "acknowledged": True,
                "ok": disconnect_ok,
                "error": None
                if disconnect_ok
                else {"type": "RuntimeError", "message": "disconnect failed"},
                "lifecycle_state": "DISCONNECTED",
            },
        ],
        "operation_counts": {"stop": 1, "disconnect": 1},
    }


def test_shutdown_assessment_complete_only_with_control_and_lifecycle_evidence():
    evidence = lifecycle_evidence()

    assessment = assess_workflow_shutdown(True, None, evidence)

    assert assessment.error is None
    assert assessment.record == {
        "type": WORKFLOW_SHUTDOWN_RECORD,
        "control_complete": True,
        "session_status": "complete",
        "end_reason": "input_end",
        "primary_error": None,
        "body_shutdown": evidence,
    }


def test_shutdown_assessment_incomplete_disconnect_evidence_is_invalid():
    assessment = assess_workflow_shutdown(
        True, None, lifecycle_evidence(disconnect_ok=False)
    )

    assert isinstance(assessment.error, SessionError)
    assert str(assessment.error) == (
        "backend stop/disconnect acknowledgements did not prove a complete shutdown"
    )
    assert assessment.record["session_status"] == "invalid"
    assert assessment.record["end_reason"] == (
        "SessionError: backend stop/disconnect acknowledgements did not prove "
        "a complete shutdown"
    )
    assert assessment.record["primary_error"] == {
        "type": "SessionError",
        "message": (
            "backend stop/disconnect acknowledgements did not prove a complete shutdown"
        ),
        "notes": [],
    }


def test_shutdown_assessment_preserves_the_primary_error_and_interrupt_status():
    primary = RuntimeError("boom")
    assessment = assess_workflow_shutdown(True, primary, lifecycle_evidence())

    assert assessment.error is primary
    assert assessment.record["session_status"] == "invalid"
    assert assessment.record["end_reason"] == "RuntimeError: boom"
    assert assessment.record["primary_error"] == {
        "type": "RuntimeError",
        "message": "boom",
        "notes": [],
    }

    interrupted = assess_workflow_shutdown(
        True, KeyboardInterrupt(), lifecycle_evidence()
    )
    assert interrupted.record["session_status"] == "interrupted"


def test_shutdown_assessment_incomplete_control_without_an_error_stays_invalid():
    assessment = assess_workflow_shutdown(False, None, lifecycle_evidence())

    assert assessment.error is None
    assert assessment.record["session_status"] == "invalid"
    assert assessment.record["end_reason"] == "control stream ended before completion"
    assert assessment.record["primary_error"] is None
