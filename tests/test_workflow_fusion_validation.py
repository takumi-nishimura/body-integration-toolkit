import pytest

from body_integration_toolkit.controllers.correlation import (
    FusionCorrelation,
    require_body_result_envelope,
)
from body_integration_toolkit.workflow.backend_client import (
    RemoteBackendError,
    RemoteBodyBackend,
)
from body_integration_toolkit.workflow.body_server import (
    BODY_REQUEST_MESSAGE,
    BODY_RESULT_MESSAGE,
)
from body_integration_toolkit.workflow.messages import WorkflowMessageError

DATAFLOW_ID = "fusion-validation-test"


def test_fusion_correlation_comes_from_the_validated_frame_and_completes_requests():
    correlation = FusionCorrelation(dataflow_id=DATAFLOW_ID)
    frame = {"type": "tick", "episode_id": "equal", "tick": 2}

    control = correlation.begin({"control_sequence": 8}, frame)

    assert control == {
        "control_sequence": 8,
        "control_kind": "tick",
        "episode_id": "equal",
        "tick": 2,
    }
    assert correlation.control_sequence == 8
    assert correlation.body_request(
        {"operation": "advance", "request_id": 4, "dt_ns": 20_000_000}
    ) == {
        "message_type": BODY_REQUEST_MESSAGE,
        "schema_version": 1,
        "dataflow_id": DATAFLOW_ID,
        "producer": "controller",
        "control_sequence": 8,
        "episode_id": "equal",
        "tick": 2,
        "operation": "advance",
        "request_id": 4,
        "dt_ns": 20_000_000,
    }

    correlation.end()

    assert correlation.control_sequence is None
    trailing = correlation.body_request({"operation": "stop", "request_id": 5})
    assert "control_sequence" not in trailing
    assert "episode_id" not in trailing
    assert "tick" not in trailing


def test_fusion_correlation_rejects_conflicting_request_fields_before_sending():
    correlation = FusionCorrelation(dataflow_id=DATAFLOW_ID)
    correlation.begin(
        {"control_sequence": 8},
        {"type": "tick", "episode_id": "equal", "tick": 2},
    )

    with pytest.raises(RemoteBackendError, match="body request tick conflict"):
        correlation.body_request({"operation": "capture", "request_id": 4, "tick": 3})


def test_body_result_envelope_validation_is_scoped_to_the_wire_envelope():
    response = {
        "message_type": BODY_RESULT_MESSAGE,
        "schema_version": 1,
        "dataflow_id": DATAFLOW_ID,
        "producer": "backend",
    }

    assert require_body_result_envelope(response, DATAFLOW_ID) is response
    with pytest.raises(RemoteBackendError, match="producer"):
        require_body_result_envelope(
            {**response, "producer": "controller"}, DATAFLOW_ID
        )
    with pytest.raises(WorkflowMessageError, match="expected body_result"):
        require_body_result_envelope(
            {**response, "message_type": "body_request"}, DATAFLOW_ID
        )


def _enriched_request(request):
    return {
        "message_type": BODY_REQUEST_MESSAGE,
        "schema_version": 1,
        "dataflow_id": DATAFLOW_ID,
        "producer": "controller",
        "control_sequence": 8,
        "episode_id": "equal",
        "tick": 2,
        **request,
    }


def test_remote_backend_sends_and_validates_the_exact_enriched_request():
    sent = []

    def rpc(request):
        sent.append(request)
        return {
            **request,
            "ok": True,
            "error": None,
            "lifecycle_state": "CONNECTED",
        }

    remote = RemoteBodyBackend(rpc, request_enricher=_enriched_request)
    remote.advance(20_000_000)

    assert sent == [
        {
            "message_type": BODY_REQUEST_MESSAGE,
            "schema_version": 1,
            "dataflow_id": DATAFLOW_ID,
            "producer": "controller",
            "control_sequence": 8,
            "episode_id": "equal",
            "tick": 2,
            "operation": "advance",
            "request_id": 1,
            "dt_ns": 20_000_000,
        }
    ]


def test_remote_backend_response_validation_uses_enriched_correlation():
    def rpc(request):
        return {
            **request,
            "tick": 3,
            "ok": True,
            "error": None,
            "lifecycle_state": "CONNECTED",
        }

    remote = RemoteBodyBackend(rpc, request_enricher=_enriched_request)

    with pytest.raises(RemoteBackendError, match="tick mismatch"):
        remote.advance(20_000_000)


@pytest.mark.parametrize(
    "key,value",
    [
        ("control_sequence", True),
        ("tick", False),
        ("tick", 0.0),
        ("schema_version", True),
        ("producer", "foreign"),
        ("dataflow_id", "foreign"),
    ],
)
def test_fusion_correlation_protects_envelope_and_integer_fields(key, value):
    correlation = FusionCorrelation(dataflow_id=DATAFLOW_ID)
    correlation.begin(
        {"control_sequence": 1}, {"type": "tick", "episode_id": "equal", "tick": 0}
    )
    with pytest.raises(RemoteBackendError, match="conflict"):
        correlation.body_request({"operation": "capture", "request_id": 1, key: value})
