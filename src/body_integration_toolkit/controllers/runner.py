"""Shared dora controller-node orchestration around WorkflowControlRunner.

The runner owns only the boundary: it validates aligned frames, correlates body
RPCs and record receipts, emits control receipts and decides the terminal shutdown
record. Control decisions stay in ControlEpisode with the registered controller.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .._resources import CHECKOUT, PACKAGE_DIR
from ..runtime import backend_lifecycle
from ..scenario import Experiment
from ..transport import arrow_packet
from ..workflow.alignment import require_aligned_frame
from ..workflow.backend_client import RemoteBackendError, RemoteBodyBackend
from ..workflow.body_server import BODY_RESULT_MESSAGE
from ..workflow.control import (
    FUSION_CANDIDATE_MESSAGE,
    SESSION_RECORD_MESSAGE,
    WorkflowControlRunner,
)
from ..workflow.control_receipt import control_receipt_for
from ..workflow.dora_io import DoraInputMux
from ..workflow.messages import require_envelope
from ..workflow.recorder import (
    RecordRejected,
    assess_workflow_shutdown,
    validate_record_receipt,
)
from .base import ControllerConfig
from .correlation import FusionCorrelation
from .registry import create_controller, resolve_controller_type

__all__ = ["require_body_result", "run_controller_node", "validate_producers"]


def _create_node() -> Any:
    from dora import Node

    return Node()


def validate_producers(controller_producer: str, backend_producer: str) -> None:
    """Require two distinct, nonempty producer identities for the RPC boundary."""
    for name, value in (
        ("controller_producer", controller_producer),
        ("backend_producer", backend_producer),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a nonempty string")
    if controller_producer == backend_producer:
        raise ValueError("controller and backend producers must differ")


def require_body_result(
    response: dict[str, Any], dataflow_id: str, backend_producer: str
) -> dict[str, Any]:
    """Validate the wire envelope and producer of one correlated body result."""
    require_envelope(response, BODY_RESULT_MESSAGE, dataflow_id)
    if response.get("producer") != backend_producer:
        raise RemoteBackendError("transport", "body result producer mismatch")
    return response


def _capture_every() -> int | None:
    raw = os.environ.get("BIT_CAPTURE_EVERY")
    if raw in (None, ""):
        return None
    value = int(raw)
    if value < 1:
        raise ValueError("BIT_CAPTURE_EVERY must be a positive integer")
    return value


def run_controller_node(
    controller_type: str = "weighted_fusion",
    *,
    mode_override: str | None = None,
    controller_producer: str = "controller",
    backend_producer: str = "backend",
    root: Path | None = None,
) -> None:
    """Run one dora controller node until the aligned input stream completes.

    BIT_CONFIG is resolved against root, which defaults to the standard config bundle's root.
    The controller type and reference mode are validated before the dora node is
    created. Every emitted record, decision, body request and control receipt
    carries controller_producer; every body result must carry backend_producer.
    """
    validate_producers(controller_producer, backend_producer)
    base = (CHECKOUT or PACKAGE_DIR) if root is None else Path(root)
    ex = Experiment.load(base / os.environ["BIT_CONFIG"])
    episodes = ex.select(os.environ.get("BIT_EPISODE"))
    config = ControllerConfig.from_control(
        ex.control_parameters,
        controller_type=controller_type,
        mode_override=mode_override,
    )
    controller_class = resolve_controller_type(config.controller_type)
    create_controller(config)
    capture_every = _capture_every()

    node = _create_node()
    dataflow_id = str(node.dataflow_id())
    mux = DoraInputMux(node, dataflow_id=dataflow_id)
    timeout_s = float(os.environ.get("BIT_CONTROL_TIMEOUT_S", "120"))
    record_counter = 0
    manifest_submitted = False
    correlation = FusionCorrelation(dataflow_id=dataflow_id)

    def body_request(fields: dict) -> dict:
        return {**correlation.body_request(fields), "producer": controller_producer}

    def rpc(request: dict) -> dict:
        node.send_output("body_request", arrow_packet(request))
        response = mux.wait_input(
            "body_result",
            lambda payload, expected=request["request_id"]: (
                payload.get("request_id") == expected
            ),
            timeout_s=timeout_s,
        )
        return require_body_result(response, dataflow_id, backend_producer)

    def wait_record_receipt(message: dict, record: dict | None) -> dict:
        sequence = message["record_sequence"]
        receipt = mux.wait_input(
            "record_receipt",
            lambda payload, expected=sequence: (
                payload.get("record_sequence") == expected
            ),
            timeout_s=timeout_s,
        )
        return validate_record_receipt(message, record, receipt, dataflow_id)

    def emit_manifest(payload: dict) -> None:
        nonlocal record_counter, manifest_submitted
        sequence = record_counter
        message = {
            **payload,
            "dataflow_id": dataflow_id,
            "producer": controller_producer,
            "record_sequence": sequence,
            "control_sequence": correlation.control_sequence,
            "episode_id": "",
        }
        manifest_submitted = True
        node.send_output("record", arrow_packet(message))
        record_counter += 1
        try:
            wait_record_receipt(message, None)
        except RecordRejected:
            manifest_submitted = False
            raise

    def emit_record(record: dict) -> None:
        nonlocal record_counter
        sequence = record_counter
        message = {
            "message_type": SESSION_RECORD_MESSAGE,
            "schema_version": 1,
            "dataflow_id": dataflow_id,
            "producer": controller_producer,
            "record_sequence": sequence,
            "control_sequence": correlation.control_sequence,
            "episode_id": record.get("episode_id", ""),
            "record": record,
        }
        if "tick" in record:
            message["tick"] = record["tick"]
        node.send_output("record", arrow_packet(message))
        record_counter += 1
        wait_record_receipt(message, record)

    def emit_decision(frame: dict, arm: str, decision) -> None:
        message = {
            "message_type": FUSION_CANDIDATE_MESSAGE,
            "schema_version": 1,
            "dataflow_id": dataflow_id,
            "producer": controller_producer,
            "control_sequence": correlation.control_sequence,
            "episode_id": frame.get("episode_id"),
            "tick": frame.get("tick"),
            "time_ns": frame.get("time_ns"),
            "decision_ns": frame.get("decision_ns"),
            "target_id": arm,
            "decision": asdict(decision),
        }
        node.send_output("fusion_candidate", arrow_packet(message))

    body = RemoteBodyBackend(rpc, request_enricher=body_request)
    ticks = 0
    runner: WorkflowControlRunner | None = None
    primary: BaseException | None = None
    try:
        with backend_lifecycle(body) as backend:
            runner = WorkflowControlRunner(
                ex,
                episodes,
                backend,
                emit_manifest=emit_manifest,
                emit_record=emit_record,
                emit_decision=emit_decision,
                controller_type=controller_class,
                mode=mode_override,
                capture_every=capture_every,
            )
            runner.start()
            input_timeout = (
                None if ex.input_source in {"keyboard", "mixed"} else timeout_s
            )
            while not runner.finished:
                aligned = mux.wait_input("aligned_input", timeout_s=input_timeout)
                frame = require_aligned_frame(aligned, dataflow_id)
                control = correlation.begin(aligned, frame)
                runner.handle(frame)
                ticks += int(frame.get("type") == "tick")
                receipt = control_receipt_for(control, dataflow_id=dataflow_id)
                receipt["producer"] = controller_producer
                node.send_output("control_receipt", arrow_packet(receipt))
                correlation.end()
            mux.wait_closed("aligned_input", timeout_s=timeout_s)
    except BaseException as exc:  # noqa: BLE001 - shutdown evidence must be best-effort.
        primary = exc

    evidence = body.shutdown_evidence()
    control_complete = runner is not None and runner.finished
    assessment = assess_workflow_shutdown(control_complete, primary, evidence)
    shutdown_error = assessment.error
    shutdown_record = assessment.record

    terminal_error = None
    if manifest_submitted:
        try:
            emit_record(shutdown_record)
        except BaseException as exc:  # noqa: BLE001 - preserve the primary failure.
            terminal_error = exc

    if shutdown_error is not None:
        if terminal_error is not None:
            shutdown_error.add_note(
                "workflow shutdown record failed: "
                f"{type(terminal_error).__name__}: {terminal_error}"
            )
        raise shutdown_error
    if terminal_error is not None:
        raise terminal_error
    print({"workflow_ticks": ticks, "episodes": len(episodes)}, flush=True)
