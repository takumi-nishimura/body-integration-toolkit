"""External research-log recorder for the replaceable standard dora workflow."""

import os
from pathlib import Path
from uuid import uuid4

from dora import Node

from body_integration_toolkit.transport import (
    arrow_packet,
    decode_arrow_packet,
    decode_png,
)
from body_integration_toolkit.provenance import capture_dora_dataflow, make_manifest
from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.workflow.body_server import CAMERA_FRAME_MESSAGE
from body_integration_toolkit.workflow.control import (
    CONTROL_MANIFEST_MESSAGE,
    SESSION_RECORD_MESSAGE,
    WORKFLOW_SHUTDOWN_RECORD,
)
from body_integration_toolkit.workflow.dora_io import is_timeout_event
from body_integration_toolkit.workflow.messages import (
    WorkflowShutdown,
    require_envelope,
)
from body_integration_toolkit.workflow.recorder import (
    WorkflowRecorderSession,
    WorkflowRecordStream,
    receipt_for,
)
from body_integration_toolkit.workflow.replay import (
    canonical_replay_provenance,
    resolve_replay_session,
)
from body_integration_toolkit.backends.registry import canonical_backend_kind

ROOT = Path(__file__).resolve().parents[1]
RECORDED_BACKENDS = {
    "sim/mujoco": "mujoco",
    "real/xarm": "xarm",
    "mock": "mock",
}


def main() -> None:
    ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
    episodes = ex.select(os.environ.get("BIT_EPISODE"))
    output = ROOT / os.environ.get("BIT_OUTPUT", "runs/workflow-" + uuid4().hex[:12])
    node = Node()
    dataflow_id = str(node.dataflow_id())
    timeout_s = float(os.environ.get("BIT_CONTROL_TIMEOUT_S", "120"))
    capture = capture_dora_dataflow(
        node.dataflow_descriptor(), cwd=Path.cwd(), dataflow_id=dataflow_id
    )
    backend_nodes = [
        item
        for item in capture.provenance.get("descriptor", {}).get("nodes", [])
        if item.get("id") == "backend"
    ]
    if len(backend_nodes) != 1:
        raise ValueError("standard dataflow needs exactly one backend node")
    backend_node = backend_nodes[0]
    backend_path = str(backend_node.get("path", ""))
    node_env = backend_node.get("env") or {}
    if not isinstance(node_env, dict):
        raise ValueError("backend node env must be a mapping")
    declared_kind = node_env.get("BIT_BACKEND_KIND")
    if declared_kind is not None:
        if not isinstance(declared_kind, str):
            raise ValueError("BIT_BACKEND_KIND must be a string")
        backend = RECORDED_BACKENDS[canonical_backend_kind(declared_kind)]
    elif "backends/sim/mujoco.py" in backend_path:
        backend = "mujoco"
    elif "backends/mock.py" in backend_path:
        backend = "mock"
    elif "backends/real/xarm.py" in backend_path:
        backend = "xarm"
    else:
        raise ValueError(
            "cannot infer backend kind from node path "
            f"{backend_path!r}; declare BIT_BACKEND_KIND on the backend node"
        )
    replay_details = None
    replay_source = os.environ.get("BIT_REPLAY_SESSION")
    if replay_source:
        replay_details = canonical_replay_provenance(
            resolve_replay_session(ROOT, replay_source), capture
        )
    base_manifest = make_manifest(
        ex,
        backend,
        "dora",
        dict(ex.control_parameters),
        episodes,
        ROOT / "models",
        None,
        capture,
    )
    if replay_details is not None:
        base_manifest["replay_provenance"] = replay_details
    recorder = WorkflowRecorderSession(
        output, base_manifest, sealed_files=capture.sealed_files
    )
    stream = WorkflowRecordStream(recorder)
    finished = False

    def acknowledge(ready: list[dict]) -> bool:
        terminal_seen = False
        for message in ready:
            record = message["record"]
            terminal = record.get("type") == WORKFLOW_SHUTDOWN_RECORD
            status = recorder.finalize_shutdown(record) if terminal else None
            node.send_output(
                "record_receipt",
                arrow_packet(
                    receipt_for(
                        message,
                        dataflow_id=dataflow_id,
                        session_status=status,
                        sealed=terminal,
                    )
                ),
            )
            terminal_seen = terminal_seen or terminal
        return terminal_seen

    print(f"Writing workflow session to {output}", flush=True)
    try:
        while not finished:
            # A camera-bearing record is the only downstream wait that may legitimately
            # be pending. Bound that wait; otherwise input closure, not a timer, is the
            # terminal signal because fusion itself synchronizes all other records.
            if stream.pending_records:
                event = node.next(timeout=timeout_s)
            else:
                event = node.next()
            if is_timeout_event(event):
                raise TimeoutError(
                    "timed out waiting for camera frames matching a pending record"
                )
            if event is None or event["type"] in {"STOP", "ERROR"}:
                raise WorkflowShutdown(
                    "dora stopped before the workflow shutdown evidence arrived"
                )
            if event["type"] == "INPUT_CLOSED":
                closed = str(event.get("id"))
                if closed == "record":
                    raise WorkflowShutdown(
                        "record input closed before workflow_shutdown evidence"
                    )
                if closed == "camera_frame" and stream.pending_records:
                    raise WorkflowShutdown(
                        "camera input closed while a camera record was pending"
                    )
                continue
            if event["type"] != "INPUT":
                continue
            if event["id"] == "camera_frame":
                frame = require_envelope(
                    decode_arrow_packet(event["value"], binary_key="png"),
                    CAMERA_FRAME_MESSAGE,
                    dataflow_id,
                )
                if frame.get("producer") != "backend":
                    raise ValueError("camera frame producer mismatch")
                finished = (
                    acknowledge(stream.accept_camera(frame, decode_png(frame["png"])))
                    or finished
                )
            elif event["id"] == "record":
                message = decode_arrow_packet(event["value"])
                if message.get("dataflow_id") != dataflow_id:
                    raise ValueError("foreign recorder message")
                kind = message.get("message_type")
                if kind == CONTROL_MANIFEST_MESSAGE:
                    require_envelope(message, CONTROL_MANIFEST_MESSAGE, dataflow_id)
                    if message.get("producer") != "controller":
                        raise ValueError("control manifest producer mismatch")
                    try:
                        stream.accept_manifest(message)
                    except BaseException as exc:
                        node.send_output(
                            "record_receipt",
                            arrow_packet(
                                receipt_for(
                                    message,
                                    dataflow_id=dataflow_id,
                                    sealed=False,
                                    accepted=False,
                                    error={
                                        "type": type(exc).__name__,
                                        "message": str(exc),
                                    },
                                )
                            ),
                        )
                        raise
                    node.send_output(
                        "record_receipt",
                        arrow_packet(
                            receipt_for(message, dataflow_id=dataflow_id, sealed=False)
                        ),
                    )
                    continue
                require_envelope(message, SESSION_RECORD_MESSAGE, dataflow_id)
                if message.get("producer") != "controller":
                    raise ValueError("session record producer mismatch")
                finished = acknowledge(stream.accept_record(message)) or finished
    except BaseException as exc:
        recorder.abort(exc)
        raise
    print(
        {
            "session": str(output),
            "episodes": len(episodes),
            "records": recorder.records,
            "backend": backend,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
