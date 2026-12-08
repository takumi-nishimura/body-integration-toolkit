"""dora source and controller for an ordered, finite synthetic experiment."""

import os
import sys
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
from dora import Node

from body_integration_toolkit.provenance import capture_dora_dataflow
from body_integration_toolkit.runtime import run_session
from body_integration_toolkit.scenario import Experiment, packets

ROOT = Path(__file__).resolve().parents[1]


def _receive(node, port):
    for event in node:
        if event["type"] == "INPUT" and event["id"] == port:
            values = event["value"].to_pylist()
            if len(values) != 1:
                raise ValueError(f"Expected one message on {port}")
            return values[0]
        if event["type"] in {"STOP", "INPUT_CLOSED", "ERROR"}:
            break
    raise RuntimeError(f"dora stopped before receiving {port}")


def source(node, ex, episodes):
    # A receipt permits the next logical tick. Wall time never changes input increments.
    for index, packet in enumerate(packets(ex, episodes)):
        node.send_output("packet", pa.array([{"sequence": index, "payload": packet}]))
        if _receive(node, "receipt") != index:
            raise ValueError("Unexpected controller receipt")
    node.send_output("packet", pa.array([{"payload": {"type": "end_of_input"}}]))


def receive_packets(node):
    index = 0
    while True:
        envelope = _receive(node, "packet")
        if envelope["payload"]["type"] == "end_of_input":
            return
        if envelope["sequence"] != index:
            raise ValueError("Missing or out-of-order source packet")
        yield envelope["payload"]
        node.send_output("receipt", pa.array([index], type=pa.int64()))
        index += 1


def capture_every_override(argv=None):
    argv = sys.argv if argv is None else argv
    raw = argv[3] if len(argv) > 3 else os.environ.get("BIT_CAPTURE_EVERY")
    if raw in (None, ""):
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            "The dora capture interval must be a positive integer"
        ) from exc
    if value < 1:
        raise ValueError("The dora capture interval must be a positive integer")
    return value


def main():
    if len(sys.argv) < 2:
        raise ValueError("Expected a node role")
    role = sys.argv[1]
    # A legacy second argument may name a descriptor. It is only process input;
    # the runtime descriptor supplied by dora is the captured truth.
    ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
    episodes = ex.select(os.environ.get("BIT_EPISODE"))
    node = Node()
    if role == "source":
        source(node, ex, episodes)
    elif role == "controller":
        output = ROOT / os.environ.get("BIT_OUTPUT", "runs/dora-" + uuid4().hex[:12])
        print(f"Writing session to {output}", flush=True)
        capture = capture_dora_dataflow(
            node.dataflow_descriptor(), cwd=Path.cwd(), dataflow_id=node.dataflow_id()
        )
        result = run_session(
            ex,
            episodes,
            receive_packets(node),
            output,
            backend=os.environ["BIT_BACKEND"],
            assets=ROOT / "models",
            transport="dora",
            dataflow=capture,
            capture_every=capture_every_override(),
        )
        print(result, flush=True)
    else:
        raise ValueError(f"Unknown node role {role}")


if __name__ == "__main__":
    main()
