"""Deterministic scripted participant source node."""

import os
import sys
from pathlib import Path

from dora import Node

from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.sources import ScriptedSource
from body_integration_toolkit.transport import arrow_packet, decode_arrow_packet
from body_integration_toolkit.workflow.messages import require_envelope
from body_integration_toolkit.workflow.trial import CONTROL_MESSAGE

ROOT = Path(__file__).resolve().parents[2]


def main(alternate: bool | None = None) -> None:
    if len(sys.argv) < 2:
        raise ValueError("Usage: sources/scripted.py PARTICIPANT [--alternate]")
    participant = sys.argv[1]
    if alternate is None:
        alternate = "--alternate" in sys.argv[2:]
    ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
    node = Node()
    dataflow_id = str(node.dataflow_id())
    source = ScriptedSource.from_experiment(
        ex, participant, dataflow_id=dataflow_id, alternate=alternate
    )
    while True:
        event = node.next()
        if event is None or event["type"] in {"STOP", "ERROR", "INPUT_CLOSED"}:
            return
        if event["type"] != "INPUT" or event["id"] != "trial_control":
            continue
        control = require_envelope(
            decode_arrow_packet(event["value"]), CONTROL_MESSAGE, dataflow_id
        )
        pose = source.handle_control(control)
        if pose is not None:
            node.send_output("participant_pose", arrow_packet(pose))
        if control.get("control_kind") == "session_end":
            return


if __name__ == "__main__":
    main()
