"""Join independent participant inputs, resolve frames/clocks and retarget them."""

import os
from pathlib import Path

from dora import Node

from body_integration_toolkit.transport import (
    arrow_packet,
    decode_arrow_packet,
)
from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.workflow.alignment import WorkflowAligner
from body_integration_toolkit.workflow.messages import require_envelope
from body_integration_toolkit.sources.pose_envelope import PARTICIPANT_POSE_MESSAGE
from body_integration_toolkit.workflow.trial import CONTROL_MESSAGE

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
    node = Node()
    dataflow_id = str(node.dataflow_id())
    aligner = WorkflowAligner(ex, dataflow_id=dataflow_id)
    completed = False
    while True:
        event = node.next()
        if event is None or event["type"] in {"STOP", "ERROR"}:
            if completed:
                return
            raise RuntimeError("dora stopped before the aligned input stream completed")
        if event["type"] == "INPUT_CLOSED":
            if completed:
                return
            raise RuntimeError(
                f"input closed before alignment completed: {event.get('id')}"
            )
        if event["type"] != "INPUT":
            continue
        payload = decode_arrow_packet(event["value"])
        result = None
        if event["id"] == "trial_control":
            control = require_envelope(payload, CONTROL_MESSAGE, dataflow_id)
            result = aligner.accept_control(control)
        elif event["id"].startswith("participant_pose_"):
            pose = require_envelope(payload, PARTICIPANT_POSE_MESSAGE, dataflow_id)
            if (
                event["id"]
                != f"participant_pose_{str(pose.get('participant_id', '')).lower()}"
            ):
                raise ValueError("participant pose does not match its wired port")
            result = aligner.accept_pose(pose)
        else:
            continue
        if result is not None:
            node.send_output(
                "aligned_input",
                arrow_packet(
                    WorkflowAligner.envelope(result.frame, result.control, dataflow_id)
                ),
            )
            if result.control.get("control_kind") == "session_end":
                completed = True


if __name__ == "__main__":
    main()
