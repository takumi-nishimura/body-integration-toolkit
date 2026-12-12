"""Deterministic recorded-episode trial-control source for canonical replay."""

import os
from pathlib import Path

from dora import Node

from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.transport import arrow_packet
from body_integration_toolkit.workflow.control_receipt import require_control_receipt
from body_integration_toolkit.workflow.dora_io import DoraInputMux
from body_integration_toolkit.workflow.replay import (
    CanonicalReplayPlan,
    resolve_replay_session,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
    episodes = ex.select(os.environ.get("BIT_EPISODE"))
    plan = CanonicalReplayPlan.load(
        resolve_replay_session(ROOT, os.environ.get("BIT_REPLAY_SESSION"))
    )
    plan.validate_experiment(ex, episodes)
    node = Node()
    dataflow_id = str(node.dataflow_id())
    mux = DoraInputMux(node, dataflow_id=dataflow_id)
    timeout_s = float(os.environ.get("BIT_CONTROL_TIMEOUT_S", "120"))
    streamed = 0
    for control in plan.control_messages(ex, dataflow_id=dataflow_id):
        streamed += 1
        node.send_output("trial_control", arrow_packet(control))
        sequence = control["control_sequence"]
        receipt = mux.wait_input(
            "receipt",
            lambda payload, expected=sequence: (
                payload.get("control_sequence") == expected
            ),
            timeout_s=timeout_s,
        )
        require_control_receipt(receipt, control, dataflow_id)
    print(
        {
            "replay_controls": streamed,
            "episodes": len(plan.episodes),
            "source_session": plan.source_session_id,
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
