"""Experiment-owned trial tick and weight source for the standard dora workflow."""

import os
from pathlib import Path
from time import monotonic_ns

from dora import Node

from body_integration_toolkit.transport import (
    arrow_packet,
    decode_arrow_packet,
)
from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.workflow.control_receipt import require_control_receipt
from body_integration_toolkit.workflow.dora_io import DoraInputMux, is_timeout_event
from body_integration_toolkit.workflow.messages import require_envelope
from body_integration_toolkit.workflow.trial import (
    TRIAL_REQUEST_MESSAGE,
    LiveTrialDriver,
    iter_trial_control_messages,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_interactive(ex, episodes, node, dataflow_id: str, timeout_s: float) -> int:
    driver = LiveTrialDriver(ex, episodes, dataflow_id=dataflow_id)
    pending = None
    receipt_due = next_tick = 0
    sent = 0
    while not driver.finished or pending is not None:
        now = monotonic_ns()
        if pending is None:
            control = driver.next_control(tick_due=now >= next_tick)
            if control is not None:
                node.send_output("trial_control", arrow_packet(control))
                sent += 1
                pending = control
                receipt_due = monotonic_ns() + int(timeout_s * 1e9)
                if control["control_kind"] == "tick":
                    next_tick = now + driver.period_ns
                elif control["control_kind"] == "episode_start":
                    next_tick = now

        timeout = None
        if pending is not None:
            remaining = receipt_due - monotonic_ns()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for receipt {pending['control_sequence']}"
                )
            timeout = remaining / 1e9
        elif driver.active:
            timeout = max(0, next_tick - monotonic_ns()) / 1e9
        event = node.next(timeout=timeout)
        if event is None or event["type"] == "STOP":
            raise RuntimeError("dora stopped before interactive trial completion")
        if is_timeout_event(event):
            continue
        if event["type"] == "ERROR":
            raise RuntimeError(f"Interactive trial failed: {event.get('error')}")
        port = event.get("id")
        if event["type"] == "INPUT_CLOSED":
            if port == "trial_request" and driver.finished:
                continue
            raise RuntimeError(f"{port} closed before interactive trial completion")
        if event["type"] != "INPUT":
            continue
        payload = decode_arrow_packet(event["value"])
        if port == "trial_request":
            require_envelope(payload, TRIAL_REQUEST_MESSAGE, dataflow_id)
            result = driver.accept_request(payload)
            if not result["accepted"]:
                node.log_warn(f"dropping trial request: {result}")
        elif port == "receipt":
            if pending is None:
                raise RuntimeError(f"Unexpected trial receipt: {payload}")
            require_control_receipt(payload, pending, dataflow_id)
            pending = None
    return sent


def main() -> None:
    ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
    episodes = ex.select(os.environ.get("BIT_EPISODE"))
    node = Node()
    dataflow_id = str(node.dataflow_id())
    timeout_s = float(os.environ.get("BIT_CONTROL_TIMEOUT_S", "120"))
    if ex.input_source in {"keyboard", "mixed"}:
        sent = _run_interactive(ex, episodes, node, dataflow_id, timeout_s)
        print({"workflow_controls": sent, "episodes": len(episodes)}, flush=True)
        return
    mux = DoraInputMux(node, dataflow_id=dataflow_id)
    messages = iter_trial_control_messages(ex, episodes, dataflow_id=dataflow_id)
    streamed = 0
    for control in messages:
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
    print({"workflow_controls": streamed, "episodes": len(episodes)}, flush=True)


if __name__ == "__main__":
    main()
