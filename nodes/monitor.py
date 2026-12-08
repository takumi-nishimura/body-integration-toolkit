"""Passive fork consumer exposing workflow candidates, states and receipts."""

import json
import os
from pathlib import Path

from dora import Node

from body_integration_toolkit.transport import decode_arrow_packet

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    node = Node()
    dataflow_id = str(node.dataflow_id())
    raw_output = os.environ.get("BIT_MONITOR_OUTPUT")
    stream = None
    counts = {}
    expected = {"fusion_candidate", "body_result", "body_state", "control_receipt"}
    closed = set()
    if raw_output:
        output = ROOT / raw_output
        output.parent.mkdir(parents=True, exist_ok=True)
        stream = output.open("x", encoding="utf-8")
    try:
        while True:
            event = node.next()
            if event is None or event["type"] == "STOP":
                break
            if event["type"] == "INPUT_CLOSED":
                closed.add(str(event.get("id")))
                if expected <= closed:
                    break
                continue
            if event["type"] == "ERROR":
                raise RuntimeError("dora monitor input failed")
            if event["type"] != "INPUT":
                continue
            payload = decode_arrow_packet(event["value"])
            if payload.get("dataflow_id") != dataflow_id:
                raise ValueError("foreign workflow monitor message")
            kind = payload.get("message_type")
            counts[kind] = counts.get(kind, 0) + 1
            if stream is not None:
                stream.write(
                    json.dumps(
                        {"port": event["id"], "message": payload},
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        if stream is not None:
            stream.flush()
        print({"monitor_counts": counts, "output": raw_output}, flush=True)
    finally:
        if stream is not None:
            stream.close()


if __name__ == "__main__":
    main()
