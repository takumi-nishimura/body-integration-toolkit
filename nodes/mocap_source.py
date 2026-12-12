"""Shared Motive receiver node publishing complete ``mocap_frame`` messages."""

import os
import sys
import time
from pathlib import Path

from dora import Node

from body_integration_toolkit.scenario import Experiment
from body_integration_toolkit.sources import (
    MotiveStreamConfig,
    MotiveStreamSource,
    encode_mocap_frame,
)
from body_integration_toolkit.transport import arrow_packet
from body_integration_toolkit.workflow.dora_io import is_timeout_event

ROOT = Path(__file__).resolve().parents[1]


def stream_config() -> MotiveStreamConfig:
    stream_id = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.environ.get("BIT_MOCAP_STREAM", "motive_main")
    )
    spec = {}
    if "BIT_CONFIG" in os.environ:
        ex = Experiment.load(ROOT / os.environ["BIT_CONFIG"])
        spec = (ex.config.get("streams") or {}).get(stream_id, {})
    return MotiveStreamConfig.from_mapping(stream_id, spec)


def main() -> None:
    node = Node()
    dataflow_id = str(node.dataflow_id())
    source = MotiveStreamSource(stream_config())
    source.connect()
    try:
        while True:
            event = node.next(timeout=0.002)
            if (
                event is not None
                and not is_timeout_event(event)
                and event["type"] in {"STOP", "ERROR", "INPUT_CLOSED"}
            ):
                return
            frame = source.poll()
            if frame is not None:
                node.send_output(
                    "mocap_frame",
                    arrow_packet(encode_mocap_frame(frame, dataflow_id=dataflow_id)),
                )
            if event is None:
                time.sleep(0.001)
    finally:
        source.disconnect()


if __name__ == "__main__":
    main()
