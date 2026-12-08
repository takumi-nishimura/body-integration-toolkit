"""Small synchronous input demultiplexer used by the thin dora workflow nodes."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from time import monotonic
from typing import Any

from ..transport import decode_arrow_packet
from .messages import WorkflowMessageError, WorkflowShutdown


def is_timeout_event(event: dict | None) -> bool:
    return (
        event is not None
        and event.get("type") == "ERROR"
        and ("Receiver timed out" in event.get("error", ""))
    )


class DoraInputMux:
    """Buffer unrelated inputs while waiting for one correlated response.

    The standard experiment applies one-tick backpressure, so unrelated buffering is
    rare. It is still explicit because a body reply can legally interleave with a
    recorder receipt or an aligned input at process boundaries.
    """

    def __init__(self, node, *, dataflow_id: str, max_buffered_per_port: int = 16):
        if max_buffered_per_port < 1:
            raise ValueError("A positive input buffer bound is required")
        self.node = node
        self.dataflow_id = dataflow_id
        self.max_buffered_per_port = max_buffered_per_port
        self._buffers: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        self.closed: set[str] = set()

    def _store(self, port: str, payload: dict[str, Any]) -> None:
        queue = self._buffers[port]
        if len(queue) >= self.max_buffered_per_port:
            raise WorkflowMessageError(f"too many unmatched inputs buffered for {port}")
        queue.append(payload)

    def _check_buffered(
        self, port: str, predicate: Callable[[dict[str, Any]], bool]
    ) -> dict[str, Any] | None:
        queue = self._buffers[port]
        for index, payload in enumerate(queue):
            if predicate(payload):
                del queue[index]
                return payload
        return None

    def wait_input(
        self,
        port: str,
        predicate: Callable[[dict[str, Any]], bool] = lambda _payload: True,
        *,
        timeout_s: float | None,
    ) -> dict[str, Any]:
        buffered = self._check_buffered(port, predicate)
        if buffered is not None:
            return buffered
        if port in self.closed:
            raise WorkflowShutdown(f"dora INPUT_CLOSED while waiting for {port}")
        deadline = monotonic() + timeout_s if timeout_s is not None else None
        while True:
            remaining = deadline - monotonic() if deadline is not None else None
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"timed out waiting for {port}")
            event = self.node.next(timeout=remaining)
            if event is None:
                raise WorkflowShutdown(f"dora input closed while waiting for {port}")
            if is_timeout_event(event):
                raise TimeoutError(f"timed out waiting for {port}")
            kind = event.get("type")
            if kind in {"STOP", "ERROR"}:
                raise WorkflowShutdown(f"dora {kind} while waiting for {port}")
            if kind == "INPUT_CLOSED":
                closed_port = str(event.get("id"))
                self.closed.add(closed_port)
                if closed_port == port:
                    raise WorkflowShutdown(
                        f"dora INPUT_CLOSED while waiting for {port}"
                    )
                continue
            if kind != "INPUT":
                continue
            payload = decode_arrow_packet(event["value"])
            if payload.get("dataflow_id") != self.dataflow_id:
                raise WorkflowShutdown(
                    f"foreign dataflow message on {event.get('id')}: {payload.get('dataflow_id')!r}"
                )
            if event.get("id") == port and predicate(payload):
                return payload
            self._store(str(event.get("id")), payload)

    def wait_closed(self, port: str, *, timeout_s: float) -> None:
        """Wait until one upstream output closes after its final payload was consumed."""
        if port in self.closed:
            return
        deadline = monotonic() + timeout_s
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f"timed out waiting for {port} to close")
            event = self.node.next(timeout=remaining)
            if event is None:
                if port in self.closed:
                    return
                raise WorkflowShutdown(
                    f"dora input closed while waiting for {port} shutdown"
                )
            if is_timeout_event(event):
                raise TimeoutError(f"timed out waiting for {port} to close")
            kind = event.get("type")
            if kind == "INPUT_CLOSED":
                closed_port = str(event.get("id"))
                self.closed.add(closed_port)
                if closed_port == port:
                    return
                continue
            if kind in {"STOP", "ERROR"}:
                raise WorkflowShutdown(f"dora {kind} while waiting for {port} shutdown")
            if kind == "INPUT":
                payload = decode_arrow_packet(event["value"])
                self._store(str(event.get("id")), payload)
