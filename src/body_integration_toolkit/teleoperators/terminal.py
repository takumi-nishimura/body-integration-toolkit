"""Reusable live terminal logic for one independent participant client."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns, time_ns
from typing import Any

from ..transport import rgb_sha256
from .keyboard_input import KeyboardInput

_CONTROL_KEYS = {"ENTER", "N", "ESCAPE", "CLOSE"}


@dataclass(frozen=True)
class ParticipantScript:
    """Finite scripted key edges plus the file identity reported in input streams."""

    events: tuple[dict, ...]
    sha256: str
    path: str

    @property
    def identity(self) -> dict:
        return {
            "kind": "scripted_file",
            "sha256": self.sha256,
            "path": self.path,
            "event_count": len(self.events),
        }


def _parse_scripted_events(text: str) -> tuple[dict, ...]:
    raw = json.loads(text)
    if not isinstance(raw, list):
        raise TypeError("A participant script must be a list of key events")
    events = []
    last = -1
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("A participant script event must be an object")
        at = item.get("at")
        key = item.get("key")
        pressed = item.get("pressed")
        if type(at) is not int or at < 0 or at < last:
            raise ValueError("Script event ticks must be nonnegative and ordered")
        if not isinstance(key, str) or not key or type(pressed) is not bool:
            raise ValueError("Script events need a key and boolean pressed state")
        last = at
        events.append({"at": at, "key": key.upper(), "pressed": pressed})
    return tuple(events)


def load_participant_script(path: Path) -> ParticipantScript:
    """Load a finite script and hash its exact source bytes for provenance."""
    data = path.read_bytes()
    return ParticipantScript(
        _parse_scripted_events(data.decode("utf-8")),
        sha256(data).hexdigest(),
        str(path),
    )


def load_scripted_events(path: Path) -> tuple[dict, ...]:
    """Load deterministic key edges used by automated local terminal examples."""
    return load_participant_script(path).events


def inline_script_identity(events: tuple[dict, ...]) -> dict:
    """Identify caller-supplied script edges when no script file path exists."""
    canonical = json.dumps(list(events), separators=(",", ":"), sort_keys=True)
    return {
        "kind": "scripted_inline",
        "sha256": sha256(canonical.encode("utf-8")).hexdigest(),
        "event_count": len(events),
    }


def presentation_payload_error(frame: dict, rgb) -> str | None:
    """Check decoded pixels against the byte hash and size requested by the controller."""
    width = frame.get("width")
    height = frame.get("height")
    if (
        type(width) is not int
        or type(height) is not int
        or width != rgb.shape[1]
        or height != rgb.shape[0]
    ):
        return "payload_size_mismatch"
    if frame.get("payload_sha256") != rgb_sha256(rgb):
        return "payload_hash_mismatch"
    return None


class ParticipantTerminalRuntime:
    """Integrate one participant's two-arm keyboard stream without dora imports.

    Key edges affect the interval after their observation, matching the local
    keyboard runner. If terminal sampling itself stalls, held time and queued
    motion edges are discarded; fusion separately treats missing packets as stale.
    """

    def __init__(
        self,
        operator_id: str,
        destination: str,
        arm_ids: tuple[str, ...] | list[str],
        *,
        dataflow_id: str,
        period_ns: int,
        linear_speed_m_s: float = 0.10,
        angular_speed_rad_s: float = 0.50,
        scripted_events: tuple[dict, ...] = (),
        script_identity: dict | None = None,
        clock=monotonic_ns,
        source_epoch: int | None = None,
        grippers: tuple[str, ...] | list[str] = (),
        gripper_speed_fraction_s: float = 0.5,
        initial_opening_fractions: dict[str, float] | None = None,
        human_origin: dict | None = None,
    ) -> None:
        if not operator_id or not destination or not dataflow_id:
            raise ValueError(
                "Participant, destination and dataflow IDs must be nonempty"
            )
        if type(period_ns) is not int or period_ns <= 0:
            raise ValueError("The participant sampling period must be positive")
        self.operator_id = operator_id
        self.destination = destination
        self.dataflow_id = dataflow_id
        self.period_ns = period_ns
        self.stall_ns = max(250_000_000, 2 * period_ns)
        self.source_epoch = (
            time_ns() // 1_000_000 if source_epoch is None else source_epoch
        )
        if type(self.source_epoch) is not int or self.source_epoch < 0:
            raise ValueError("source_epoch must be a nonnegative integer")
        self._arm_ids = tuple(arm_ids)
        self._linear_speed = linear_speed_m_s
        self._angular_speed = angular_speed_rad_s
        self._script_source = tuple(scripted_events)
        if script_identity is None and scripted_events:
            script_identity = inline_script_identity(self._script_source)
        self._script_identity = dict(script_identity) if script_identity else None
        self._grippers = tuple(grippers)
        self._gripper_speed = gripper_speed_fraction_s
        self._initial_openings = dict(initial_opening_fractions or {})
        self._human_origin = (
            dict(human_origin) if human_origin else {"kind": "human_window"}
        )
        self._keyboard = self._new_keyboard()
        self._scripted = list(scripted_events)
        self._clock = clock
        self._sequence = 0
        self._ack_sequence = 0
        self._last_sample_ns: int | None = None
        self.session_id: str | None = None

    def _new_keyboard(self) -> KeyboardInput:
        return KeyboardInput(
            self._arm_ids,
            operator_id=self.operator_id,
            linear_speed_m_s=self._linear_speed,
            angular_speed_rad_s=self._angular_speed,
            grippers=self._grippers,
            gripper_speed_fraction_s=self._gripper_speed,
            initial_opening_fractions=self._initial_openings,
        )

    def restart(self, session_id: str | None = None) -> None:
        """Restart input integration and scripted edges at a session boundary."""
        self._keyboard = self._new_keyboard()
        self._scripted = list(self._script_source)
        self._sequence = 0
        self._ack_sequence = 0
        self._last_sample_ns = None
        self.session_id = session_id

    def status_text(self) -> str:
        return self._keyboard.status_text()

    def _events_for(
        self, sequence: int, window_events: list[tuple]
    ) -> list[tuple[str, bool, str, int | None]]:
        scripted: list[tuple[str, bool, str, int | None]] = []
        while self._scripted and self._scripted[0]["at"] <= sequence:
            item = self._scripted.pop(0)
            assert self._script_identity is not None
            scripted.append(
                (item["key"], item["pressed"], self._script_identity["kind"], None)
            )
        manual = []
        for item in window_events:
            key, pressed = item[0], item[1]
            event_time = item[2] if len(item) > 2 else None
            origin = item[3] if len(item) > 3 else "human_window"
            manual.append((key, pressed, origin, event_time))
        return [*scripted, *manual]

    def sample_input(self, window_events: list[tuple]) -> dict[str, Any]:
        """Close one input interval and return the versioned stream payload."""
        now = self._clock()
        sequence = self._sequence
        if self._last_sample_ns is None:
            elapsed = 0
            stalled = False
        else:
            elapsed = max(0, now - self._last_sample_ns)
            stalled = elapsed > self.stall_ns
            if stalled:
                elapsed = 0
        if stalled:
            self._keyboard.clear_held()
        sample = self._keyboard.sample(
            tick=sequence,
            time_ns=sequence * self.period_ns,
            period_ns=self.period_ns,
            elapsed_ns=elapsed,
        )
        edges = self._events_for(sequence, window_events)
        events = []
        for key, pressed, origin, event_time in edges:
            key = key.upper()
            if type(event_time) is not int or event_time < 0 or event_time > now:
                event_time = now
            events.append(
                {
                    "key": key,
                    "pressed": pressed,
                    "client_time_ns": event_time,
                    "origin": origin,
                }
            )
            if key in _CONTROL_KEYS:
                continue
            if key == "FOCUS_LOST":
                if pressed:
                    self._keyboard.clear_held()
                continue
            if stalled:
                continue
            self._keyboard.handle_key(key, pressed)
        self._last_sample_ns = now
        self._sequence += 1
        scripted = self._script_identity is not None
        return {
            "message_type": "participant_input",
            "schema_version": 1,
            "dataflow_id": self.dataflow_id,
            "session_id": self.session_id,
            "participant": self.operator_id,
            "input_adapter": (
                "participant_scripted_keyboard_terminal"
                if scripted
                else "participant_keyboard_terminal"
            ),
            "input_origin": (
                dict(self._script_identity)
                if self._script_identity is not None
                else dict(self._human_origin)
            ),
            "source_epoch": self.source_epoch,
            "sequence": sequence,
            "client_time_ns": now,
            "client_clock_id": "local_monotonic_ns",
            "period_ns": self.period_ns,
            "input_stalled": stalled,
            "poses": {arm: sample[arm][self.operator_id]["pose"] for arm in sample},
            "samples": {arm: sample[arm][self.operator_id] for arm in sample},
            "key_events": events,
        }

    def accepts_presentation(self, frame: dict) -> bool:
        """Check the active session and recipient before displaying any pixels."""
        return (
            self.session_id is not None
            and frame.get("session_id") == self.session_id
            and frame.get("participant") == self.operator_id
            and frame.get("destination") == self.destination
            and frame.get("dataflow_id") == self.dataflow_id
            and frame.get("message_type") == "presentation_frame"
            and frame.get("schema_version") == 1
        )

    def presentation_ack(
        self, frame: dict, proof: dict, display_time_ns: int
    ) -> dict[str, Any] | None:
        """Acknowledge only frames addressed to this terminal and session."""
        if not self.accepts_presentation(frame):
            return None
        sequence = self._ack_sequence
        self._ack_sequence += 1
        return {
            "message_type": "presentation_ack",
            "schema_version": 1,
            "dataflow_id": self.dataflow_id,
            "session_id": frame.get("session_id"),
            "frame_id": frame.get("frame_id"),
            "delivery_id": frame.get("delivery_id"),
            "destination": self.destination,
            "participant": self.operator_id,
            "camera": frame.get("camera"),
            "command_time_ns": frame.get("command_time_ns"),
            "display_time_ns": display_time_ns,
            "display_clock_id": "local_monotonic_ns",
            "source_epoch": self.source_epoch,
            "sequence": sequence,
            "probe": proof,
        }
