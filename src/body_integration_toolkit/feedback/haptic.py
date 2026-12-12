"""Haptic stimulus contract with expiry and strictly separated stimulus kinds.

Force, vibration and contact are different physical quantities with separate
schemas. Extension kinds keep named, structured values instead of a bare scalar,
and active stimuli are tracked per device and kind, so nothing here collapses
them into one shared scalar (DESIGN 8.4). Device control laws and numeric limits
are deliberately left to a later device-specific design.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any, Protocol, runtime_checkable

from ..transport import is_field_dict
from .base import HOST_MONOTONIC_CLOCK, FeedbackError

HAPTIC_STIMULUS_MESSAGE = "haptic_stimulus"
HAPTIC_ACK_MESSAGE = "haptic_ack"
# Well-known kinds with a common schema. Additional kind names remain available
# to device-specific extensions, provided their values stay structured.
HAPTIC_KINDS = ("force", "vibration", "contact")
# Required value fields per well-known kind. Kinds may not borrow each other's fields.
_VALUE_FIELDS: dict[str, frozenset[str]] = {
    "force": frozenset({"vector_n", "frame_id"}),
    "vibration": frozenset({"amplitude", "frequency_hz"}),
    "contact": frozenset({"in_contact"}),
}
_OPTIONAL_FIELDS: dict[str, frozenset[str]] = {
    "force": frozenset(),
    "vibration": frozenset(),
    "contact": frozenset({"location"}),
}


class HapticDeviceUnavailableError(FeedbackError):
    """No haptic device is connected for the requested participant."""


def _real(value: object, name: str) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool):
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")
        return float(value)
    raise ValueError(f"{name} must be a real number")


def _structured_value(value: object, name: str) -> Any:
    """Return transportable structured data, rejecting nonfinite numbers."""
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, int | float):
        if not isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value
    if isinstance(value, list | tuple):
        return [_structured_value(item, name) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"{name} field names must be nonempty strings")
            result[key] = _structured_value(item, f"{name}.{key}")
        return result
    raise ValueError(f"{name} must be structured data")


def _validated_extension_values(kind: str, values: dict[str, Any]) -> dict[str, Any]:
    """Validate a device-specific kind without prescribing its control law."""
    if not values:
        raise ValueError(f"{kind} values must contain at least one named field")
    return _structured_value(values, kind)


def _validated_values(kind: str, values: object) -> dict[str, Any]:
    if not is_field_dict(values):
        raise ValueError(
            f"{kind} values must be a mapping of named fields, not a bare scalar"
        )
    if kind not in _VALUE_FIELDS:
        return _validated_extension_values(kind, values)
    required, optional = _VALUE_FIELDS[kind], _OPTIONAL_FIELDS[kind]
    missing, unknown = required - values.keys(), values.keys() - required - optional
    if missing:
        raise ValueError(f"{kind} stimulus is missing {sorted(missing)}")
    if unknown:
        raise ValueError(f"{kind} stimulus does not accept {sorted(unknown)}")
    if kind == "force":
        vector = values["vector_n"]
        if not isinstance(vector, list | tuple) or len(vector) != 3:
            raise ValueError("force vector_n must have three components in newtons")
        frame = values["frame_id"]
        if not isinstance(frame, str) or not frame:
            raise ValueError("force frame_id must name the coordinate frame")
        return {
            "vector_n": [_real(v, "force vector_n") for v in vector],
            "frame_id": frame,
        }
    if kind == "vibration":
        amplitude = _real(values["amplitude"], "vibration amplitude")
        frequency = _real(values["frequency_hz"], "vibration frequency_hz")
        if not 0.0 <= amplitude <= 1.0:
            raise ValueError("vibration amplitude must be normalized to [0, 1]")
        if frequency <= 0.0:
            raise ValueError("vibration frequency_hz must be positive")
        return {"amplitude": amplitude, "frequency_hz": frequency}
    if type(values["in_contact"]) is not bool:
        raise ValueError("contact in_contact must be a boolean state")
    result: dict[str, Any] = {"in_contact": values["in_contact"]}
    if "location" in values:
        location = values["location"]
        if not isinstance(location, str) or not location:
            raise ValueError("contact location must be a nonempty string")
        result["location"] = location
    return result


@dataclass(frozen=True)
class HapticStimulus:
    """One time-limited haptic presentation for one participant and device.

    ``issued_time_ns`` and ``expires_time_ns`` are on ``clock_id``. A stimulus is
    valid in ``[issued_time_ns, expires_time_ns)`` and must not be applied or held
    afterwards.
    """

    participant_id: str
    device_id: str
    kind: str
    values: dict[str, Any]
    issued_time_ns: int
    expires_time_ns: int
    clock_id: str = HOST_MONOTONIC_CLOCK
    stimulus_id: str = ""

    def __post_init__(self) -> None:
        for name in ("participant_id", "device_id", "kind", "clock_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("issued_time_ns", "expires_time_ns"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.expires_time_ns <= self.issued_time_ns:
            raise ValueError("expires_time_ns must be later than issued_time_ns")
        object.__setattr__(self, "values", _validated_values(self.kind, self.values))

    @property
    def channel(self) -> tuple[str, str]:
        """The independent output channel: one device and one stimulus kind."""
        return self.device_id, self.kind

    def is_expired(self, now_ns: int) -> bool:
        return now_ns >= self.expires_time_ns

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HapticStimulus:
        names = cls.__dataclass_fields__.keys()
        unknown = payload.keys() - names
        if unknown:
            raise ValueError(f"unknown haptic stimulus fields {sorted(unknown)}")
        required = {
            "participant_id",
            "device_id",
            "kind",
            "values",
            "issued_time_ns",
            "expires_time_ns",
        }
        missing = required - payload.keys()
        if missing:
            raise ValueError(f"haptic stimulus is missing {sorted(missing)}")
        return cls(**{key: payload[key] for key in names if key in payload})


@dataclass(frozen=True)
class HapticReceipt:
    """What one haptic channel did with one stimulus or its expiry."""

    participant_id: str
    device_id: str
    kind: str
    stimulus_id: str
    action: str
    time_ns: int
    clock_id: str
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def delivered(self) -> bool:
        return self.action == "applied"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "delivered": self.delivered}


@runtime_checkable
class HapticFeedback(Protocol):
    """Drive one participant's haptic devices, one device/kind channel at a time."""

    def apply(self, stimulus: HapticStimulus, *, now_ns: int) -> dict[str, Any]: ...

    def cancel(self, device_id: str, kind: str, *, now_ns: int) -> None: ...

    def present_state(self, body_state: dict[str, Any]) -> None: ...

    def close(self) -> None: ...


class MockHapticFeedback:
    """Record applied and cancelled stimuli for tests and dry runs."""

    def __init__(self) -> None:
        self.applied: list[HapticStimulus] = []
        self.cancelled: list[tuple[str, str, int]] = []
        self.states: list[dict[str, Any]] = []
        self.closed = False

    def apply(self, stimulus: HapticStimulus, *, now_ns: int) -> dict[str, Any]:
        if self.closed:
            raise FeedbackError("mock haptic feedback is closed")
        self.applied.append(stimulus)
        return {"method": "mock"}

    def cancel(self, device_id: str, kind: str, *, now_ns: int) -> None:
        self.cancelled.append((device_id, kind, now_ns))

    def present_state(self, body_state: dict[str, Any]) -> None:
        self.states.append(dict(body_state))

    def close(self) -> None:
        self.closed = True


def open_haptic_device(participant_id: str, *, headless: bool) -> HapticFeedback:
    """Return a device driver, or a recording mock for explicit headless runs."""
    if headless:
        return MockHapticFeedback()
    raise HapticDeviceUnavailableError(
        f"No haptic device driver is configured for participant {participant_id}; "
        "device selection is a later design decision (DESIGN 8.4). Use --headless."
    )


class HapticChannelGate:
    """Apply only live stimuli and cancel each channel when its stimulus expires.

    Channels are keyed by ``(device_id, kind)``: a force and a vibration on the
    same device stay independent, and a newer stimulus replaces only the older
    one on its own channel. Stimuli on another clock are rejected because their
    expiry cannot be compared with this gate's time.
    """

    def __init__(
        self, participant_id: str, device: HapticFeedback, *, clock_id: str
    ) -> None:
        self.participant_id = participant_id
        self.device = device
        self.clock_id = clock_id
        self.active: dict[tuple[str, str], HapticStimulus] = {}

    def _receipt(
        self,
        stimulus: HapticStimulus,
        action: str,
        now_ns: int,
        reason: str = "",
        details: dict[str, Any] | None = None,
    ) -> HapticReceipt:
        return HapticReceipt(
            participant_id=stimulus.participant_id,
            device_id=stimulus.device_id,
            kind=stimulus.kind,
            stimulus_id=stimulus.stimulus_id,
            action=action,
            time_ns=now_ns,
            clock_id=self.clock_id,
            reason=reason,
            details=dict(details or {}),
        )

    def submit(self, stimulus: HapticStimulus, *, now_ns: int) -> HapticReceipt:
        """Apply one stimulus now, or reject it with an explicit reason."""
        if stimulus.participant_id != self.participant_id:
            return self._receipt(stimulus, "rejected", now_ns, "foreign_participant")
        if stimulus.clock_id != self.clock_id:
            return self._receipt(stimulus, "rejected", now_ns, "clock_mismatch")
        if now_ns < stimulus.issued_time_ns:
            return self._receipt(stimulus, "rejected", now_ns, "not_yet_issued")
        if stimulus.is_expired(now_ns):
            return self._receipt(stimulus, "rejected", now_ns, "expired")
        details = self.device.apply(stimulus, now_ns=now_ns)
        self.active[stimulus.channel] = stimulus
        return self._receipt(stimulus, "applied", now_ns, details=details)

    def expire(self, *, now_ns: int) -> list[HapticReceipt]:
        """Cancel every channel whose active stimulus has reached its expiry."""
        receipts = []
        for channel, stimulus in list(self.active.items()):
            if stimulus.is_expired(now_ns):
                self.device.cancel(*channel, now_ns=now_ns)
                del self.active[channel]
                receipts.append(self._receipt(stimulus, "expired", now_ns, "expired"))
        return receipts

    def next_expiry_ns(self) -> int | None:
        return min((s.expires_time_ns for s in self.active.values()), default=None)

    def close(self, *, now_ns: int) -> None:
        for channel in list(self.active):
            self.device.cancel(*channel, now_ns=now_ns)
        self.active.clear()
        self.device.close()
