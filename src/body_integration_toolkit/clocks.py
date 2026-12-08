"""Clock-domain correspondences for causal control-time conversion."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any


class ClockError(ValueError):
    """A clock conversion is unknown, ambiguous or outside its calibrated interval."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def _integer(value: object, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer number of nanoseconds")
    return value


@dataclass(frozen=True)
class ClockMapping:
    """Map source nanoseconds as offset + source * (1 + drift), rounded to ns.

    valid_start_ns is inclusive and valid_end_ns is exclusive in the source clock.
    uncertainty_ns is the one-sided estimate attached to the converted integer time.
    """

    source_clock_id: str
    target_clock_id: str
    offset_ns: int = 0
    drift: float = 0.0
    valid_start_ns: int | None = None
    valid_end_ns: int | None = None
    uncertainty_ns: int = 0
    revision: str = "1"

    def __post_init__(self) -> None:
        for field in ("source_clock_id", "target_clock_id", "revision"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a nonempty string")
        object.__setattr__(self, "offset_ns", _integer(self.offset_ns, "offset_ns"))
        object.__setattr__(
            self, "uncertainty_ns", _integer(self.uncertainty_ns, "uncertainty_ns")
        )
        if self.valid_start_ns is not None:
            object.__setattr__(
                self,
                "valid_start_ns",
                _integer(self.valid_start_ns, "valid_start_ns"),
            )
        if self.valid_end_ns is not None:
            object.__setattr__(
                self, "valid_end_ns", _integer(self.valid_end_ns, "valid_end_ns")
            )
        if not isfinite(self.drift) or self.drift <= -1.0:
            raise ValueError("drift must be finite and greater than -1")
        if self.uncertainty_ns < 0:
            raise ValueError("uncertainty_ns must be nonnegative")
        if (
            self.valid_start_ns is not None
            and self.valid_end_ns is not None
            and self.valid_start_ns >= self.valid_end_ns
        ):
            raise ValueError("The clock validity start must precede its end")

    def contains(self, time_ns: int) -> bool:
        if self.valid_start_ns is not None and time_ns < self.valid_start_ns:
            return False
        return self.valid_end_ns is None or time_ns < self.valid_end_ns

    def map(self, time_ns: int) -> ClockMappingResult:
        time_ns = _integer(time_ns, "source time_ns")
        if not self.contains(time_ns):
            raise ClockError(
                f"Time {time_ns} is outside the validity interval of {self.revision}",
                reason="clock_mapping_expired",
            )
        converted = round(self.offset_ns + time_ns * (1.0 + self.drift))
        return ClockMappingResult(
            converted, self.uncertainty_ns, self.revision, self.as_dict()
        )

    def unmap(self, target_time_ns: int) -> int:
        """Invert the affine mapping, rounding to the nearest source nanosecond."""
        target_time_ns = _integer(target_time_ns, "target time_ns")
        return round((target_time_ns - self.offset_ns) / (1.0 + self.drift))

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_clock_id": self.source_clock_id,
            "target_clock_id": self.target_clock_id,
            "offset_ns": self.offset_ns,
            "drift": self.drift,
            "valid_start_ns": self.valid_start_ns,
            "valid_end_ns": self.valid_end_ns,
            "uncertainty_ns": self.uncertainty_ns,
            "revision": self.revision,
        }


@dataclass(frozen=True)
class ClockMappingResult:
    time_ns: int
    uncertainty_ns: int
    revision: str
    mapping: dict[str, Any]


class ClockRegistry:
    """Direct mappings from named source clocks into one session clock."""

    def __init__(
        self, session_clock_id: str, mappings: tuple[ClockMapping, ...] = ()
    ) -> None:
        if not isinstance(session_clock_id, str) or not session_clock_id.strip():
            raise ValueError("session_clock_id must be a nonempty string")
        self.session_clock_id = session_clock_id
        self._mappings: dict[str, list[ClockMapping]] = {}
        for mapping in mappings:
            self.add(mapping)

    def add(self, mapping: ClockMapping) -> None:
        if mapping.target_clock_id != self.session_clock_id:
            raise ValueError("A clock mapping target must be the session clock")
        self._mappings.setdefault(mapping.source_clock_id, []).append(mapping)

    def has_clock(self, clock_id: str) -> bool:
        return clock_id == self.session_clock_id or clock_id in self._mappings

    def _select(self, clock_id: str, time_ns: int) -> ClockMapping:
        if clock_id == self.session_clock_id:
            return ClockMapping(clock_id, clock_id, revision="identity")
        mappings = self._mappings.get(clock_id)
        if not mappings:
            raise ClockError(
                f"No mapping from clock {clock_id!r} to {self.session_clock_id!r}",
                reason="unknown_clock",
            )
        matches = [mapping for mapping in mappings if mapping.contains(time_ns)]
        if len(matches) > 1:
            raise ClockError(
                f"Overlapping clock mappings for {clock_id!r} at {time_ns}",
                reason="conflicting_clock_mapping",
            )
        if not matches:
            raise ClockError(
                f"No valid clock mapping for {clock_id!r} at {time_ns}",
                reason="clock_mapping_expired",
            )
        return matches[0]

    def map_to_session(self, clock_id: str, time_ns: int) -> ClockMappingResult:
        time_ns = _integer(time_ns, "time_ns")
        return self._select(clock_id, time_ns).map(time_ns)

    def source_time_for_session(self, clock_id: str, session_time_ns: int) -> int:
        """Return the source time whose affine image is closest to session_time_ns."""
        session_time_ns = _integer(session_time_ns, "session_time_ns")
        if clock_id == self.session_clock_id:
            return session_time_ns
        mappings = self._mappings.get(clock_id)
        if not mappings:
            raise ClockError(
                f"No mapping from clock {clock_id!r} to {self.session_clock_id!r}",
                reason="unknown_clock",
            )
        candidates = []
        for mapping in mappings:
            source = mapping.unmap(session_time_ns)
            if mapping.contains(source):
                candidates.append(
                    (abs(mapping.map(source).time_ns - session_time_ns), source)
                )
        if not candidates:
            raise ClockError(
                f"No valid inverse clock mapping for {clock_id!r} at {session_time_ns}",
                reason="clock_mapping_expired",
            )
        if sum(candidate[0] == candidates[0][0] for candidate in candidates) != 1:
            raise ClockError(
                f"Ambiguous inverse clock mapping for {clock_id!r}",
                reason="conflicting_clock_mapping",
            )
        return min(candidates)[1]

    def describe(self) -> dict[str, Any]:
        return {
            "session_clock_id": self.session_clock_id,
            "mappings": {
                clock: [mapping.as_dict() for mapping in mappings]
                for clock, mappings in sorted(self._mappings.items())
            },
        }


def registry_from_config(
    config: dict[str, Any], default_session_clock: str
) -> ClockRegistry:
    """Read the optional experiment clock correspondence section."""
    if not isinstance(config, dict):
        raise TypeError("clocks must be a mapping")
    allowed = {"session", "mappings"}
    if unknown := set(config) - allowed:
        raise ValueError(f"Unknown clock settings: {sorted(unknown)}")
    session = config.get("session", default_session_clock)
    registry = ClockRegistry(session)
    raw_mappings = config.get("mappings", {})
    if not isinstance(raw_mappings, dict):
        raise TypeError("clock mappings must be keyed by source clock ID")
    fields = {
        "offset_ns",
        "drift",
        "valid_start_ns",
        "valid_end_ns",
        "uncertainty_ns",
        "revision",
    }
    for source, entries in raw_mappings.items():
        if isinstance(entries, dict):
            entries = [entries]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Clock mapping for {source!r} must be a mapping or list")
        for entry in entries:
            if not isinstance(entry, dict):
                raise TypeError(f"Clock mapping for {source!r} must be a mapping")
            if unknown := set(entry) - fields:
                raise ValueError(
                    f"Invalid clock mapping for {source!r}: {sorted(unknown)}"
                )
            registry.add(
                ClockMapping(
                    source_clock_id=source,
                    target_clock_id=session,
                    **entry,
                )
            )
    return registry
