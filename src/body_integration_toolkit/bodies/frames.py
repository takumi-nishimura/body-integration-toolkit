"""Time-qualified frame trees and calibration-aware rigid pose transforms."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from ..clocks import ClockRegistry
from ..contracts import Pose
from ..geometry import compose, inverse


class FrameError(ValueError):
    """A frame transform is absent, ambiguous or not valid at the requested time."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def _integer(value: object, field_name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field_name} must be an integer number of nanoseconds")
    return value


def _name(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string")
    return value


@dataclass(frozen=True)
class Transform:
    """One calibration transform T^parent_child on session-clock time.

    A record without times is static. Dynamic records are selected by their
    session timestamp, but only when their session availability is causal.
    origin retains the pre-conversion clock values and mapping provenance.
    """

    parent_frame: str
    child_frame: str
    pose: Pose
    authority: str
    revision: str
    time_ns: int | None = None
    available_time_ns: int | None = None
    valid_start_ns: int | None = None
    valid_end_ns: int | None = None
    origin: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "parent_frame", _name(self.parent_frame, "parent_frame")
        )
        object.__setattr__(self, "child_frame", _name(self.child_frame, "child_frame"))
        if self.parent_frame == self.child_frame:
            raise ValueError("A frame cannot be its own parent")
        object.__setattr__(self, "authority", _name(self.authority, "authority"))
        object.__setattr__(self, "revision", _name(self.revision, "revision"))
        timed = self.time_ns is not None
        for field_name in (
            "time_ns",
            "available_time_ns",
            "valid_start_ns",
            "valid_end_ns",
        ):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, _integer(value, field_name))
        if timed and self.available_time_ns is None:
            raise ValueError("A dynamic transform needs an availability time")
        if not timed and any(
            value is not None
            for value in (
                self.available_time_ns,
                self.valid_start_ns,
                self.valid_end_ns,
            )
        ):
            raise ValueError(
                "A static transform cannot carry a timed validity interval"
            )
        if (
            self.valid_start_ns is not None
            and self.valid_end_ns is not None
            and self.valid_start_ns >= self.valid_end_ns
        ):
            raise ValueError("The transform validity start must precede its end")

    @property
    def static(self) -> bool:
        return self.time_ns is None

    def as_dict(self) -> dict[str, Any]:
        return {
            "parent_frame": self.parent_frame,
            "child_frame": self.child_frame,
            "pose": asdict(self.pose),
            "authority": self.authority,
            "revision": self.revision,
            "time_ns": self.time_ns,
            "available_time_ns": self.available_time_ns,
            "valid_start_ns": self.valid_start_ns,
            "valid_end_ns": self.valid_end_ns,
            "origin": self.origin,
        }


@dataclass(frozen=True)
class PoseTransform:
    pose: Pose
    uses: tuple[dict[str, Any], ...]


class FrameStore:
    """A mutable unique-parent frame tree with revisioned transform history."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], list[Transform]] = {}
        self._parent_of: dict[str, str] = {}

    def add(self, transform: Transform) -> None:
        edge = (transform.parent_frame, transform.child_frame)
        parent = self._parent_of.get(transform.child_frame)
        if parent is not None and parent != transform.parent_frame:
            raise FrameError(
                f"Frame {transform.child_frame!r} already has parent {parent!r}",
                reason="conflicting_frame_parent",
            )
        records = self._records.setdefault(edge, [])
        if records and records[0].authority != transform.authority:
            raise FrameError(
                f"Competing authorities for {edge}: "
                f"{records[0].authority!r} and {transform.authority!r}",
                reason="conflicting_transform_authority",
            )
        for existing in records:
            if existing.static and transform.static:
                raise FrameError(
                    f"Duplicate static transform records for {edge}",
                    reason="conflicting_transform",
                )
            if (
                not existing.static
                and not transform.static
                and existing.time_ns == transform.time_ns
            ):
                raise FrameError(
                    f"Ambiguous transform records for {edge} at {transform.time_ns}",
                    reason="conflicting_transform",
                )
        self._parent_of[transform.child_frame] = transform.parent_frame
        records.append(transform)

    def has_revision(
        self, parent_frame: str, child_frame: str, revision: str, time_ns: int
    ) -> bool:
        return any(
            record.revision == revision and record.time_ns == time_ns
            for record in self._records.get((parent_frame, child_frame), [])
        )

    def authority_for_edge(self, parent_frame: str, child_frame: str) -> str | None:
        records = self._records.get((parent_frame, child_frame))
        return records[0].authority if records else None

    def has_structural_path(self, source_frame: str, target_frame: str) -> bool:
        try:
            self._path(source_frame, target_frame)
        except FrameError:
            return False
        return True

    def lookup(
        self, parent_frame: str, child_frame: str, time_ns: int, decision_ns: int
    ) -> Transform:
        time_ns = _integer(time_ns, "time_ns")
        decision_ns = _integer(decision_ns, "decision_ns")
        edge = (parent_frame, child_frame)
        records = self._records.get(edge)
        if not records:
            raise FrameError(
                f"No transform from {child_frame!r} to {parent_frame!r}",
                reason="unknown_transform",
            )
        causal = []
        waiting = False
        for index, record in enumerate(records):
            stamp = -1 if record.static else record.time_ns
            assert stamp is not None
            if stamp > time_ns:
                continue
            if record.static or (
                record.available_time_ns is not None
                and record.available_time_ns <= decision_ns
            ):
                causal.append((stamp, index, record))
            else:
                waiting = True
        if not causal:
            reason = "transform_not_yet_available" if waiting else "missing_transform"
            raise FrameError(
                f"No causal transform for {edge} at {time_ns}", reason=reason
            )
        _, _, selected = max(causal, key=lambda item: (item[0], item[1]))
        if selected.valid_start_ns is not None and time_ns < selected.valid_start_ns:
            raise FrameError(
                f"Transform {selected.revision!r} is not valid at {time_ns}",
                reason="transform_not_yet_valid",
            )
        if selected.valid_end_ns is not None and time_ns >= selected.valid_end_ns:
            raise FrameError(
                f"Transform {selected.revision!r} expired before {time_ns}",
                reason="transform_expired",
            )
        return selected

    def _nodes(self) -> set[str]:
        return {frame for parent, child in self._records for frame in (parent, child)}

    def _lineage(self, frame: str) -> tuple[list[tuple[str, str]], list[str]]:
        if frame not in self._nodes():
            raise FrameError(f"Unknown frame {frame!r}", reason="unknown_frame")
        child_edge = {child: (parent, child) for parent, child in self._records}
        edges: list[tuple[str, str]] = []
        ancestors = [frame]
        seen = {frame}
        current = frame
        while current in child_edge:
            edge = child_edge[current]
            parent = edge[0]
            if parent in seen:
                raise FrameError(
                    f"Cyclic frame ancestry at {parent!r}", reason="cyclic_frame"
                )
            edges.append(edge)
            ancestors.append(parent)
            seen.add(parent)
            current = parent
        return edges, ancestors

    def _path(
        self, source_frame: str, target_frame: str
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        if source_frame == target_frame:
            return [], []
        source_edges, source_ancestors = self._lineage(source_frame)
        target_edges, target_ancestors = self._lineage(target_frame)
        common = next(
            (frame for frame in source_ancestors if frame in target_ancestors), None
        )
        if common is None:
            raise FrameError(
                f"Frames {source_frame!r} and {target_frame!r} are disconnected",
                reason="disconnected_frame",
            )
        up = source_edges[: source_ancestors.index(common)]
        down = list(reversed(target_edges[: target_ancestors.index(common)]))
        return up, down

    def describe(self) -> dict[str, Any]:
        return {
            "transforms": [
                record.as_dict()
                for edge in sorted(self._records)
                for record in self._records[edge]
            ]
        }


def transform_between(
    store: FrameStore,
    source_frame: str,
    target_frame: str,
    time_ns: int,
    decision_ns: int,
) -> tuple[Pose, tuple[dict[str, Any], ...]]:
    """Return T^target_source and the directed calibration provenance used."""
    up, down = store._path(source_frame, target_frame)
    current = Pose()
    uses = []
    for parent, child in up:
        record = store.lookup(parent, child, time_ns, decision_ns)
        current = compose(record.pose, current)
        uses.append({**record.as_dict(), "direction": "direct"})
    for parent, child in down:
        record = store.lookup(parent, child, time_ns, decision_ns)
        current = compose(inverse(record.pose), current)
        uses.append({**record.as_dict(), "direction": "inverse"})
    return current, tuple(uses)


def transform_pose(
    store: FrameStore,
    pose: Pose,
    *,
    reference_frame: str,
    control_frame: str,
    time_ns: int,
    decision_ns: int,
) -> PoseTransform:
    """Move T^reference_object into the control frame without changing object."""
    between, uses = transform_between(
        store, reference_frame, control_frame, time_ns, decision_ns
    )
    return PoseTransform(compose(between, pose), uses)


def _converted_time(
    registry: ClockRegistry, clock_id: str, time_ns: int
) -> tuple[int, int, dict[str, Any]]:
    mapped = registry.map_to_session(clock_id, time_ns)
    return mapped.time_ns, mapped.uncertainty_ns, mapped.mapping


def store_from_config(config: dict[str, Any], registry: ClockRegistry) -> FrameStore:
    """Read static and dynamic frame calibration records from experiment YAML."""
    if not isinstance(config, dict):
        raise TypeError("frames must be a mapping")
    if unknown := set(config) - {"static", "dynamic"}:
        raise ValueError(f"Unknown frame settings: {sorted(unknown)}")
    store = FrameStore()
    static_fields = {"parent_frame", "child_frame", "pose", "authority", "revision"}
    dynamic_fields = static_fields | {
        "time_ns",
        "clock_id",
        "available_time_ns",
        "available_clock_id",
        "valid_start_ns",
        "valid_end_ns",
    }
    for section, required, allowed in (
        ("static", static_fields, static_fields),
        ("dynamic", static_fields | {"time_ns"}, dynamic_fields),
    ):
        entries = config.get(section, [])
        if not isinstance(entries, list):
            raise TypeError(f"frames.{section} must be a list")
        for entry in entries:
            if not isinstance(entry, dict):
                raise TypeError(f"frames.{section} entries must be mappings")
            if missing := required - set(entry):
                raise ValueError(f"Missing frame transform fields: {sorted(missing)}")
            if unknown := set(entry) - allowed:
                raise ValueError(f"Unknown frame transform fields: {sorted(unknown)}")
            pose = Pose(**entry["pose"])
            if section == "static":
                store.add(
                    Transform(
                        parent_frame=entry["parent_frame"],
                        child_frame=entry["child_frame"],
                        pose=pose,
                        authority=entry["authority"],
                        revision=entry["revision"],
                    )
                )
                continue

            source_clock = entry.get("clock_id", registry.session_clock_id)
            available_clock = entry.get("available_clock_id", source_clock)
            source_time = entry["time_ns"]
            available_time = entry.get("available_time_ns", source_time)
            session_time, source_uncertainty, source_mapping = _converted_time(
                registry, source_clock, source_time
            )
            session_available, available_uncertainty, available_mapping = (
                _converted_time(registry, available_clock, available_time)
            )

            def validity(value: object, clock_id: str = source_clock) -> int | None:
                if value is None:
                    return None
                converted, _, _ = _converted_time(
                    registry, clock_id, _integer(value, "validity time")
                )
                return converted

            valid_start = validity(entry.get("valid_start_ns", source_time))
            valid_end = validity(entry.get("valid_end_ns"))
            store.add(
                Transform(
                    parent_frame=entry["parent_frame"],
                    child_frame=entry["child_frame"],
                    pose=pose,
                    authority=entry["authority"],
                    revision=entry["revision"],
                    time_ns=session_time,
                    available_time_ns=session_available,
                    valid_start_ns=valid_start,
                    valid_end_ns=valid_end,
                    origin={
                        "source_time_ns": source_time,
                        "source_clock_id": source_clock,
                        "available_time_ns": available_time,
                        "available_clock_id": available_clock,
                        "valid_start_ns": entry.get("valid_start_ns", source_time),
                        "valid_end_ns": entry.get("valid_end_ns"),
                        "source_clock_mapping": source_mapping,
                        "available_clock_mapping": available_mapping,
                        "clock_uncertainty_ns": source_uncertainty
                        + available_uncertainty,
                    },
                )
            )
    return store


@dataclass(frozen=True)
class SourceEpochMapping:
    """Session input generation plus whether the raw epoch was retired."""

    session_epoch: int
    stale: bool = False


class FrameContext:
    """Session-scoped frame state shared by live control and exact replay."""

    def __init__(
        self,
        session_clock_id: str,
        clocks: ClockRegistry,
        frames: FrameStore,
        root_frame: str = "avatar/torso",
    ) -> None:
        self.session_clock_id = session_clock_id
        self.clocks = clocks
        self.frames = frames
        self.root_frame = _name(root_frame, "root_frame")
        self.rebase_generations: dict[tuple[str, str], int] = {}
        self.applied_rebases: set[tuple[str, str, str]] = set()
        self._rebase_fingerprints: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._epoch_states: dict[tuple[str, str], int] = {}
        encoded = json.dumps(
            self.describe(), allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        self.initial_description = json.loads(encoded)
        self.configuration_revision = hashlib.sha256(encoded.encode()).hexdigest()

    def describe(self) -> dict[str, Any]:
        return {
            "session_clock_id": self.session_clock_id,
            "root_frame": self.root_frame,
            "clocks": self.clocks.describe(),
            "frames": self.frames.describe(),
        }

    @staticmethod
    def _rebase_fingerprint(pose: Pose, authority: str) -> dict[str, Any]:
        quaternion = pose.quaternion_xyzw
        if quaternion[3] < 0 or (
            quaternion[3] == 0 and next((x for x in quaternion if x), 1) < 0
        ):
            quaternion = tuple(-x for x in quaternion)
        return {
            "pose": {
                "position": pose.position,
                "quaternion_xyzw": quaternion,
            },
            "authority": authority,
        }

    def note_rebase(
        self, arm: str, operator: str, revision: str, pose: Pose, authority: str
    ) -> bool:
        key = (arm, operator, revision)
        fingerprint = self._rebase_fingerprint(pose, authority)
        existing = self._rebase_fingerprints.get(key)
        if existing is not None:
            if existing != fingerprint:
                raise FrameError(
                    f"Conflicting rebase revision {revision!r} for {(arm, operator)}",
                    reason="conflicting_rebase",
                )
            return False
        self._rebase_fingerprints[key] = fingerprint
        self.applied_rebases.add(key)
        stream = (arm, operator)
        self.rebase_generations[stream] = self.rebase_generations.get(stream, 0) + 1
        return True

    def map_source_epoch(
        self, arm: str, operator: str, raw_epoch: int
    ) -> SourceEpochMapping:
        """Expose restarts and rebases without promoting retired source epochs."""
        key = (arm, operator)
        generation = self.rebase_generations.get(key, 0)
        newest_raw = self._epoch_states.get(key)
        stale = newest_raw is not None and raw_epoch < newest_raw
        if not stale:
            self._epoch_states[key] = max(raw_epoch, newest_raw or raw_epoch)
        return SourceEpochMapping(raw_epoch + generation, stale)


def context_revision(context: FrameContext) -> str:
    return context.configuration_revision
