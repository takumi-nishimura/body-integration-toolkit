"""Causal sample resampling shared by workflow alignment and controllers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from operator import index
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..clocks import ClockError, ClockRegistry
from ..contracts import Pose


@dataclass(frozen=True)
class Sample:
    """Sequence numbers order samples within a monotonically increasing source epoch."""

    operator_id: str
    source_epoch: int
    sequence: int
    session_time_ns: int
    available_time_ns: int
    pose: Pose | None

    def __post_init__(self) -> None:
        if not isinstance(self.operator_id, str) or not self.operator_id:
            raise ValueError("An operator ID must be a nonempty string")
        for field in (
            "source_epoch",
            "sequence",
            "session_time_ns",
            "available_time_ns",
        ):
            object.__setattr__(self, field, index(getattr(self, field)))


@dataclass(frozen=True)
class Endpoint:
    """Sources retain capture and arrival times. Age is relative to the left source at the tick.

    A missing pose has an unavailability reason. A valid pose with a reason marks a
    discontinuity from the supplied previous endpoint and can only seed a new baseline.
    """

    time_ns: int
    pose: Pose | None
    method: str
    sources: tuple[Sample, ...]
    age_ns: int | None
    reason: str = ""


@dataclass(frozen=True)
class ResolvedSampleTimes:
    """Session-clock timing fields plus the original clock conversion evidence."""

    fields: dict[str, Any]
    provenance: dict[str, Any]
    rejection: str = ""


def resolve_sample_times(
    record: dict[str, Any], clocks: ClockRegistry, decision_ns: int
) -> ResolvedSampleTimes:
    """Convert declared source and availability times onto the session clock.

    Legacy samples already carry both fields on the session clock. They pass
    through unchanged so their serialized shape and fusion behavior do not
    depend on the frame/clock extension being configured.
    """
    declared = any(
        key in record
        for key in (
            "source_time_ns",
            "source_clock_id",
            "available_clock_id",
        )
    )
    fields = dict(record)
    if not declared:
        return ResolvedSampleTimes(fields, {})

    provenance: dict[str, Any] = {}
    uncertainty = 0
    rejection = ""
    if "source_clock_id" in record:
        if "source_time_ns" not in record:
            raise ValueError("A clocked input needs source_time_ns")
        source_time = index(record["source_time_ns"])
        source = {
            "time_ns": source_time,
            "clock_id": record["source_clock_id"],
        }
        try:
            mapped = clocks.map_to_session(record["source_clock_id"], source_time)
        except ClockError as exc:
            source["error"] = exc.reason
            rejection = exc.reason
        else:
            fields["session_time_ns"] = mapped.time_ns
            uncertainty += mapped.uncertainty_ns
            source.update(
                session_time_ns=mapped.time_ns,
                mapping_revision=mapped.revision,
                uncertainty_ns=mapped.uncertainty_ns,
            )
        provenance["source"] = source
    else:
        fields["session_time_ns"] = index(record["session_time_ns"])
        provenance["source"] = {
            "time_ns": fields["session_time_ns"],
            "clock_id": clocks.session_clock_id,
            "session_time_ns": fields["session_time_ns"],
            "mapping_revision": "identity",
            "uncertainty_ns": 0,
        }

    if "available_clock_id" in record:
        if "available_time_ns" not in record:
            raise ValueError("A clocked input needs available_time_ns")
        available_time = index(record["available_time_ns"])
        available = {
            "time_ns": available_time,
            "clock_id": record["available_clock_id"],
        }
        try:
            mapped_available = clocks.map_to_session(
                record["available_clock_id"], available_time
            )
        except ClockError as exc:
            available["error"] = exc.reason
            rejection = rejection or exc.reason
        else:
            fields["available_time_ns"] = mapped_available.time_ns
            uncertainty += mapped_available.uncertainty_ns
            available.update(
                session_time_ns=mapped_available.time_ns,
                mapping_revision=mapped_available.revision,
                uncertainty_ns=mapped_available.uncertainty_ns,
            )
        provenance["available"] = available
    else:
        fields["available_time_ns"] = index(record["available_time_ns"])
        provenance["available"] = {
            "time_ns": fields["available_time_ns"],
            "clock_id": clocks.session_clock_id,
            "session_time_ns": fields["available_time_ns"],
            "mapping_revision": "identity",
            "uncertainty_ns": 0,
        }
    provenance["uncertainty_ns"] = uncertainty
    if not rejection:
        if fields["available_time_ns"] < fields["session_time_ns"]:
            rejection = "availability_before_acquisition"
        elif fields["available_time_ns"] > index(decision_ns):
            rejection = "future_arrival"
    if rejection:
        provenance["error"] = rejection
    return ResolvedSampleTimes(fields, provenance, rejection)


def relative_rotation(start: Pose, end: Pose) -> Rotation:
    """Return the left-applied rotation expressed in the common control frame."""
    return (
        Rotation.from_quat(end.quaternion_xyzw)
        * Rotation.from_quat(start.quaternion_xyzw).inv()
    )


def _ready_time(sample: Sample) -> int:
    return max(sample.session_time_ns, sample.available_time_ns)


class SampleHistory:
    """Retain 64 observed samples per operator plus up to 64 not yet available.

    Call advance or align on each decision, including while awaiting an acknowledgement.
    Future records cannot evict observed records. At capacity the earliest upcoming
    arrivals have priority. A retired sequence cannot be inserted again.
    """

    _capacity = 64

    def __init__(self) -> None:
        self._observed: dict[tuple[int, int], Sample] = {}
        self._arrivals: dict[tuple[int, int], Sample] = {}
        self._retired: tuple[int, int] | None = None

    def add(self, sample: Sample) -> None:
        key = (sample.source_epoch, sample.sequence)
        if self._retired is not None and key <= self._retired:
            return
        if key not in self._observed:
            self._arrivals.setdefault(key, sample)
        if len(self._arrivals) > self._capacity:
            latest = max(self._arrivals, key=lambda k: _ready_time(self._arrivals[k]))
            del self._arrivals[latest]

    def advance(self, decision_ns: int) -> None:
        for key, sample in list(self._arrivals.items()):
            if _ready_time(sample) <= decision_ns:
                self._observed[key] = self._arrivals.pop(key)
        while len(self._observed) > self._capacity:
            oldest = min(self._observed)
            del self._observed[oldest]
            self._retired = (
                oldest if self._retired is None else max(self._retired, oldest)
            )

    def align(
        self,
        time_ns: int,
        decision_ns: int,
        *,
        previous: Endpoint | None,
        max_age_ns: int,
        max_interval_ns: int,
        max_rotation_rad: float,
    ) -> Endpoint:
        self.advance(decision_ns)
        if not self._observed:
            return Endpoint(time_ns, None, "unavailable", (), None, "missing_input")
        epoch = max(self._observed)[0]
        samples = [self._observed[k] for k in sorted(self._observed) if k[0] == epoch]
        for a, b in pairwise(samples):
            if b.session_time_ns < a.session_time_ns:
                return Endpoint(
                    time_ns, None, "unavailable", (a, b), None, "clock_discontinuity"
                )

        right_index = next(
            (i for i, s in enumerate(samples) if s.session_time_ns > time_ns),
            len(samples),
        )
        if right_index == 0:
            return Endpoint(time_ns, None, "unavailable", (), None, "missing_input")
        left = samples[right_index - 1]
        age = time_ns - left.session_time_ns
        if left.pose is None:
            return Endpoint(time_ns, None, "unavailable", (left,), age, "tracking_lost")

        end = Endpoint(time_ns, left.pose, "held" if age else "exact", (left,), age)
        freshness_origin = left.session_time_ns
        if age and right_index < len(samples):
            right = samples[right_index]
            span = right.session_time_ns - left.session_time_ns
            if right.pose is not None and span <= max_interval_ns:
                if (
                    relative_rotation(left.pose, right.pose).magnitude()
                    > max_rotation_rad
                ):
                    return Endpoint(
                        time_ns,
                        None,
                        "unavailable",
                        (left, right),
                        age,
                        "rotation_limit",
                    )
                fraction = age / span
                position = (1 - fraction) * np.array(
                    left.pose.position
                ) + fraction * np.array(right.pose.position)
                rotations = Rotation.from_quat(
                    [left.pose.quaternion_xyzw, right.pose.quaternion_xyzw]
                )
                quaternion = Slerp([0, 1], rotations)(fraction).as_quat()
                pose = Pose(tuple(position), tuple(quaternion))
                end = Endpoint(time_ns, pose, "interpolated", (left, right), age)
                freshness_origin = time_ns
        if decision_ns - freshness_origin > max_age_ns:
            return replace(end, method="unavailable", pose=None, reason="stale_input")
        if previous is None or previous.pose is None:
            return end
        reason = self._interval_break(
            previous, left, samples, max_interval_ns, max_rotation_rad
        )
        return replace(end, reason=reason) if reason else end

    def _interval_break(
        self,
        previous: Endpoint,
        left: Sample,
        samples: list[Sample],
        max_interval_ns: int,
        max_rotation_rad: float,
    ) -> str:
        anchor = previous.sources[0]
        if anchor.source_epoch != left.source_epoch:
            return "epoch_changed"
        if self._retired is not None and self._retired > (
            anchor.source_epoch,
            anchor.sequence,
        ):
            return "history_overrun"
        # Check losses even when several observations arrived while an earlier command was pending.
        path = [
            anchor,
            *(s for s in samples if anchor.sequence < s.sequence <= left.sequence),
        ]
        for a, b in pairwise(path):
            if a.pose is None or b.pose is None:
                return "tracking_lost"
            if b.session_time_ns - a.session_time_ns > max_interval_ns:
                return "source_gap"
            if relative_rotation(a.pose, b.pose).magnitude() > max_rotation_rad:
                return "rotation_limit"
        return ""
