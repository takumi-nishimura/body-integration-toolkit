"""Deterministic trajectory sources that need no human operator.

A scripted source is not a :class:`~body_integration_toolkit.teleoperators.base.Teleoperator`:
nobody operates it and it owns no device. It derives every pose from the
experiment-owned tick on the logical session clock, so a run is exactly
reproducible and needs no receiver-clock mapping.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import cos, pi
from typing import Any

from ..contracts import Pose
from ..scenario import SyntheticInput, pose_from_input
from .pose_envelope import (
    ExperimentSampleMetadata,
    ParticipantPoseAssembler,
    ParticipantPoseProducer,
    ParticipantSample,
    SampleDecorator,
    TickContext,
)


@dataclass(frozen=True)
class ScriptedTrajectory:
    """Move out, dwell, return and hold, or the alternate return-first profile.

    The amplitudes reproduce the experiment's deterministic synthetic input and
    its alternate replacement exactly, so swapping the source node does not
    change the trajectory.
    """

    profile: Mapping[str, Any]
    trajectory_ticks: int
    alternate: bool = False

    @classmethod
    def from_profile(
        cls,
        participant_id: str,
        profile: Mapping[str, Any],
        episode_ticks: int | None,
        *,
        alternate: bool = False,
    ) -> ScriptedTrajectory:
        checked = SyntheticInput.from_profile(
            participant_id, dict(profile), episode_ticks
        )
        return cls(dict(profile), checked.trajectory_ticks, alternate)

    def amplitude(self, reference_tick: int) -> float:
        fraction = min(reference_tick, self.trajectory_ticks - 1) / (
            self.trajectory_ticks - 1
        )
        ramp = min(1.0, fraction / 0.35, max(0.0, (0.90 - fraction) / 0.35))
        if self.alternate:
            return (1.0 + cos(pi * ramp)) / 2.0
        return (1 - cos(pi * ramp)) / 2

    def pose_at(self, reference_tick: int) -> Pose:
        return pose_from_input(dict(self.profile), self.amplitude(reference_tick))


class ScriptedSource:
    """Emit one participant's deterministic trajectory for each control tick.

    Inactive targets stay at the trajectory start, and experiment
    ``tracking_lost`` / ``tracking_found`` events addressed to this participant
    make the affected targets explicitly missing until recovery.
    """

    def __init__(
        self,
        participant_id: str,
        arm_ids: tuple[str, ...] | list[str],
        profile: Mapping[str, Any],
        *,
        dataflow_id: str,
        session_clock_id: str,
        episode_ticks: int | None = None,
        alternate: bool = False,
        sample_decorator: SampleDecorator | None = None,
    ) -> None:
        self.participant_id = participant_id
        self.arm_ids = tuple(arm_ids)
        self.profile = dict(profile)
        self.alternate = alternate
        self.session_clock_id = session_clock_id
        # Validate the trajectory eagerly so a bad profile fails at startup.
        self.trajectory = ScriptedTrajectory.from_profile(
            participant_id, self.profile, episode_ticks, alternate=alternate
        )
        self._lost: set[str] = set()
        self.assembler = ParticipantPoseAssembler(
            participant_id,
            self.arm_ids,
            dataflow_id=dataflow_id,
            producer=f"source/scripted/{participant_id}",
            input_kind="source",
            session_clock_id=session_clock_id,
            sample_decorator=sample_decorator,
        )
        self.producer = ParticipantPoseProducer(
            self.assembler, self.read, on_episode_start=self.start_episode
        )

    @classmethod
    def from_experiment(
        cls, ex: Any, participant_id: str, *, dataflow_id: str, alternate: bool = False
    ) -> ScriptedSource:
        profile = ex.participant_profile(participant_id)
        if profile is None:
            raise ValueError(f"Unknown input participant {participant_id!r}")
        return cls(
            participant_id,
            ex.arm_ids,
            profile,
            dataflow_id=dataflow_id,
            session_clock_id=ex.session_clock_id,
            episode_ticks=ex.config.get("ticks_per_episode"),
            alternate=alternate,
            sample_decorator=ExperimentSampleMetadata(ex, participant_id),
        )

    @property
    def input_adapter(self) -> str:
        return (
            "alternate_deterministic" if self.alternate else "deterministic_synthetic"
        )

    @property
    def input_origin(self) -> dict[str, str]:
        return {
            "kind": "deterministic_generator",
            "generator": "alternate_deterministic"
            if self.alternate
            else "deterministic_cosine_with_dwell",
            "settings": "static_experiment_plan",
        }

    def start_episode(self) -> None:
        self._lost.clear()

    def read(self, tick: TickContext) -> ParticipantSample:
        for event in tick.participant_events(self.participant_id):
            if event.get("kind") == "tracking_lost":
                self._lost.update(event.get("targets", []))
            elif event.get("kind") == "tracking_found":
                self._lost.difference_update(event.get("targets", []))
        if not tick.period_ns:
            raise ValueError("A scripted source tick needs period_ns")
        sequence = tick.time_ns // tick.period_ns
        active = set(
            tick.active_targets if tick.active_targets is not None else self.arm_ids
        )
        poses: dict[str, Pose | None] = {}
        for arm in self.arm_ids:
            if arm in self._lost:
                poses[arm] = None
                continue
            poses[arm] = self.trajectory.pose_at(tick.tick if arm in active else 0)
        return ParticipantSample(
            poses=poses,
            source_epoch=0,
            sequence=sequence,
            source_time_ns=tick.time_ns,
            available_time_ns=tick.time_ns,
            input_adapter=self.input_adapter,
            input_origin=self.input_origin,
            clock_id=self.session_clock_id,
        )

    def handle_control(
        self, control: Mapping[str, Any], *, tick_host_ns: int | None = None
    ) -> dict[str, Any] | None:
        return self.producer.handle_control(control, tick_host_ns=tick_host_ns)
