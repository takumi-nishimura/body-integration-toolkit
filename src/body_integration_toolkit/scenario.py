"""Experiment-defined pose inputs, mapping and deterministic synthetic trajectories."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from math import cos, isfinite, pi
from operator import index
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .bodies.configuration import Body, load_body_config, read_body
from .bodies.frames import (
    FrameContext,
    FrameError,
    Transform,
    store_from_config,
    transform_pose,
)
from .bodies.head_camera import HeadCameraRig
from .capture import positive_capture_interval
from .clocks import registry_from_config
from .configuration import load_experiment_config
from .contracts import Pose
from .geometry import compose, from_unity
from .recording import validate_metadata
from .workflow.sample_alignment import Sample, resolve_sample_times


def _positive_int(value: object, field: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _weights(ratios: dict, participants: set[str]) -> dict[str, float]:
    if set(ratios) != participants or not all(
        isfinite(v) and v >= 0 for v in ratios.values()
    ):
        raise ValueError(
            "Weights must be finite and nonnegative for the configured inputs"
        )
    total = sum(ratios.values())
    if not total or not isfinite(total):
        raise ValueError("Weights must have a finite positive sum")
    return {who: value / total for who, value in ratios.items()}


def tracking_settings(config: dict) -> dict:
    """Resolve simulator tracking supervision defaults for one experiment."""
    period = _positive_int(config["period_ns"], "period_ns")
    raw = config.get("tracking", {})
    if not isinstance(raw, dict):
        raise TypeError("tracking must be a mapping")
    keys = {
        "max_measurement_age_ns",
        "max_position_error_m",
        "max_orientation_error_rad",
        "admittance_position_error_m",
        "admittance_exit_position_error_m",
    }
    if extra := raw.keys() - keys:
        raise ValueError(f"Unknown tracking settings: {sorted(extra)}")
    age = raw.get("max_measurement_age_ns", 2 * period)
    if type(age) is not int or age < 0:
        raise ValueError("max_measurement_age_ns must be a nonnegative integer")
    values = {
        "max_measurement_age_ns": age,
        "max_position_error_m": raw.get("max_position_error_m", 0.030),
        "max_orientation_error_rad": raw.get("max_orientation_error_rad", 0.100),
    }
    values["admittance_position_error_m"] = raw.get(
        "admittance_position_error_m", 0.5 * values["max_position_error_m"]
    )
    values["admittance_exit_position_error_m"] = raw.get(
        "admittance_exit_position_error_m",
        min(0.005, 0.5 * values["admittance_position_error_m"]),
    )
    for field in (
        "max_position_error_m",
        "max_orientation_error_rad",
        "admittance_position_error_m",
        "admittance_exit_position_error_m",
    ):
        if not isfinite(values[field]) or values[field] <= 0:
            raise ValueError(f"{field} must be finite and positive")
    if (
        values["admittance_exit_position_error_m"]
        >= values["admittance_position_error_m"]
    ):
        raise ValueError(
            "admittance_exit_position_error_m must be below admittance_position_error_m"
        )
    if values["admittance_position_error_m"] >= values["max_position_error_m"]:
        raise ValueError(
            "admittance_position_error_m must be below max_position_error_m"
        )
    return values


@dataclass(frozen=True)
class SyntheticInput:
    """One operator's finite reference, sampled on the caller's logical clock."""

    operator_id: str
    profile: dict
    trajectory_ticks: int

    @classmethod
    def from_profile(
        cls, who: str, profile: dict, episode_ticks: int | None
    ) -> SyntheticInput:
        ticks = _positive_int(
            profile.get("trajectory_ticks", episode_ticks), "trajectory_ticks"
        )
        if ticks < 3:
            raise ValueError("A trajectory needs at least three ticks")
        pose_from_input(profile, 1)
        return cls(who, profile, ticks)

    def sample(self, reference_tick: int, sequence: int, time_ns: int) -> dict:
        # Move out, dwell, return, then keep publishing the final pose.
        fraction = min(reference_tick, self.trajectory_ticks - 1) / (
            self.trajectory_ticks - 1
        )
        ramp = min(1.0, fraction / 0.35, max(0.0, (0.90 - fraction) / 0.35))
        amplitude = (1 - cos(pi * ramp)) / 2
        return asdict(
            Sample(
                self.operator_id,
                0,
                sequence,
                time_ns,
                time_ns,
                pose_from_input(self.profile, amplitude),
            )
        )


def _render_frame(template: str, target: str) -> str:
    return template.replace("{target}", target)


def _input_frame_spec(
    who: str, profile: dict, arm: str, root_frame: str
) -> dict[str, str] | None:
    if "frame" not in profile or profile["frame"] is None:
        return None
    spec = profile["frame"]
    if not isinstance(spec, dict):
        raise TypeError(f"Input frame for {who} must be a mapping")
    allowed = {"reference", "target", "control", "authority", "revision"}
    if unknown := set(spec) - allowed:
        raise ValueError(f"Unknown input frame fields for {who}: {sorted(unknown)}")
    if "reference" not in spec or "target" not in spec:
        raise ValueError(f"Input frame for {who} needs reference and target frames")
    result = {
        "reference": _render_frame(spec["reference"], arm),
        "target": _render_frame(spec["target"], arm),
        "control": _render_frame(spec.get("control", root_frame), arm),
        "authority": spec.get("authority", f"input/{who}/mount"),
        "revision": spec.get("revision", "initial"),
    }
    if any(not isinstance(value, str) or not value for value in result.values()):
        raise ValueError(f"Input frame values for {who} must be nonempty strings")
    return result


def _input_timing_spec(who: str, profile: dict) -> dict[str, str] | None:
    if "timing" not in profile or profile["timing"] is None:
        return None
    spec = profile["timing"]
    if not isinstance(spec, dict):
        raise TypeError(f"Input timing for {who} must be a mapping")
    if unknown := set(spec) - {"source_clock", "available_clock"}:
        raise ValueError(f"Unknown input timing fields for {who}: {sorted(unknown)}")
    source = spec.get("source_clock")
    available = spec.get("available_clock", source)
    if not isinstance(source, str) or not source:
        raise ValueError(f"Input timing for {who} needs a source_clock")
    if not isinstance(available, str) or not available:
        raise ValueError(f"Input timing for {who} needs an available_clock")
    return {"source_clock": source, "available_clock": available}


def _body_mount_transforms(body_config: dict) -> list[Transform]:
    transforms = []
    for component in body_config.get("components", []):
        name = component["id"]
        transforms.append(
            Transform(
                parent_frame=component["parent_frame"],
                child_frame=f"{name}/base",
                pose=Pose(**component["mount"]),
                authority=f"body/{name}",
                revision="mount",
            )
        )
    return transforms


@dataclass(frozen=True)
class Experiment:
    path: Path
    config: dict
    body_config: dict
    body: Body

    @classmethod
    def load(cls, path: Path) -> Experiment:
        path = Path(path)
        config = load_experiment_config(path)
        body_path = path.parent / config["body"]
        body_config = load_body_config(body_path)
        experiment = cls(
            path, config, body_config, read_body(body_config, body_path.parent)
        )
        experiment.validate()
        return experiment

    @property
    def episodes(self) -> list[dict]:
        return self.config["episodes"]

    @property
    def arm_ids(self) -> list[str]:
        return [a.id for a in self.body.arms]

    @property
    def control_parameters(self) -> dict:
        """Weighted-fusion runtime parameters derived from the controller block."""
        return {
            key: self.config["controller"][key]
            for key in (
                "mode",
                "max_age_ns",
                "max_interval_ns",
                "max_rotation_rad",
                "max_step_m",
            )
        }

    @staticmethod
    def participant_assignment(config: dict, who: str) -> tuple[str, dict]:
        """Return ``(kind, spec)`` for one strictly validated participant."""
        try:
            entry = config["participants"][who]
        except KeyError:
            raise ValueError(f"Unknown input participant {who!r}") from None
        kinds = {"teleoperator", "policy", "source"} & set(entry)
        if len(kinds) != 1:
            raise ValueError(f"Participant {who} needs exactly one input assignment")
        kind = next(iter(kinds))
        return kind, entry[kind]

    def participant_profile(self, who: str) -> dict:
        """Return the implementation-specific input profile of one participant."""
        return self.participant_assignment(self.config, who)[1]

    @property
    def input_profiles(self) -> dict[str, dict]:
        """Flattened participant implementation profiles keyed by participant ID."""
        return {
            who: self.participant_profile(who) for who in self.config["participants"]
        }

    @property
    def head_camera(self) -> HeadCameraRig | None:
        """A recorded experiment may override the camera mounted on its body."""
        if "head_camera" not in self.config:
            return self.body.head_camera
        spec = self.config["head_camera"]
        return HeadCameraRig(**spec) if spec is not None else None

    @property
    def session_clock_id(self) -> str:
        clock_config = self.config.get("clocks", {})
        if isinstance(clock_config, dict) and clock_config.get("session"):
            return clock_config["session"]
        return (
            "synthetic_session"
            if self.input_source == "synthetic"
            else "simulation_tick"
        )

    def frame_context(self) -> FrameContext:
        """Construct initial clock/frame state from the experiment and body."""
        registry = registry_from_config(
            self.config.get("clocks", {}), self.session_clock_id
        )
        store = store_from_config(self.config.get("frames", {}), registry)
        for transform in _body_mount_transforms(self.body_config):
            store.add(transform)
        for who, profile in self.input_profiles.items():
            if (
                _input_frame_spec(who, profile, self.arm_ids[0], self.body.root_frame)
                is None
            ):
                continue
            for arm in self.arm_ids:
                spec = _input_frame_spec(who, profile, arm, self.body.root_frame)
                assert spec is not None
                edge = (spec["control"], spec["reference"])
                if store.authority_for_edge(*edge) is not None:
                    if "mount" in profile:
                        raise ValueError(
                            f"Input {who} cannot use both mount and a configured frame edge"
                        )
                    continue
                store.add(
                    Transform(
                        parent_frame=spec["control"],
                        child_frame=spec["reference"],
                        pose=Pose(**profile.get("mount", {})),
                        authority=spec["authority"],
                        revision=spec["revision"],
                    )
                )
        return FrameContext(
            registry.session_clock_id, registry, store, self.body.root_frame
        )

    @property
    def tracking(self) -> dict:
        return tracking_settings(self.config)

    @property
    def input_source(self) -> str:
        """Classify the participant mix for trial pacing and validation."""
        kinds = []
        interactive = []
        for who in self.config["participants"]:
            kind, profile = self.participant_assignment(self.config, who)
            if kind == "source":
                kinds.append("synthetic")
            elif kind == "teleoperator" and profile.get("type") == "keyboard":
                kinds.append("keyboard")
                interactive.append("keyboard")
            else:
                kinds.append("live")
                interactive.append(kind)
        if (
            len(interactive) > 1
            and len(set(interactive)) == 1
            and interactive[0] == "keyboard"
        ):
            # Independent keyboard teleoperators can live in separate node processes.
            pass
        if "keyboard" in kinds and "live" in kinds:
            return "mixed"
        if "keyboard" in kinds:
            return "mixed" if "synthetic" in kinds else "keyboard"
        if "live" in kinds:
            return "mixed" if "synthetic" in kinds else "live"
        return "synthetic"

    def participant_presentations(self) -> dict[str, dict]:
        """Participant presentation is dataflow feedback wiring in the new schema."""
        return {}

    def synthetic_inputs(self, episode: dict) -> list[SyntheticInput]:
        profiles = self.input_profiles
        return [
            SyntheticInput.from_profile(
                who, profiles[who], self.config.get("ticks_per_episode")
            )
            for who in episode["weights"]
            if profiles[who].get("type") in {"scripted", "replay"}
        ]

    def target_weights(self, episode: dict) -> dict[str, dict[str, float]]:
        weights = episode["weights"]
        overrides = episode.get("target_weights", {})
        return {
            arm: _weights(overrides.get(arm, weights), set(weights))
            for arm in self.arm_ids
        }

    def validate(self) -> None:
        validate_metadata(self.config.get("metadata", {}))
        _positive_int(self.config["period_ns"], "period_ns")
        source = self.input_source
        steps = self.config.get("ticks_per_episode")
        positive_capture_interval(
            self.config.get("capture_every_ticks"), "capture_every_ticks"
        )
        if steps is not None or source == "synthetic":
            length = _positive_int(steps, "ticks_per_episode")
            if source == "synthetic" and length < 3:
                raise ValueError("A trajectory needs at least three ticks")
        if self.control_parameters["mode"] not in {"previous_target", "measured_pose"}:
            raise ValueError("Unknown reference mode")
        tracking_settings(self.config)
        for field in ("max_age_ns", "max_interval_ns"):
            _positive_int(self.control_parameters[field], field)
        for field in ("max_rotation_rad", "max_step_m"):
            value = self.control_parameters[field]
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{field} must be finite and positive")
        context = self.frame_context()
        for who, profile in self.input_profiles.items():
            if profile.get("basis", "torso") not in {"torso", "unity"}:
                raise ValueError("Expected torso or unity input basis")
            source_kind = (
                "synthetic"
                if "type" not in profile
                or profile.get("type") in {"scripted", "replay"}
                else profile.get("type")
            )
            if source_kind == "synthetic":
                SyntheticInput.from_profile(who, profile, steps)
            elif source_kind == "keyboard":
                for field, default in (
                    ("linear_speed_m_s", 0.10),
                    ("angular_speed_rad_s", 0.50),
                ):
                    speed = profile.get(field, default)
                    if not isfinite(speed) or speed <= 0:
                        raise ValueError(
                            f"participant {field} must be finite and positive"
                        )
            Pose(**profile.get("mount", {}))
            if not isfinite(profile.get("motion_scale", 1)):
                raise ValueError("Nonfinite retargeting scale")
            if _input_frame_spec(who, profile, self.arm_ids[0], self.body.root_frame):
                for arm in self.arm_ids:
                    spec = _input_frame_spec(who, profile, arm, self.body.root_frame)
                    assert spec is not None
                    if not context.frames.has_structural_path(
                        spec["reference"], spec["control"]
                    ):
                        raise ValueError(
                            f"No frame path for input {who} on {arm}: "
                            f"{spec['reference']} to {spec['control']}"
                        )
            timing = _input_timing_spec(who, profile)
            if timing is not None:
                for clock in timing.values():
                    if not context.clocks.has_clock(clock):
                        raise ValueError(f"Unknown clock {clock!r} for input {who}")
        ids = [e["id"] for e in self.episodes]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Episode IDs must be unique")
        targets = set(self.arm_ids)
        for episode in self.episodes:
            validate_metadata(episode.get("metadata", {}), "episode metadata")
            if source != "synthetic" and any(
                key in episode for key in ("events", "weight_changes", "active_targets")
            ):
                raise ValueError(
                    "Live episodes use window events and fixed per-arm weights"
                )
            participants = set(episode["weights"])
            if not participants.issubset(self.input_profiles):
                raise ValueError("Unknown input in episode")
            _weights(episode["weights"], participants)
            active_targets = set(episode.get("active_targets", self.arm_ids))
            if not (active_targets | set(episode.get("target_weights", {}))).issubset(
                targets
            ):
                raise ValueError("Unknown target in episode")
            for ratios in episode.get("target_weights", {}).values():
                _weights(ratios, participants)
            for event in episode.get("events", []):
                if type(event["tick"]) is not int or not 0 <= event["tick"] < steps:
                    raise ValueError("Event tick outside episode")
                if not event["targets"] or not set(event["targets"]).issubset(targets):
                    raise ValueError("Unknown or empty event targets")
                if event["kind"] == "rearm":
                    if not event.get("reason"):
                        raise ValueError("Re-arming requires a recorded reason")
                elif event["kind"] == "rebase":
                    who = event.get("operator")
                    if who not in participants:
                        raise ValueError(
                            "Rebase operator must participate in the episode"
                        )
                    profile = self.input_profiles[who]
                    if (
                        _input_frame_spec(
                            who, profile, event["targets"][0], self.body.root_frame
                        )
                        is None
                    ):
                        raise ValueError("Rebase requires a frame-aware input")
                    if (
                        not isinstance(event.get("revision"), str)
                        or not event["revision"]
                    ):
                        raise ValueError("Rebase requires a calibration revision")
                    if "pose" not in event:
                        raise ValueError("Rebase requires the new calibration pose")
                    Pose(**event["pose"])
                    if "authority" in event and (
                        not isinstance(event["authority"], str)
                        or not event["authority"]
                    ):
                        raise ValueError("Rebase authority must be a nonempty string")
                elif (
                    event["kind"] not in {"tracking_lost", "tracking_found"}
                    or event.get("operator") not in participants
                ):
                    raise ValueError("Invalid synthetic tracking event")
            last_tick = -1
            for event in episode.get("weight_changes", []):
                tick = event["tick"]
                if type(tick) is not int or not last_tick < tick < steps:
                    raise ValueError(
                        "Weight changes must be ordered, unique ticks within the trial"
                    )
                last_tick = tick
                _weights(event["weights"], participants)

    def select(self, episode_id: str | None) -> list[dict]:
        if episode_id is None:
            return self.episodes
        selected = [e for e in self.episodes if e["id"] == episode_id]
        if not selected:
            raise ValueError(f"Unknown episode {episode_id}")
        return selected


def pose_from_input(profile: dict, phase: float) -> Pose:
    translation = np.asarray(profile["translation_m"], dtype=float)
    rotation = np.asarray(profile["rotation_vector_rad"], dtype=float)
    if translation.shape != (3,) or rotation.shape != (3,):
        raise ValueError(
            "Synthetic motion must contain three translation and rotation values"
        )
    return Pose(
        tuple(phase * translation),
        tuple(Rotation.from_rotvec(phase * rotation).as_quat()),
    )


def _infer_sample_time(samples: dict, field: str) -> int:
    values = [
        index(record[field])
        for records in samples.values()
        for record in records.values()
        if field in record
    ]
    return max(values, default=0)


def _apply_rebase_events(
    context: FrameContext,
    profiles: dict,
    events: list[dict],
    *,
    time_ns: int,
    decision_ns: int,
) -> None:
    for event in events:
        if event.get("kind") != "rebase":
            continue
        who = event.get("operator")
        if not isinstance(who, str) or who not in profiles:
            raise ValueError(f"Unknown rebase operator {who!r}")
        for arm in event.get("targets", []):
            spec = _input_frame_spec(who, profiles[who], arm, context.root_frame)
            if spec is None:
                raise ValueError(f"Input {who} does not declare a frame for rebase")
            revision = event["revision"]
            parent = spec["control"]
            child = spec["reference"]
            authority = (
                event.get("authority")
                or context.frames.authority_for_edge(parent, child)
                or spec["authority"]
            )
            pose = Pose(**event["pose"])
            if (arm, who, revision) in context.applied_rebases:
                context.note_rebase(arm, who, revision, pose, authority)
                continue
            context.frames.add(
                Transform(
                    parent_frame=parent,
                    child_frame=child,
                    pose=pose,
                    authority=authority,
                    revision=revision,
                    time_ns=time_ns,
                    available_time_ns=decision_ns,
                    valid_start_ns=time_ns,
                    origin={
                        "event": "rebase",
                        "tick": event.get("tick"),
                        "operator": who,
                        "target_id": arm,
                        "source_time_ns": time_ns,
                        "source_clock_id": context.session_clock_id,
                        "available_time_ns": decision_ns,
                        "available_clock_id": context.session_clock_id,
                        "clock_uncertainty_ns": 0,
                    },
                )
            )
            context.note_rebase(arm, who, revision, pose, authority)


def retarget(
    samples: dict,
    profiles: dict,
    context: FrameContext | None = None,
    *,
    decision_ns: int | None = None,
    time_ns: int | None = None,
    events: list[dict] | None = None,
) -> dict:
    """Map input poses, preserving the legacy path when no frame metadata exists."""
    if context is not None:
        if time_ns is None:
            time_ns = _infer_sample_time(samples, "session_time_ns")
        if decision_ns is None:
            decision_ns = _infer_sample_time(samples, "available_time_ns")
        _apply_rebase_events(
            context,
            profiles,
            events or [],
            time_ns=time_ns,
            decision_ns=decision_ns,
        )

    mapped = {}
    for arm, records in samples.items():
        mapped[arm] = {}
        for who, raw in records.items():
            profile = profiles[who]
            record = dict(raw)
            rejection = ""
            timing_provenance: dict = {}
            declared_timing = any(
                key in record
                for key in ("source_time_ns", "source_clock_id", "available_clock_id")
            )
            if context is not None:
                resolved = resolve_sample_times(
                    record, context.clocks, decision_ns or 0
                )
                record = resolved.fields
                timing_provenance = resolved.provenance
                rejection = resolved.rejection

            raw_epoch = 0
            generation = 0
            session_epoch = raw_epoch
            stale_epoch = False
            if context is not None:
                raw_epoch = index(record["source_epoch"])
                epoch_mapping = context.map_source_epoch(arm, who, raw_epoch)
                session_epoch = epoch_mapping.session_epoch
                stale_epoch = epoch_mapping.stale
                generation = context.rebase_generations.get((arm, who), 0)
                record["source_epoch"] = session_epoch
                if stale_epoch:
                    rejection = rejection or "stale_epoch"

            root_frame = context.root_frame if context is not None else "avatar/torso"
            spec = _input_frame_spec(who, profile, arm, root_frame)
            reference = record.get("reference_frame") or (
                spec["reference"] if spec is not None else None
            )
            target_frame = record.get("target_frame") or (
                spec["target"] if spec is not None else None
            )
            control_frame = record.get("control_frame") or (
                spec["control"] if spec is not None else root_frame
            )
            frame_declared = reference is not None

            value = record["pose"]
            missing_input = value is None
            uses: tuple[dict, ...] = ()
            if value is not None:
                pose = Pose(**value)
                if profile.get("basis") == "unity":
                    pose = from_unity(pose)
                scaled = Pose(
                    tuple(np.asarray(pose.position) * profile.get("motion_scale", 1)),
                    pose.quaternion_xyzw,
                )
                if (
                    context is not None
                    and (declared_timing or frame_declared)
                    and rejection
                ):
                    value = None
                elif context is not None and frame_declared:
                    assert isinstance(reference, str)
                    assert isinstance(control_frame, str)
                    try:
                        transformed = transform_pose(
                            context.frames,
                            scaled,
                            reference_frame=reference,
                            control_frame=control_frame,
                            time_ns=index(record["session_time_ns"]),
                            decision_ns=decision_ns or 0,
                        )
                        pose = transformed.pose
                        uses = transformed.uses
                    except FrameError as exc:
                        rejection = exc.reason
                    value = None if rejection else asdict(pose)
                else:
                    value = asdict(compose(Pose(**profile.get("mount", {})), scaled))

            output = {**record, "pose": value}
            if context is not None and (declared_timing or frame_declared):
                if value is None:
                    output["validity"] = "invalid" if rejection else "missing"
                    output["reason"] = rejection or raw.get("reason", "pose_missing")
                else:
                    output["validity"] = "valid"
                    output["reason"] = ""
                output["configuration_revision"] = context.configuration_revision
            if timing_provenance:
                output["time_mapping"] = timing_provenance
            if context is not None and frame_declared:
                output["frame_transform"] = {
                    "reference_frame": reference,
                    "target_frame": target_frame,
                    "control_frame": control_frame,
                    "uses": uses,
                    "rebase_generation": generation,
                }
            if context is not None and (
                generation or session_epoch != raw_epoch or stale_epoch
            ):
                output["input_epoch"] = {
                    "source_epoch": raw_epoch,
                    "session_epoch": session_epoch,
                    "rebase_generation": generation,
                    "stale": stale_epoch,
                }
            if missing_input and context is not None and frame_declared:
                output["pose"] = None
            mapped[arm][who] = output
    return mapped


def _stream_sample_metadata(
    sample: dict,
    profile: dict,
    who: str,
    arm: str,
    ex: Experiment,
    context: FrameContext,
    time_ns: int,
) -> dict:
    result = dict(sample)
    spec = _input_frame_spec(who, profile, arm, ex.body.root_frame)
    if spec is not None:
        result["reference_frame"] = spec["reference"]
        result["target_frame"] = spec["target"]
        result["control_frame"] = spec["control"]
    timing = _input_timing_spec(who, profile)
    if timing is not None:
        source_clock = timing["source_clock"]
        available_clock = timing["available_clock"]
        result["source_time_ns"] = context.clocks.source_time_for_session(
            source_clock, time_ns
        )
        result["source_clock_id"] = source_clock
        result["available_time_ns"] = context.clocks.source_time_for_session(
            available_clock, time_ns
        )
        result["available_clock_id"] = available_clock
    return result


def stream_sample_metadata(
    sample: dict,
    profile: dict,
    who: str,
    arm: str,
    ex: Experiment,
    context: FrameContext,
    time_ns: int,
) -> dict:
    """Add the experiment-declared frame and clock provenance to one input sample."""
    return _stream_sample_metadata(sample, profile, who, arm, ex, context, time_ns)


def episode_tick_frames(
    ex: Experiment, episode: dict, start_ns: int = 0
) -> Iterator[dict]:
    """Yield experiment-owned tick timing, events, active targets and weights.

    The scaffold deliberately contains no operator poses. Direct execution fills it
    from the legacy in-process generators, while dora input nodes fill the same
    contract across a replaceable process boundary.
    """
    count = ex.config["ticks_per_episode"]
    period = ex.config["period_ns"]
    active = set(episode.get("active_targets", ex.arm_ids))
    participants = set(episode["weights"])
    changes = {
        change["tick"]: change["weights"]
        for change in episode.get("weight_changes", [])
    }
    weights = ex.target_weights(episode)
    for tick in range(count):
        events = [event for event in episode.get("events", []) if event["tick"] == tick]
        if tick in changes:
            weights = {arm: _weights(changes[tick], participants) for arm in ex.arm_ids}
        time_ns = start_ns + tick * period
        yield {
            "events": events,
            "type": "tick",
            "episode_id": episode["id"],
            "tick": tick,
            "time_ns": time_ns,
            "decision_ns": time_ns,
            "weights": weights,
            "active_targets": tuple(active),
            "participants": tuple(episode["weights"]),
        }


def frames(ex: Experiment, episode: dict, start_ns: int = 0) -> Iterator[dict]:
    if ex.input_source != "synthetic":
        raise ValueError("Use the keyboard subcommand for a live keyboard experiment")
    period = ex.config["period_ns"]
    active = set(episode.get("active_targets", ex.arm_ids))
    controllers = ex.synthetic_inputs(episode)

    lost = set()
    stream_context = ex.frame_context()
    for frame in episode_tick_frames(ex, episode, start_ns):
        tick = frame["tick"]
        time_ns = frame["time_ns"]
        events = frame["events"]
        for event in events:
            if event["kind"] == "tracking_lost":
                lost.update((arm, event["operator"]) for arm in event["targets"])
            elif event["kind"] == "tracking_found":
                lost.difference_update(
                    (arm, event["operator"]) for arm in event["targets"]
                )
        samples = {
            arm: {
                controller.operator_id: controller.sample(
                    tick if arm in active else 0, time_ns // period, time_ns
                )
                for controller in controllers
            }
            for arm in ex.arm_ids
        }
        for arm, records in samples.items():
            for who, record in records.items():
                records[who] = _stream_sample_metadata(
                    record,
                    ex.input_profiles[who],
                    who,
                    arm,
                    ex,
                    stream_context,
                    time_ns,
                )
        for arm, who in lost:
            samples[arm][who]["pose"] = None
        frame.pop("active_targets")
        frame.pop("participants")
        yield {**frame, "samples": samples}


def packets(ex: Experiment, episodes: list[dict]) -> Iterator[dict]:
    if ex.input_source != "synthetic":
        raise ValueError("Use the keyboard subcommand for a live keyboard experiment")
    start_ns = 0
    for episode in episodes:
        yield {
            "type": "episode_start",
            "episode_id": episode["id"],
            "task": episode.get("task", episode["id"]),
        }
        yield from frames(ex, episode, start_ns)
        yield {"type": "episode_end", "episode_id": episode["id"]}
        start_ns += ex.config["ticks_per_episode"] * ex.config["period_ns"]
