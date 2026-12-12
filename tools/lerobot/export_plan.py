"""Select fixed-rate, causal observation/command pairs from a verified session."""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass, field, replace
from math import isfinite

import numpy as np

POSE_NAMES = ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
IMAGE_KEY = "observation.images.head"
WEIGHTS_KEY = "fusion.weights"


def _names(value: object, key: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a nonempty list of names")
    names = []
    for name in value:
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid name in {key}")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError(f"{key} contains duplicate names")
    return names


def _integer(value: object, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{key} must be an integer")
    return value


def _vector(values: object, size: int, key: str) -> np.ndarray:
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"{key} must contain {size} values")
    if any(not isinstance(x, (int, float)) or isinstance(x, bool) for x in values):
        raise ValueError(f"Invalid numeric value in {key}")
    array = np.asarray(values, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"Unrepresentable value in {key}")
    return array


@dataclass(frozen=True)
class Camera:
    name: str
    shape: tuple[int, int, int]
    storage: str

    @property
    def key(self) -> str:
        return f"observation.images.{self.name}"

    def reference(self, record: dict) -> dict | None:
        if self.storage == "image":
            return record.get("head_image")
        return record.get("camera_frames", {}).get(self.name)


def _rgb_shape(value: object, key: str) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{key} must be [height, width, 3]")
    h, w, c = (_integer(dim, key) for dim in value)
    if h <= 0 or w <= 0 or c != 3:
        raise ValueError(f"{key} must be [positive height, positive width, 3]")
    return h, w, c


def _cameras(config: dict) -> list[Camera]:
    videos = config.get("video_cameras", {})
    if not isinstance(videos, dict):
        raise TypeError("video_cameras must map camera IDs to [height, width, 3]")
    cameras = []
    for name, shape in videos.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid video camera ID: {name!r}")
        cameras.append(
            Camera(name, _rgb_shape(shape, f"video_cameras.{name}"), "video")
        )
    if (shape := config.get("head_image_shape")) is not None:
        if "head" in videos:
            raise ValueError(
                f"head_image_shape and video_cameras.head both register {IMAGE_KEY}"
            )
        cameras.append(Camera("head", _rgb_shape(shape, "head_image_shape"), "image"))
    return cameras


class ExportSchema:
    def __init__(self, manifest: dict, config: dict):
        keys = {
            "arm_ids",
            "fps",
            "state",
            "command_space",
            "joint_names",
            "max_age_ns",
            "camera_max_age_ns",
            "head_image_shape",
            "video_cameras",
            "episode_ids",
            "fusion_weight_operators",
        }
        if extra := config.keys() - keys:
            raise ValueError(f"Unknown export settings: {sorted(extra)}")
        self.schema_version = manifest.get("schema_version", 1)
        if type(self.schema_version) is not int or self.schema_version < 1:
            raise ValueError("schema_version must be a positive integer")
        clock = manifest.get("clock_id")
        if not isinstance(clock, str) or not clock:
            raise ValueError("Source manifest must identify clock_id")
        self.clock = clock
        self.clock_epoch = manifest.get("clock_epoch")
        if self.clock_epoch is not None:
            self.clock_epoch = _integer(self.clock_epoch, "clock_epoch")
        elif self.schema_version >= 2:
            raise ValueError("schema v2 requires an integer clock_epoch")
        self.period = _integer(manifest.get("period_ns"), "period_ns")
        self.fps = _integer(config.get("fps"), "fps")
        if self.period <= 0 or self.fps <= 0 or self.fps * self.period > 1_000_000_000:
            raise ValueError(
                "FPS must be positive and at most the native control frequency"
            )
        self.max_age = _integer(config.get("max_age_ns"), "max_age_ns")
        if self.max_age < 0:
            raise ValueError("max_age_ns must be nonnegative")
        self.camera_max_age = _integer(
            config.get("camera_max_age_ns", self.max_age), "camera_max_age_ns"
        )
        if self.camera_max_age < 0:
            raise ValueError("camera_max_age_ns must be nonnegative")
        self.arms = _names(config.get("arm_ids"), "arm_ids")
        if set(self.arms) - set(_names(manifest.get("arm_ids"), "manifest arm_ids")):
            raise ValueError("Selected arm_ids are absent from the source")
        self.episode_ids = (
            set(_names(config["episode_ids"], "episode_ids"))
            if config.get("episode_ids") is not None
            else None
        )
        self.state = config.get("state")
        self.command_space = config.get("command_space")
        if self.state not in ("pose", "joint_positions"):
            raise ValueError("state must be pose or joint_positions")
        if self.command_space not in ("tcp_pose_xyzw", "joint_position_rad"):
            raise ValueError("Unsupported command_space")

        joint_indices = {}
        joint_features = []
        if (
            self.state == "joint_positions"
            or self.command_space == "joint_position_rad"
        ):
            joints = config.get("joint_names")
            source_joints = manifest.get("joint_names")
            if (
                not isinstance(joints, dict)
                or joints.keys() != set(self.arms)
                or not isinstance(source_joints, dict)
            ):
                raise ValueError(
                    "Provide joint_names per selected arm in config and manifest"
                )
            for arm in self.arms:
                order = _names(joints[arm], f"joint_names.{arm}")
                native = _names(source_joints.get(arm), f"manifest joint_names.{arm}")
                if set(order) != set(native):
                    raise ValueError(
                        f"joint_names for {arm} must match the source joint set"
                    )
                joint_indices[arm] = [native.index(name) for name in order]
                joint_features.extend(f"{arm}.{name}_rad" for name in order)
        elif config.get("joint_names"):
            raise ValueError("joint_names only applies to joint features")
        self.joint_indices = joint_indices
        pose_features = [f"{arm}.{name}" for arm in self.arms for name in POSE_NAMES]
        state_names = pose_features if self.state == "pose" else joint_features
        action_names = (
            pose_features if self.command_space == "tcp_pose_xyzw" else joint_features
        )
        self.features: dict[str, dict] = {
            key: {"dtype": "float32", "shape": (len(names),), "names": names}
            for key, names in (
                ("observation.state", state_names),
                ("action", action_names),
            )
        }
        operators = config.get("fusion_weight_operators")
        self.weight_operators = (
            None if operators is None else _names(operators, "fusion_weight_operators")
        )
        if self.weight_operators is not None:
            names = [f"{arm}.{op}" for arm in self.arms for op in self.weight_operators]
            self.features[WEIGHTS_KEY] = {
                "dtype": "float32",
                "shape": (len(names),),
                "names": names,
            }
        self.cameras = _cameras(config)
        for camera in self.cameras:
            self.features[camera.key] = {
                "dtype": camera.storage,
                "shape": camera.shape,
                "names": ["height", "width", "channels"],
            }

    def joint_vector(self, arm: str, values: object) -> np.ndarray:
        indices = self.joint_indices[arm]
        return _vector(values, len(indices), f"{arm} joints")[indices]


class _Exclude(Exception):
    def __init__(
        self, reason: str, arm: str | None = None, *, camera: str | None = None
    ):
        self.reason = reason
        self.arm = arm
        self.camera = camera


def _causal_time(
    kind: str,
    source: object,
    available: object,
    decision: int,
    max_age: int,
    arm: str | None = None,
) -> None:
    if (
        type(source) is not int
        or type(available) is not int
        or not source <= available <= decision
    ):
        raise _Exclude(f"{kind}_unavailable", arm)
    if decision - source > max_age:
        raise _Exclude(f"{kind}_stale", arm)


@dataclass
class Frame:
    state: np.ndarray
    action: np.ndarray
    source: dict
    task: str
    weights: np.ndarray | None = None


def _fusion_weights(
    record: dict, decision: dict, schema: ExportSchema, arm: str
) -> dict[str, float]:
    """Read the normalized ratios the fusion controller applied to this arm."""
    assert schema.weight_operators is not None
    recorded = decision.get("weights")
    if not isinstance(recorded, dict):
        raise _Exclude("fusion_weights_missing", arm)
    if extra := recorded.keys() - set(schema.weight_operators):
        raise ValueError(
            f"Recorded fusion weights at {record['episode_id']}/{record['tick']}/{arm} "
            f"include unconfigured operators {sorted(extra)}"
        )
    if not set(schema.weight_operators) <= recorded.keys():
        raise _Exclude("fusion_weights_missing", arm)
    values = {op: recorded[op] for op in schema.weight_operators}
    if any(
        not isinstance(v, (int, float))
        or isinstance(v, bool)
        or not isfinite(v)
        or not 0 <= v <= 1
        for v in values.values()
    ):
        raise _Exclude("fusion_weights_invalid", arm)
    return values


def _strict_state_timing(
    target: dict, observed: dict, schema: ExportSchema, arm: str
) -> tuple[object, object]:
    required = {
        "observed_time_ns",
        "available_time_ns",
        "clock_id",
        "clock_epoch",
        "validity",
        "origin",
    }
    if schema.schema_version >= 2 and not required <= observed.keys():
        raise _Exclude("state_timing_required", arm)
    legacy_keys = {"observed_time_ns", "available_time_ns", "clock_id", "validity"}
    if schema.schema_version < 2 and not legacy_keys & observed.keys():
        return target.get("observed_time_ns"), target.get("available_time_ns")
    if observed.get("validity", "valid") != "valid":
        raise _Exclude("state_invalid", arm)
    if schema.schema_version >= 2 and observed.get("origin") not in {
        "measured",
        "simulated_measurement",
    }:
        raise _Exclude("state_origin", arm)
    if observed.get("clock_id") != schema.clock:
        raise _Exclude("state_clock", arm)
    epoch = observed.get("clock_epoch")
    if schema.clock_epoch is not None and (
        epoch != schema.clock_epoch
        or (schema.schema_version >= 2 and type(epoch) is not int)
    ):
        raise _Exclude("state_clock_epoch", arm)
    source = observed.get("observed_time_ns")
    available = observed.get("available_time_ns")
    if schema.schema_version >= 2 and (
        type(source) is not int or type(available) is not int
    ):
        raise _Exclude("state_time_invalid", arm)
    for key, value in (("observed_time_ns", source), ("available_time_ns", available)):
        if key in target and target[key] != value:
            raise _Exclude("state_time_mismatch", arm)
    return source, available


def _strict_command_result(
    record: dict,
    target: dict,
    command: dict | None,
    command_id: object,
    arm: str,
    schema: ExportSchema,
) -> None:
    if "command_result" not in target:
        if schema.schema_version >= 2:
            raise _Exclude("command_result_required", arm)
        return
    result = target["command_result"]
    if not isinstance(result, dict):
        raise _Exclude("command_result_invalid", arm)
    outcome = result.get("outcome")
    if outcome != "accepted":
        reasons = {
            "rejected": "command_rejected",
            "unknown": "command_unknown",
            "not_sent": "command_not_sent",
        }
        raise _Exclude(reasons.get(outcome, "command_outcome_invalid"), arm)
    if (
        result.get("attempted") is not True
        or result.get("command_id") != command_id
        or result.get("target_id") != arm
        or result.get("attempt_tick") != record.get("tick")
        or result.get("accepted_target") is None
        or result.get("command_space") != schema.command_space
        or result.get("sent_values") is None
    ):
        raise _Exclude("command_result_mismatch", arm)
    if schema.schema_version >= 2:
        sent_result_time = result.get("sent_time_ns")
        decision = _integer(record.get("decision_ns"), "decision_ns")
        if type(sent_result_time) is not int or sent_result_time < decision:
            raise _Exclude("command_time_invalid", arm)
    if command is not None:
        comparisons = (
            ("command_id", command_id),
            ("target_id", arm),
            ("attempt_tick", record.get("tick")),
            ("accepted_target", result["accepted_target"]),
            ("sent_values", result["sent_values"]),
            ("outcome", result["outcome"]),
            ("sent_time_ns", result.get("sent_time_ns")),
        )
        if schema.schema_version >= 2:
            mismatched = any(
                command.get(key) != expected for key, expected in comparisons
            )
        else:
            mismatched = any(
                key in command and command[key] != expected
                for key, expected in comparisons
            )
        if mismatched:
            raise _Exclude("command_result_mismatch", arm)


def _frame(record: dict, offset: int, task: str, schema: ExportSchema) -> Frame:
    if record.get("control_fault") is not None:
        raise _Exclude("control_fault")
    decision = _integer(record.get("decision_ns"), "decision_ns")
    if decision < record["time_ns"]:
        raise _Exclude("decision_before_tick")
    ref = {key: record[key] for key in ("episode_id", "tick", "time_ns", "decision_ns")}
    ref.update(source_record_index=offset, arms={})
    states, actions, weights = [], [], []
    targets = record.get("targets") or {}
    for arm in schema.arms:
        target = targets.get(arm)
        if not isinstance(target, dict):
            raise _Exclude("target_missing", arm)
        command = target.get("command")
        arm_decision = target.get("decision")
        if not isinstance(arm_decision, dict):
            raise _Exclude("decision_missing", arm)
        if arm_decision.get("decision_ns", decision) != decision:
            raise _Exclude("decision_time_mismatch", arm)
        command_id = arm_decision.get("command_id")
        _strict_command_result(record, target, command, command_id, arm, schema)
        if (
            command is None
            or command.get("accepted_target") is None
            or command.get("sent_values") is None
            or command_id is None
            or arm_decision.get("status") in ("HOLD", "SKIPPED", "PENDING")
        ):
            raise _Exclude("command_not_sent", arm)
        if command.get("command_id", command_id) != command_id:
            raise _Exclude("command_id_mismatch", arm)
        sent_time = command.get("sent_time_ns")
        if sent_time is not None and (
            type(sent_time) is not int or sent_time < decision
        ):
            raise _Exclude("command_time_invalid", arm)
        if command.get("command_space") != schema.command_space:
            raise ValueError(
                f"Recorded command_space at {record['episode_id']}/{record['tick']}/{arm} "
                f"is {command.get('command_space')!r}, expected {schema.command_space!r}"
            )
        observed = target.get("observed")
        if not isinstance(observed, dict) or observed.get(schema.state) is None:
            raise _Exclude("state_missing", arm)
        if (
            schema.schema_version >= 2
            or "observed_time_ns" in observed
            or "available_time_ns" in observed
            or "clock_id" in observed
        ):
            source_time, available_time = _strict_state_timing(
                target, observed, schema, arm
            )
        else:
            if target.get("clock_id", schema.clock) != schema.clock:
                raise _Exclude("state_clock", arm)
            source_time = target.get("observed_time_ns")
            available_time = target.get("available_time_ns")
        _causal_time(
            "state",
            source_time,
            available_time,
            decision,
            schema.max_age,
            arm,
        )
        applied = (
            None
            if schema.weight_operators is None
            else _fusion_weights(record, arm_decision, schema, arm)
        )
        if schema.state == "pose":
            pose = observed["pose"]
            states.extend(
                (
                    _vector(pose["position"], 3, "position"),
                    _vector(pose["quaternion_xyzw"], 4, "quaternion_xyzw"),
                )
            )
        else:
            states.append(schema.joint_vector(arm, observed["joint_positions"]))
        sent = command["sent_values"]
        actions.append(
            _vector(sent, 7, "sent TCP")
            if schema.command_space == "tcp_pose_xyzw"
            else schema.joint_vector(arm, sent)
        )
        ref["arms"][arm] = {
            "command_id": command_id,
            "observed_time_ns": source_time,
            "available_time_ns": available_time,
            "sent_time_ns": sent_time,
        }
        if applied is not None:
            ref["arms"][arm]["fusion_weights"] = applied
            weights.extend(applied.values())
    return Frame(
        np.concatenate(states),
        np.concatenate(actions),
        ref,
        task,
        None
        if schema.weight_operators is None
        else np.asarray(weights, dtype=np.float32),
    )


@dataclass
class Plan:
    segments: list[list[Frame]] = field(default_factory=list)
    exclusions: list[dict] = field(default_factory=list)
    source_episodes: list[dict] = field(default_factory=list)
    decimated_ticks: int = 0


class _CameraHistory:
    """Keep the newest acquisition visible to a decision, including delayed arrivals."""

    def __init__(self, camera: Camera):
        self.camera = camera
        self.pending: list[tuple[int, int, dict]] = []
        self.latest: dict | None = None
        self.empty_reason = "image_missing"

    def observe(self, record: dict, source: dict, clock: str, plan: Plan) -> None:
        image = self.camera.reference(record)
        if image is None:
            return
        acquired = image.get("source_time_ns")
        available = image.get("available_time_ns")
        if image.get("clock_id") != clock:
            reason = "image_clock"
        elif (
            self.camera.storage == "video"
            and image.get("camera_id", self.camera.name) != self.camera.name
        ):
            reason = "image_camera_id"
        elif (
            type(acquired) is not int
            or type(available) is not int
            or acquired > available
        ):
            reason = "image_unavailable"
        else:
            index = source["source_record_index"]
            ref = {**image, "source_record_index": index, "source_tick": source["tick"]}
            heapq.heappush(self.pending, (available, index, ref))
            return
        self.empty_reason = reason
        plan.exclusions.append(
            {
                "scope": "camera_reference",
                "camera": self.camera.name,
                "reason": reason,
                "episode_id": source["episode_id"],
                "tick": source["tick"],
                "source_record_index": source["source_record_index"],
            }
        )

    def at(self, decision: int, max_age: int) -> dict:
        while self.pending and self.pending[0][0] <= decision:
            _, _, image = heapq.heappop(self.pending)
            if (
                self.latest is None
                or image["source_time_ns"] >= self.latest["source_time_ns"]
            ):
                self.latest = image
        if self.latest is None:
            raise _Exclude(
                "image_unavailable" if self.pending else self.empty_reason,
                camera=self.camera.name,
            )
        if decision - self.latest["source_time_ns"] > max_age:
            raise _Exclude("image_stale", camera=self.camera.name)
        return self.latest


def _at_grid(
    frame: Frame,
    grid: int,
    histories: list[_CameraHistory],
    max_age: int,
    records: list[dict],
) -> Frame:
    ref: dict = {**frame.source, "grid_time_ns": grid}
    for arm, command in ref["arms"].items():
        sent = command["sent_time_ns"]
        if sent is not None and sent > grid:
            raise _Exclude("command_not_yet_sent", arm)
    if histories:
        ref["camera_frames"] = {}
        for history in histories:
            image = history.at(ref["decision_ns"], max_age)
            ref["camera_frames"][history.camera.name] = image
            if history.camera.storage == "image":
                ref["head_image"] = records[image["source_record_index"]]["head_image"]
    return replace(frame, source=ref)


def _sample_run(
    native: list[Frame], records: list[dict], schema: ExportSchema, plan: Plan
):
    """Sample one uninterrupted run without moving its grid when an image is missing."""
    histories = [_CameraHistory(camera) for camera in schema.cameras]
    segment = []
    start = native[0].source["time_ns"]
    end = native[-1].source["time_ns"]
    count = 1 + (end - start) * schema.fps // 1_000_000_000
    consumed = sampled = 0
    for step in range(count):
        grid = start + step * 1_000_000_000 // schema.fps
        previous = consumed
        while consumed < len(native) and native[consumed].source["decision_ns"] <= grid:
            source = native[consumed].source
            raw = records[source["source_record_index"]]
            for history in histories:
                history.observe(raw, source, schema.clock, plan)
            consumed += 1
        where = {"episode_id": native[0].source["episode_id"], "grid_time_ns": grid}
        try:
            if consumed == 0:
                raise _Exclude("decision_unavailable")
            sampled += int(consumed != previous)
            frame = native[consumed - 1]
            where.update(
                tick=frame.source["tick"],
                source_record_index=frame.source["source_record_index"],
            )
            row = _at_grid(frame, grid, histories, schema.camera_max_age, records)
        except _Exclude as excluded:
            plan.exclusions.append(
                {
                    **where,
                    "scope": "output_grid",
                    "reason": excluded.reason,
                    "arm": excluded.arm,
                    "camera": excluded.camera,
                }
            )
            segment = []
            continue
        if not segment:
            plan.segments.append(segment)
        segment.append(row)
    plan.decimated_ticks += len(native) - sampled


def plan_episodes(records: list[dict], schema: ExportSchema) -> Plan:
    """Split at native control boundaries, then join camera frames at output grids."""
    plan = Plan()
    runs = []
    seen = set()
    selected = False
    segment = []
    prev_tick = prev_time = prev_decision = None
    task = ""
    for offset, record in enumerate(records):
        kind = record["type"]
        if kind == "episode_start":
            eid = record["episode_id"]
            seen.add(eid)
            selected = schema.episode_ids is None or eid in schema.episode_ids
            task = record.get("task")
            if not isinstance(task, str) or not task:
                raise ValueError(f"Missing task for episode {eid!r}")
            plan.source_episodes.append(
                {
                    "episode_id": eid,
                    "task": task,
                    "selected": selected,
                    "start_record_index": offset,
                }
            )
            prev_tick = prev_time = prev_decision = None
            segment = []
        elif kind == "episode_end":
            plan.source_episodes[-1]["end_record_index"] = offset
            selected = False
        elif selected and kind == "tick":
            tick = _integer(record.get("tick"), "tick")
            where = {
                "episode_id": record["episode_id"],
                "tick": tick,
                "source_record_index": offset,
            }
            if record.get("clock_id", schema.clock) != schema.clock:
                plan.exclusions.append(
                    {**where, "reason": "decision_clock", "arm": None}
                )
                prev_tick = prev_time = prev_decision = None
                segment = []
                continue
            time = _integer(record.get("time_ns"), "time_ns")
            decision = _integer(record.get("decision_ns"), "decision_ns")
            if (
                prev_tick is not None
                and prev_time is not None
                and prev_decision is not None
            ):
                if tick <= prev_tick or time <= prev_time or decision <= prev_decision:
                    raise ValueError(
                        f"Nonmonotone source tick, time or decision at {where}"
                    )
                if tick != prev_tick + 1 or time != prev_time + schema.period:
                    plan.exclusions.append(
                        {
                            **where,
                            "reason": "source_gap",
                            "previous_tick": prev_tick,
                            "previous_time_ns": prev_time,
                            "time_ns": time,
                        }
                    )
                    segment = []
            prev_tick, prev_time, prev_decision = tick, time, decision
            try:
                frame = _frame(record, offset, task, schema)
            except _Exclude as excluded:
                plan.exclusions.append(
                    {**where, "reason": excluded.reason, "arm": excluded.arm}
                )
                segment = []
                continue
            if not segment:
                runs.append(segment)
            segment.append(frame)
    if schema.episode_ids and (unknown := schema.episode_ids - seen):
        raise ValueError(f"Unknown episode_ids: {sorted(unknown)}")
    for run in runs:
        _sample_run(run, records, schema, plan)
    if not plan.segments:
        reasons = sorted({item["reason"] for item in plan.exclusions})
        raise ValueError(f"No eligible frames in selected episodes: {reasons}")
    return plan
