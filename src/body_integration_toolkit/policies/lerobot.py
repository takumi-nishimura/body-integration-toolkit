"""Lazy LeRobot-backed participant policy adapter.

The LeRobot dependency is intentionally isolated behind this module's runtime
loader. Importing the adapter and running tests with an injected policy does not
import or require LeRobot.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import import_module
from time import monotonic_ns
from typing import Any

from ..contracts import Pose
from ..sources.pose_envelope import RECEIVE_CLOCK_ID, TickContext
from .base import PolicyAction


class PolicyRuntimeUnavailable(RuntimeError):
    """The optional policy runtime or checkpoint cannot be used."""


class PolicyDecodeError(ValueError):
    """A policy returned an action outside the participant pose adapter contract."""


@dataclass(frozen=True)
class LeRobotPolicyConfig:
    """Configuration for one participant-side LeRobot policy."""

    participant_id: str
    checkpoint: str
    arm_ids: tuple[str, ...]
    observations: tuple[str, ...] = ("camera_frame", "body_state")
    device: str | None = None
    policy_type: str | None = None
    source_epoch: int = 0
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.participant_id, str) or not self.participant_id:
            raise ValueError("A LeRobot policy needs a nonempty participant_id")
        if not isinstance(self.checkpoint, str) or not self.checkpoint:
            raise ValueError("A LeRobot policy needs a nonempty checkpoint")
        if not self.arm_ids or len(set(self.arm_ids)) != len(self.arm_ids):
            raise ValueError("LeRobot arm_ids must be distinct and nonempty")
        if not self.observations or not all(self.observations):
            raise ValueError("LeRobot observations must be nonempty")
        if type(self.source_epoch) is not int or self.source_epoch < 0:
            raise ValueError("source_epoch must be a nonnegative integer")


@dataclass(frozen=True)
class DecodedPolicyAction:
    """Runtime-neutral action values returned by the action decoder."""

    poses: Mapping[str, Pose | None]
    hand_targets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _pose(value: Any) -> Pose | None:
    if value is None:
        return None
    if isinstance(value, Pose):
        return value
    if isinstance(value, Mapping):
        return Pose(**dict(value))
    raise PolicyDecodeError("LeRobot action poses must be Pose objects or mappings")


def _decode_one(raw: Any, arm_ids: tuple[str, ...]) -> DecodedPolicyAction:
    """Decode one mapping-shaped action; tensor backends are adapter-specific."""
    if isinstance(raw, DecodedPolicyAction):
        return raw
    if hasattr(raw, "tolist") and not isinstance(raw, Mapping):
        raw = raw.tolist()
    if not isinstance(raw, Mapping):
        raise PolicyDecodeError(
            "LeRobot actions must be mappings with 'poses' or arm-id keys; "
            "inject an action_decoder for tensor or checkpoint-specific layouts"
        )
    raw_poses = raw.get("poses") if "poses" in raw else raw
    if not isinstance(raw_poses, Mapping):
        raise PolicyDecodeError("LeRobot action 'poses' must be a mapping")
    if unknown := set(raw_poses) - set(arm_ids):
        raise PolicyDecodeError(
            f"LeRobot action targets unknown arms: {sorted(unknown)}"
        )
    raw_hands = raw.get("hand_targets", {})
    if not isinstance(raw_hands, Mapping):
        raise PolicyDecodeError("LeRobot action 'hand_targets' must be a mapping")
    if unknown_hands := set(raw_hands) - set(arm_ids):
        raise PolicyDecodeError(
            f"LeRobot hand targets unknown arms: {sorted(unknown_hands)}"
        )
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise PolicyDecodeError("LeRobot action 'metadata' must be a mapping")
    return DecodedPolicyAction(
        poses={arm: _pose(raw_poses.get(arm)) for arm in arm_ids},
        hand_targets={arm: dict(raw_hands[arm]) for arm in raw_hands},
        metadata=dict(metadata),
    )


def _decode_action(raw: Any, arm_ids: tuple[str, ...]) -> list[DecodedPolicyAction]:
    if hasattr(raw, "tolist") and not isinstance(raw, Mapping):
        raw = raw.tolist()
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes | Mapping):
        return [_decode_one(item, arm_ids) for item in raw]
    return [_decode_one(raw, arm_ids)]


def default_lerobot_policy_factory(config: LeRobotPolicyConfig) -> Any:
    """Load a policy through LeRobot only when live inference is requested."""
    factory = None
    errors = []
    for module_name in ("lerobot.policies.factory", "lerobot.common.policies.factory"):
        try:
            factory = import_module(module_name)
            break
        except ImportError as exc:
            errors.append(str(exc))
    if factory is None or not hasattr(factory, "make_policy"):
        raise PolicyRuntimeUnavailable(
            "lerobot is not installed or exposes no supported make_policy factory; "
            "inject a policy for unit tests or install the optional runtime"
        )
    kwargs: dict[str, Any] = dict(config.extra)
    if config.device is not None:
        kwargs["device"] = config.device
    try:
        if config.policy_type is not None:
            return factory.make_policy(config.policy_type, config.checkpoint, **kwargs)
        return factory.make_policy(config.checkpoint, **kwargs)
    except TypeError:
        # LeRobot's factory signature has changed across releases. Retry the most
        # common checkpoint-only form rather than encoding one version into the
        # realtime adapter contract.
        return factory.make_policy(config.checkpoint)


class LeRobotParticipantPolicy:
    """Adapt a LeRobot-style policy to the participant action contract.

    ``observe`` stamps the arrival of the newest observation on the local receiver
    clock. ``predict`` separately stamps inference completion. If a policy returns
    an action chunk, later elements keep those original times instead of being
    re-stamped when consumed. A ``None`` policy result means asynchronous inference
    has not completed and yields no action for that tick.
    """

    def __init__(
        self,
        config: LeRobotPolicyConfig,
        *,
        policy: Any = None,
        policy_factory: Callable[[LeRobotPolicyConfig], Any] | None = None,
        action_decoder: Callable[[Any, LeRobotPolicyConfig], Any] | None = None,
        clock: Callable[[], int] = monotonic_ns,
    ) -> None:
        self.config = config
        self.participant_id = config.participant_id
        self.arm_ids = tuple(config.arm_ids)
        self._policy = policy
        self._factory = policy_factory or default_lerobot_policy_factory
        self._action_decoder = action_decoder
        self._clock = clock
        self._connected = False
        self._observation: dict[str, Any] | None = None
        self._observation_host_ns: int | None = None
        self._observation_sequence = 0
        self._sequence = 0
        self._inference_sequence = 0
        self._chunk_remaining: list[tuple[int, DecodedPolicyAction]] = []
        self._chunk_times: dict[str, Any] | None = None

    def connect(self) -> None:
        if self._policy is None:
            self._policy = self._factory(self.config)
        if self._policy is None:
            raise PolicyRuntimeUnavailable("The LeRobot policy factory returned None")
        self._connected = True

    def disconnect(self) -> None:
        close = getattr(self._policy, "close", None)
        if callable(close):
            close()
        self._connected = False

    def observe(
        self,
        camera_frame: Mapping[str, Any] | None = None,
        body_state: Mapping[str, Any] | None = None,
    ) -> None:
        if camera_frame is None and body_state is None:
            return
        received = self._clock()
        self._observation = {
            "camera_frame": camera_frame,
            "body_state": body_state,
            "observation_sequence": self._observation_sequence,
        }
        self._observation_host_ns = received
        self._observation_sequence += 1

    def _observation_evidence(self) -> dict[str, Any]:
        assert self._observation is not None
        evidence: dict[str, Any] = {
            "observation_sequence": self._observation["observation_sequence"],
            "observation_receive_time_ns": self._observation_host_ns,
            "observation_clock_id": RECEIVE_CLOCK_ID,
        }
        camera = self._observation.get("camera_frame")
        body = self._observation.get("body_state")
        if isinstance(camera, Mapping):
            evidence["camera_frame"] = {
                key: camera.get(key)
                for key in (
                    "camera_id",
                    "frame_id",
                    "source_time_ns",
                    "available_time_ns",
                    "clock_id",
                )
                if key in camera
            }
        if isinstance(body, Mapping):
            evidence["body_state"] = {
                key: body.get(key)
                for key in ("control_sequence", "episode_id", "tick", "request_id")
                if key in body
            }
        return evidence

    def _call_policy(self, observation: Mapping[str, Any]) -> Any:
        assert self._policy is not None
        select = getattr(self._policy, "select_action", None)
        if callable(select):
            return select(observation)
        predict = getattr(self._policy, "predict", None)
        if callable(predict):
            return predict(observation)
        if callable(self._policy):
            return self._policy(observation)
        raise PolicyRuntimeUnavailable(
            "The LeRobot policy object exposes neither select_action nor predict"
        )

    def _make_action(
        self,
        decoded: DecodedPolicyAction,
        *,
        source_time_ns: int,
        inference_start_ns: int,
        inference_end_ns: int,
        inference_sequence: int,
        chunk_index: int,
        chunk_length: int,
        observation_evidence: Mapping[str, Any] | None = None,
        inference_status: str | None = None,
    ) -> PolicyAction:
        sequence = self._sequence
        self._sequence += 1
        inference = {
            "status": (
                inference_status
                if inference_status is not None
                else ("chunked" if chunk_length > 1 else "completed")
            ),
            "inference_sequence": inference_sequence,
            "inference_start_time_ns": inference_start_ns,
            "inference_end_time_ns": inference_end_ns,
            "chunk_index": chunk_index,
            "chunk_length": chunk_length,
            "deferred": chunk_index > 0,
        }
        metadata = {
            "inference": inference,
            "observation": (
                self._observation_evidence()
                if observation_evidence is None
                else dict(observation_evidence)
            ),
            "decoder": dict(decoded.metadata),
        }
        sample_metadata = {
            arm: {
                "validity": "valid" if pose is not None else "policy_target_missing",
                "reason": "" if pose is not None else "policy_target_missing",
            }
            for arm, pose in decoded.poses.items()
        }
        return PolicyAction(
            poses=decoded.poses,
            source_epoch=self.config.source_epoch,
            sequence=sequence,
            source_time_ns=source_time_ns,
            available_time_ns=inference_end_ns,
            input_adapter="lerobot_participant_policy",
            input_origin={
                "kind": "lerobot_policy",
                "checkpoint": self.config.checkpoint,
                "observations": list(self.config.observations),
            },
            clock_id=RECEIVE_CLOCK_ID,
            hand_targets=decoded.hand_targets,
            sample_metadata=sample_metadata,
            input_metadata=metadata,
        )

    def _emit_chunked(self) -> PolicyAction | None:
        if not self._chunk_remaining or self._chunk_times is None:
            return None
        index, decoded = self._chunk_remaining.pop(0)
        times = self._chunk_times
        action = self._make_action(
            decoded,
            source_time_ns=times["source_time_ns"],
            inference_start_ns=times["inference_start_ns"],
            inference_end_ns=times["inference_end_ns"],
            inference_sequence=times["inference_sequence"],
            chunk_index=index,
            chunk_length=times["chunk_length"],
            observation_evidence=times["observation_evidence"],
        )
        if not self._chunk_remaining:
            self._chunk_times = None
        return action

    def predict(self, tick_context: TickContext) -> PolicyAction | None:
        del tick_context
        chunked = self._emit_chunked()
        if chunked is not None:
            return chunked
        if self._observation is None or self._observation_host_ns is None:
            return None
        if self._policy is None:
            raise PolicyRuntimeUnavailable(
                "The LeRobot policy is not connected; call connect or inject a policy"
            )
        inference_start = self._clock()
        raw = self._call_policy(self._observation)
        inference_end = self._clock()
        if raw is None:
            missing = DecodedPolicyAction(
                poses={arm: None for arm in self.arm_ids},
                metadata={"decode_status": "inference_pending"},
            )
            return self._make_action(
                missing,
                source_time_ns=self._observation_host_ns,
                inference_start_ns=inference_start,
                inference_end_ns=inference_end,
                inference_sequence=self._inference_sequence,
                chunk_index=0,
                chunk_length=1,
                inference_status="inference_pending",
            )
        if self._action_decoder is not None:
            raw = self._action_decoder(raw, self.config)
        decoded = _decode_action(raw, self.arm_ids)
        inference_sequence = self._inference_sequence
        self._inference_sequence += 1
        times = {
            "source_time_ns": self._observation_host_ns,
            "inference_start_ns": inference_start,
            "inference_end_ns": inference_end,
            "inference_sequence": inference_sequence,
            "chunk_length": len(decoded),
            "observation_evidence": self._observation_evidence(),
        }
        if len(decoded) > 1:
            self._chunk_remaining = list(enumerate(decoded))[1:]
            self._chunk_times = times
        return self._make_action(
            decoded[0],
            source_time_ns=times["source_time_ns"],
            inference_start_ns=inference_start,
            inference_end_ns=inference_end,
            inference_sequence=inference_sequence,
            chunk_index=0,
            chunk_length=len(decoded),
        )
