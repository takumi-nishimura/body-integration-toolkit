"""Shared sensor streams, the participant pose contract and non-interactive sources."""

from .mocap_stream import (
    MOCAP_FRAME_MESSAGE,
    MocapFrame,
    MocapRuntimeUnavailable,
    MocapStreamError,
    MotiveStreamConfig,
    MotiveStreamSource,
    RigidBodyState,
    decode_mocap_frame,
    encode_mocap_frame,
    require_mocap_frame,
)
from .pose_envelope import (
    PARTICIPANT_POSE_MESSAGE,
    ParticipantPoseAssembler,
    ParticipantPoseProducer,
    ParticipantSample,
    TickContext,
    build_participant_pose,
    hand_target,
    validate_participant_pose,
)
from .scripted import ScriptedSource, ScriptedTrajectory

__all__ = [
    "MOCAP_FRAME_MESSAGE",
    "PARTICIPANT_POSE_MESSAGE",
    "MocapFrame",
    "MocapRuntimeUnavailable",
    "MocapStreamError",
    "MotiveStreamConfig",
    "MotiveStreamSource",
    "ParticipantPoseAssembler",
    "ParticipantPoseProducer",
    "ParticipantSample",
    "ReplaySource",
    "RigidBodyState",
    "ScriptedSource",
    "ScriptedTrajectory",
    "TickContext",
    "build_participant_pose",
    "decode_mocap_frame",
    "encode_mocap_frame",
    "hand_target",
    "require_mocap_frame",
    "validate_participant_pose",
]


def __getattr__(name: str):
    """Load the canonical replay source lazily to keep the contract import acyclic."""
    if name == "ReplaySource":
        from .replay import ReplaySource

        return ReplaySource
    raise AttributeError(name)
