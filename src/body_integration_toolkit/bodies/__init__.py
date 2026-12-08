"""Static body definitions: configuration, frame trees, hands and asset closures.

This package describes what a body is. It never imports a runtime backend,
MuJoCo or the dora workflow, so the same body can be driven by any backend.
"""

from ..contracts import Arm, CameraMount, Pose
from .assets import (
    BodyAssets,
    XmlAsset,
    ensure_body_assets,
    resolve_body_assets,
    resolve_configured_body_assets,
)
from .configuration import (
    Body,
    BodyConfiguration,
    expand_body_config,
    load_body,
    load_body_config,
    read_body,
    read_yaml,
    resolve_body,
)
from .frames import (
    FrameContext,
    FrameError,
    FrameStore,
    PoseTransform,
    SourceEpochMapping,
    Transform,
    context_revision,
    store_from_config,
    transform_between,
    transform_pose,
)
from .hand import (
    XARM_GRIPPER_MODEL,
    HandCommand,
    HandSendResult,
    HandState,
    approximate_xarm_hand_state,
    joint_input,
    trigger_input,
    xarm_ctrl_for_opening,
)
from .head_camera import OVERVIEW_GROUP, HeadCameraRig

__all__ = [
    "OVERVIEW_GROUP",
    "XARM_GRIPPER_MODEL",
    "Arm",
    "Body",
    "BodyAssets",
    "BodyConfiguration",
    "CameraMount",
    "FrameContext",
    "FrameError",
    "FrameStore",
    "HandCommand",
    "HandSendResult",
    "HandState",
    "HeadCameraRig",
    "Pose",
    "PoseTransform",
    "SourceEpochMapping",
    "Transform",
    "XmlAsset",
    "approximate_xarm_hand_state",
    "context_revision",
    "ensure_body_assets",
    "expand_body_config",
    "joint_input",
    "load_body",
    "load_body_config",
    "read_body",
    "read_yaml",
    "resolve_body",
    "resolve_body_assets",
    "resolve_configured_body_assets",
    "store_from_config",
    "transform_between",
    "transform_pose",
    "trigger_input",
    "xarm_ctrl_for_opening",
]
