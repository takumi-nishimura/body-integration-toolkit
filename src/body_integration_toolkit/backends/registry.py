"""Resolve a backend kind such as ``sim/mujoco`` into a configured BodyBackend."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from ..bodies.assets import BodyAssets
from ..bodies.configuration import Body, load_body
from ..bodies.head_camera import HeadCameraRig
from ..contracts import Arm, CameraMount
from .base import BodyBackend
from .mock import MockBackend

if TYPE_CHECKING:
    from .real.xarm import SdkFactory

BACKEND_KINDS = ("sim/mujoco", "real/xarm", "mock")
BACKEND_ALIASES = {"mujoco": "sim/mujoco", "xarm": "real/xarm"}


class BodyLike(Protocol):
    """The static body fields a backend needs, independent of their owner module."""

    @property
    def id(self) -> str: ...
    @property
    def root_frame(self) -> str: ...
    @property
    def arms(self) -> tuple[Arm, ...]: ...
    @property
    def camera_mounts(self) -> tuple[CameraMount, ...]: ...
    @property
    def model_ids(self) -> dict[str, str]: ...
    @property
    def models(self) -> dict[str, dict]: ...
    @property
    def frame_model(self) -> str | None: ...
    @property
    def safety(self) -> Any: ...
    @property
    def head_camera(self) -> Any: ...


class ExperimentLike(Protocol):
    """An experiment that selects a body and may override its head camera."""

    @property
    def body(self) -> Any: ...
    @property
    def head_camera(self) -> Any: ...


def canonical_backend_kind(kind: str) -> str:
    """Map compatibility spellings such as ``mujoco`` to the canonical kind."""
    resolved = BACKEND_ALIASES.get(kind, kind)
    if resolved not in BACKEND_KINDS:
        raise ValueError(
            f"Unknown backend kind {kind!r}; expected one of {list(BACKEND_KINDS)}"
        )
    return resolved


def canonical_head_rig(rig: Any) -> HeadCameraRig | None:
    """Rebuild an equivalent head rig as the canonical ``bodies`` type."""
    if rig is None or isinstance(rig, HeadCameraRig):
        return rig
    return HeadCameraRig(
        **{field.name: getattr(rig, field.name) for field in fields(HeadCameraRig)}
    )


def canonical_body(body: BodyLike) -> Body:
    """Rebuild a transitional body object as the canonical ``bodies`` type."""
    if isinstance(body, Body):
        return body
    return Body(
        id=body.id,
        root_frame=body.root_frame,
        arms=tuple(body.arms),
        model_ids=dict(body.model_ids),
        models=body.models,
        head_camera=canonical_head_rig(body.head_camera),
        camera_mounts=tuple(body.camera_mounts),
        frame_model=body.frame_model,
        safety=getattr(body, "safety", None),
    )


def resolve_body_selection(
    experiment_or_body: ExperimentLike | BodyLike | Path | str,
) -> tuple[Body, HeadCameraRig | None]:
    """Return the canonical body and its effective head camera."""
    if isinstance(experiment_or_body, str | Path):
        body = load_body(Path(experiment_or_body))
        return body, body.head_camera
    if hasattr(experiment_or_body, "arms"):
        body = canonical_body(cast(BodyLike, experiment_or_body))
        return body, body.head_camera
    if hasattr(experiment_or_body, "body"):
        experiment = cast(ExperimentLike, experiment_or_body)
        return (
            canonical_body(cast(BodyLike, experiment.body)),
            canonical_head_rig(experiment.head_camera),
        )
    raise TypeError("Expected an experiment, a body, or a body YAML path")


def _validate_mujoco_body(body: BodyLike) -> None:
    if set(body.model_ids.values()) != {"xarm7"}:
        raise ValueError("The MuJoCo backend expects xArm7 manipulators")
    model = body.models["xarm7"]
    if model["joint_names"] != [f"joint{i}" for i in range(1, 8)]:
        raise ValueError("The xArm7 joint order must be joint1 through joint7")
    if (model["base_frame"], model["tcp_frame"]) != ("link_base", "attachment_site"):
        raise ValueError("The xArm7 frame mapping must match the loaded model")
    for part in body.camera_mounts:
        if part.model_ref != "lite6":
            raise ValueError(f"Unsupported camera mount model: {part.model_ref}")
        neck = body.models[part.model_ref]
        if neck["joint_names"] != [f"joint{i}" for i in range(1, 7)]:
            raise ValueError("The Lite 6 joint order must be joint1 through joint6")
        if (neck["base_frame"], neck["tcp_frame"]) != ("link_base", "attachment_site"):
            raise ValueError("The Lite 6 frame mapping must match the loaded model")


def open_backend(
    experiment_or_body: ExperimentLike | BodyLike | Path | str,
    backend_kind: str,
    models_dir: Path | BodyAssets,
    *,
    clock_id: str = "simulation_tick",
    clock_epoch: int = 0,
    options: Mapping[str, Any] | None = None,
    sdk_factory: SdkFactory | None = None,
) -> BodyBackend:
    """Open one backend without connecting it; ``connect`` stays explicit.

    ``options`` carries backend-specific settings. ``real/xarm`` reads arm
    connection settings and the optional ``collision_guard`` mapping; other
    kinds accept no options.
    """
    kind = canonical_backend_kind(backend_kind)
    body, head_rig = resolve_body_selection(experiment_or_body)
    if options and kind != "real/xarm":
        raise ValueError(f"Backend {kind!r} accepts no options")
    if kind == "mock":
        return MockBackend(body.arms, clock_id=clock_id, clock_epoch=clock_epoch)
    if kind == "real/xarm":
        from .real.xarm import (
            XArmHardwareBackend,
            xarm_collision_guard_from_options,
            xarm_configs_from_options,
        )

        return XArmHardwareBackend(
            body.arms,
            xarm_configs_from_options(options),
            sdk_factory=sdk_factory,
            asset_dir=models_dir,
            head_rig=head_rig,
            camera_mounts=body.camera_mounts,
            frame_model=body.frame_model,
            collision_guard=xarm_collision_guard_from_options(options),
            **(
                {"batch_safety_config": getattr(body, "safety")}
                if getattr(body, "safety", None) is not None
                else {}
            ),
        )
    _validate_mujoco_body(body)
    from .sim.mujoco import MujocoBackend

    return MujocoBackend(
        body.arms,
        models_dir,
        head_rig=head_rig,
        camera_mounts=body.camera_mounts,
        frame_model=body.frame_model,
        torso_frame=body.root_frame,
        clock_id=clock_id,
        clock_epoch=clock_epoch,
        **(
            {"batch_safety_config": getattr(body, "safety")}
            if getattr(body, "safety", None) is not None
            else {}
        ),
    )
