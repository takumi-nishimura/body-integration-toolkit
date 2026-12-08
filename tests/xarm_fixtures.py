"""xArm7 body construction helpers shared by MuJoCo tests."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from math import sqrt
from pathlib import Path
from typing import TYPE_CHECKING

from body_integration_toolkit.body_safety import AxisAlignedBounds, XArmSafetyConfig
from body_integration_toolkit.contracts import Arm, Pose

if TYPE_CHECKING:
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend

ROOT = Path(__file__).resolve().parents[1]
XARM7_ASSETS = ROOT / "models" / "xarm7"
XARM7_GRIPPER = "ufactory_xarm_gripper"


def xarm7_arm(name: str, side: int, *, gripper: str | None = None) -> Arm:
    """Build one shoulder-mounted test arm from explicit test geometry."""
    return Arm(
        name,
        Pose((0.0, side * 0.148, 1.243), (-side / sqrt(2), 0.0, 0.0, 1 / sqrt(2))),
        (side * 0.3, 0.7, 0.0, 1.2, 0.0, 1.2, 0.0),
        gripper=gripper,
    )


def dual_xarm7_arms(*, gripper: str | None = None) -> tuple[Arm, Arm]:
    """Build the two-arm test body without reading production configuration."""
    return (
        xarm7_arm("left_arm", 1, gripper=gripper),
        xarm7_arm("right_arm", -1, gripper=gripper),
    )


def dual_xarm7_safety() -> XArmSafetyConfig:
    """Return the shipped dual body's validated safety configuration."""
    from body_integration_toolkit.bodies.configuration import load_body

    safety = load_body(ROOT / "configs" / "bodies" / "dual_xarm7.yaml").safety
    assert safety is not None
    return safety


def xarm7_test_safety(*arm_ids: str) -> XArmSafetyConfig:
    """Build validated safety settings for synthetic single-arm test bodies.

    The wide TCP box only bypasses the cheap filter so tests reach the deeper
    collision/IK contract; all sweep margins and budgets remain the shipped values.
    """
    reference = dual_xarm7_safety()
    bounds = {
        arm_id: AxisAlignedBounds((-0.2, -0.7, -0.5), (0.9, 0.7, 1.6))
        for arm_id in arm_ids
    }
    return XArmSafetyConfig(
        bounds,
        collision_margin_m=reference.collision_margin_m,
        initial_sweep_substeps=reference.initial_sweep_substeps,
        max_sweep_substeps=reference.max_sweep_substeps,
        max_configuration_checks=reference.max_configuration_checks,
        max_distance_queries=reference.max_distance_queries,
        gripper_motion_model=reference.gripper_motion_model,
    )


def checked_single_target_batch_inspector(mirror, targets, safety_config):
    """Adapt the existing checked single-target geometry for legacy unit tests.

    This is a test seam, not production batch geometry. Multi-target batches are
    rejected because independently inspected targets do not establish a common
    predicted body configuration.
    """
    if len(targets) != 1:
        raise ValueError("the single-target test inspector cannot prepare a batch")
    from body_integration_toolkit.backends.xarm_model import inspect_xarm_target

    arm_id, target = next(iter(targets.items()))
    if hasattr(mirror, "inspect_target"):
        inspection = mirror.inspect_target(arm_id, target)
    else:
        inspection = inspect_xarm_target(
            mirror.model,
            mirror.data,
            mirror.scratch,
            mirror.arms[arm_id],
            mirror.grippers.get(arm_id),
            target,
        )
    return {
        "status": inspection.outcome,
        "reason": "" if inspection.outcome == "clear" else inspection.outcome,
        "evidence": {"test_adapter": "checked_single_target"},
        "arms": {
            arm_id: {
                "joint_positions": inspection.joint_positions,
                "reason": "" if inspection.outcome == "clear" else inspection.outcome,
                "evidence": inspection.evidence(),
            }
        },
    }


@contextmanager
def prepared_mujoco_backend(
    arms: Sequence[Arm],
    assets: Path = XARM7_ASSETS,
    *,
    batch_safety_config: XArmSafetyConfig,
) -> Generator[MujocoBackend, None, None]:
    """Connect, prepare and enable a backend, then close it on every exit."""
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend

    sim = MujocoBackend(arms, assets, batch_safety_config=batch_safety_config)
    sim.connect()
    sim.prepare()
    sim.enable()
    try:
        yield sim
    finally:
        sim.close()
