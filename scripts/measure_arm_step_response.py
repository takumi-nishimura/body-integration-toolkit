"""Measure a checked xArm TCP step in Cartesian and joint coordinates.

Run with uv run --frozen --no-sync python scripts/measure_arm_step_response.py.
Use --sensitivity to replay the pinned Menagerie model and one-factor probes.
Each line is one independent trial. Null settling time means right-censored.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any, cast

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body_integration_toolkit.backends.xarm_model import XARM_STEP_NS
from body_integration_toolkit.backends.xarm_geometry import _collision_geom
from body_integration_toolkit.backends.xarm_ik import solve_xarm_tcp_ik
from body_integration_toolkit.contracts import Pose
from tests.xarm_fixtures import (
    XARM7_ASSETS,
    XARM7_GRIPPER,
    dual_xarm7_arms,
    dual_xarm7_safety,
    prepared_mujoco_backend,
)

mj = cast(Any, mujoco)
DT_MS = XARM_STEP_NS / 1e6


def summarize(path, target):
    """Use the last excursion to measure settling, including coupled-axis error."""
    delta = target - path[0]
    length = np.linalg.norm(delta)
    if length < 1e-9:
        # A roll about the flange has no TCP translation.
        return {"max_hold_error": float(np.linalg.norm(path - target, axis=1).max())}
    error = np.linalg.norm(path - target, axis=1)
    progress = (path - path[0]) @ delta / (length * length)
    segment = path[0] + np.clip(progress, 0, 1)[:, None] * delta
    settling = {}
    for percent in (50, 90, 99):
        outside = np.flatnonzero(error > length * (1 - percent / 100))
        first = outside[-1] + 1 if outside.size else 0
        settling[f"t{percent}_ms"] = float(first * DT_MS) if first < len(path) else None
    tail = path[-round(250 / DT_MS) - 1 :]
    return {
        **settling,
        "overshoot_pct": float(max(0.0, progress.max() - 1) * 100),
        "error_at_20ms": float(error[round(20 / DT_MS)]),
        "terminal_error": float(error[-1]),
        "last_250ms_motion": float(np.linalg.norm(tail - tail[0], axis=1).max()),
        "max_segment_distance": float(np.linalg.norm(path - segment, axis=1).max()),
    }


def upstream_probe(sim, variant):
    """Restore original parameters from the pinned MJCF before each perturbation."""
    original = mj.MjModel.from_xml_path(str(XARM7_ASSETS / "xarm7_nohand.xml"))
    model = sim.model
    for arm in sim._arms.values():
        ids, dofs = arm.actuators, arm.dofs
        model.actuator_gainprm[ids] = original.actuator_gainprm
        model.actuator_biasprm[ids] = original.actuator_biasprm
        model.dof_damping[dofs] = original.dof_damping
        model.dof_frictionloss[dofs] = original.dof_frictionloss
        model.dof_armature[dofs] = original.dof_armature
        if variant == "kv_half":
            model.actuator_biasprm[ids, 2] *= 0.5
        elif variant == "no_joint_damping":
            model.dof_damping[dofs] = 0
        elif variant == "no_dry_friction":
            model.dof_frictionloss[dofs] = 0
        elif variant == "no_armature":
            model.dof_armature[dofs] = 0
    mj.mj_setConst(model, sim._ik)
    mj.mj_forward(model, sim.data)
    for arm in sim._arms.values():
        ctrl = sim._hold_controls(arm, sim.data)
        assert ctrl is not None
        sim.data.ctrl[arm.actuators] = ctrl


def joint_step(sim, arm_id, joint, step_mm, angle_rad, fk):
    """Apply an isolated simulated hinge step, using the true geometric lever."""
    arm = sim._arms[arm_id]
    d = sim.data
    j = sim.model.joint(f"{arm_id}/joint{joint}").id
    lever = d.site_xpos[arm.tcp] - d.xanchor[j]
    radius = np.linalg.norm(np.cross(lever, d.xaxis[j]))
    reference = "tcp"
    if radius < 1e-8:
        reference = "left_finger_pad_2"
        pad = sim.model.geom(f"{arm_id}/gripper/left_finger_pad_2").id
        radius = np.linalg.norm(np.cross(d.geom_xpos[pad] - d.xanchor[j], d.xaxis[j]))
    if angle_rad is None:
        chord = step_mm / (2000 * radius)
        if abs(chord) > 1:
            raise ValueError("Step exceeds the reference point's orbit diameter")
        angle_rad = 2 * np.arcsin(chord)
    goal = d.qpos[arm.qpos].copy()
    goal[joint - 1] += angle_rad
    if not np.all((goal >= arm.limits[:, 0]) & (goal <= arm.limits[:, 1])):
        raise ValueError("Joint step exceeds range")
    controls = sim._controls_for_joints({arm_id: goal})
    if controls is None:
        raise ValueError("Joint step exceeds gravity compensation limits")
    sim.data.ctrl[arm.actuators] = controls[arm_id]
    fk.qpos[:] = d.qpos
    fk.qpos[arm.qpos] = goal
    mj.mj_kinematics(sim.model, fk)
    return (
        goal,
        fk.site_xpos[arm.tcp].copy(),
        {
            "joint": joint,
            "angle_rad": float(angle_rad),
            "chord_reference": reference,
            "reference_chord_mm": float(2000 * radius * np.sin(angle_rad / 2)),
        },
    )


def measure(
    arm_id,
    axis,
    step_mm,
    variant="shipped",
    duration_ms=4000,
    joint=None,
    angle_rad=None,
):
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER), batch_safety_config=dual_xarm7_safety()
    ) as sim:
        if variant != "shipped":
            upstream_probe(sim, variant)
        sim.advance(100_000_000)
        arm = sim._arms[arm_id]
        model, d = sim.model, sim.data
        fk = mj.MjData(model)
        if joint is None:
            initial = sim.observe()[arm_id].pose
            offset = np.eye(3)["xyz".index(axis)] * step_mm / 1000
            target = Pose(tuple(initial.position + offset), initial.quaternion_xyzw)
            if not solve_xarm_tcp_ik(model, d, fk, arm, target):
                raise RuntimeError("IK did not converge")
            goal = fk.qpos[arm.qpos].copy()
            sent = sim.send(arm_id, target)
            if sent.accepted_target is None:
                raise RuntimeError(f"Step rejected: {sent.reason}")
            xyz = np.asarray(target.position)
            command = {"axis": axis, "step_mm": step_mm}
        else:
            goal, xyz, command = joint_step(sim, arm_id, joint, step_mm, angle_rad, fk)
        n = 1 + round(duration_ms / DT_MS)
        q, tcp, speed, utilization = (np.empty((n, size)) for size in (7, 3, 7, 7))
        geom_ids = [
            g
            for g, body in enumerate(model.geom_bodyid)
            if model.body(body).name.startswith(arm_id + "/")
            and _collision_geom(model, g)
        ]
        aabb = model.geom_aabb[geom_ids]
        corners = aabb[:, None, :3] + aabb[:, None, 3:] * np.array(
            list(product((-1, 1), repeat=3))
        )
        q0 = d.qpos[arm.qpos].copy()
        dq = goal - q0
        if dq @ dq <= 1e-20:
            raise ValueError(
                "No measurable joint step; the TCP command may be inside IK tolerance"
            )
        worst_surface = 0.0
        lo, hi = model.actuator_forcerange[arm.actuators].T
        mj.mj_forward(model, d)
        for i in range(n):
            if i:
                sim.advance(XARM_STEP_NS)
            if d.ncon or np.any(d.warning.number):
                raise RuntimeError("Contact or MuJoCo warning during free-space step")
            q[i], tcp[i] = d.qpos[arm.qpos], d.site_xpos[arm.tcp]
            # At one common joint progress, compare material points on every
            # collision geom. For a rigid transform the corner maximum bounds
            # the entire local AABB. Keep the observed finger angles in both poses.
            phase = np.clip((q[i] - q0) @ dq / (dq @ dq), 0, 1)
            fk.qpos[:] = d.qpos
            fk.qpos[arm.qpos] = q0 + phase * dq
            mj.mj_kinematics(model, fk)
            translation = d.geom_xpos[geom_ids] - fk.geom_xpos[geom_ids]
            rotation = (d.geom_xmat[geom_ids] - fk.geom_xmat[geom_ids]).reshape(
                -1, 3, 3
            )
            displacement = translation[:, None, :] + corners @ rotation.transpose(
                0, 2, 1
            )
            worst_surface = max(
                worst_surface, float(np.linalg.norm(displacement, axis=2).max())
            )
            speed[i] = abs(d.qvel[arm.dofs])
            force = d.actuator_force[arm.actuators]
            utilization[i] = np.where(force < 0, force / lo, force / hi)
        at_limit = np.flatnonzero(np.any(utilization >= 1 - 1e-10, axis=1))
        return {
            "arm": arm_id,
            **command,
            "variant": variant,
            "sample_ms": DT_MS,
            "duration_ms": duration_ms,
            "tcp_mm": summarize(tcp * 1000, xyz * 1000),
            "joint_rad": summarize(q, goal),
            "max_collision_aabb_offset_from_joint_interpolation_mm": 1000
            * worst_surface,
            "peak_speed_rad_s_per_joint": speed.max(axis=0).tolist(),
            "peak_effort_fraction": float(np.max(utilization)),
            "samples_at_effort_limit": len(at_limit),
            "last_saturated_sample_ms": float(at_limit[-1] * DT_MS)
            if at_limit.size
            else None,
            "samples": n,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument(
        "--arms", nargs="+", choices=("left_arm", "right_arm"), default=["left_arm"]
    )
    parser.add_argument("--axes", nargs="+", choices=tuple("xyz"), default=["x"])
    parser.add_argument("--steps-mm", nargs="+", type=float, default=[2.0, 10.0])
    parser.add_argument(
        "--joints",
        nargs="+",
        type=int,
        choices=range(1, 8),
        help="Direct simulated hinge steps, one joint per trial; sizes are TCP chords (pad chord for joint 7).",
    )
    parser.add_argument(
        "--angles-rad",
        nargs="+",
        type=float,
        help="With --joints, override chord sizes with explicit angular steps for speed/effort stress.",
    )
    args = parser.parse_args()
    if args.angles_rad and (
        not args.joints or any(not np.isfinite(v) or not v for v in args.angles_rad)
    ):
        parser.error("--angles-rad requires --joints and finite nonzero angles")
    if any(not np.isfinite(step) or step == 0 for step in args.steps_mm):
        parser.error("Use finite nonzero steps")
    variants = ["shipped"]
    if args.sensitivity:
        variants += [
            "upstream",
            "kv_half",
            "no_joint_damping",
            "no_dry_friction",
            "no_armature",
        ]
    for arm in args.arms:
        if args.joints:
            for joint in args.joints:
                for value in args.angles_rad or args.steps_mm:
                    for variant in variants:
                        row = measure(
                            arm,
                            None,
                            value,
                            variant,
                            joint=joint,
                            angle_rad=value if args.angles_rad else None,
                        )
                        print(json.dumps(row, allow_nan=False), flush=True)
            continue
        for axis in args.axes:
            for step in args.steps_mm:
                for variant in variants:
                    print(
                        json.dumps(measure(arm, axis, step, variant), allow_nan=False),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
