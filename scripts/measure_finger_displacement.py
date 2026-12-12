"""Measure free-space finger motion after a snapshot in the dual xArm simulator.

Run with uv run --frozen --no-sync python scripts/measure_finger_displacement.py.
All actuator writes use the prepared backend's normal command checks.
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from body_integration_toolkit.backends.xarm_geometry import _collision_geom, _geom_name
from body_integration_toolkit.backends.xarm_model import (
    XARM_GRIPPER_DRIVER_TRAVEL_RAD,
    XARM_STEP_NS,
)
from body_integration_toolkit.bodies.hand import trigger_input  # noqa: E402
from body_integration_toolkit.contracts import ArmCommand, Pose  # noqa: E402
from tests.xarm_fixtures import (  # noqa: E402
    XARM7_GRIPPER,
    dual_xarm7_arms,
    dual_xarm7_safety,
    prepared_mujoco_backend,
)

ARMS = ("left_arm", "right_arm")
OPENINGS = (1.0, 0.5, 0.02)
CONDITIONS = ("static", "linear_slow", "linear_full", "sweep", "stop", "hand_step")
CONTROL_NS = 10_000_000
SUBSTEPS = CONTROL_NS // XARM_STEP_NS
TICKS = 500
REPEATS = 4
WARMUP_S = 65
QUIET_ARM_RAD_S = 1e-4
QUIET_HAND_RAD_S = 1e-6
QUIET_TAIL_STEPS = 250_000_000 // XARM_STEP_NS
STATIC_LIMIT_MM = 0.001
KINDS = ("driver", "finger", "inner_knuckle")
SIDES = ("left", "right")


def stats(values):
    p50, p99 = np.percentile(values, (50, 99))
    return {"p50": float(p50), "p99": float(p99), "max": float(np.max(values))}


class Probe:
    def __init__(self, model):
        signs = np.array(list(product((-1, 1), repeat=3)))
        ids, roots = [], []
        self.names = []
        for arm in ARMS:
            prefix = f"{arm}/gripper/"
            root = model.body(prefix + "xarm_gripper_base_link").id
            for geom, body in enumerate(model.geom_bodyid):
                if (
                    body != root
                    and model.body(body).name.startswith(prefix)
                    and _collision_geom(model, geom)
                ):
                    ids.append(geom)
                    roots.append(root)
                    self.names.append(_geom_name(model, geom))
        self.ids = np.array(ids)
        self.roots = np.array(roots)
        aabb = model.geom_aabb[self.ids]
        self.local = aabb[:, None, :3] + signs * aabb[:, None, 3:]
        joints = np.array(
            [
                [
                    [model.joint(f"{arm}/gripper/{s}_{k}_joint").id for k in KINDS]
                    for s in SIDES
                ]
                for arm in ARMS
            ]
        )
        self.qpos = model.jnt_qposadr[joints]
        self.hand_dofs = model.jnt_dofadr[joints]
        self.arm_dofs = [
            model.joint(f"{arm}/joint{i}").dofadr.item()
            for arm in ARMS
            for i in range(1, 8)
        ]
        self.tcp = [model.site(f"{arm}/attachment_site").id for arm in ARMS]

    def points_mm(self, data):
        rot = data.geom_xmat[self.ids].reshape(-1, 3, 3)
        base_rot = data.xmat[self.roots].reshape(-1, 3, 3)
        delta = data.geom_xpos[self.ids] - data.xpos[self.roots]
        return ((self.local @ rot.swapaxes(1, 2) + delta[:, None]) @ base_rot) * 1000


def set_hands(sim, opening):
    for arm in ARMS:
        result = sim.send_hand(arm, trigger_input(opening))
        if result.accepted_command is None:
            raise RuntimeError(f"Hand command rejected: {arm}: {result.reason}")


def move(sim, origins, offset):
    commands = [
        ArmCommand(
            arm,
            Pose(tuple(np.asarray(p.position) + offset), p.quaternion_xyzw),
        )
        for arm, p in origins.items()
    ]
    batch = sim.send_batch(commands)
    if any(r.outcome != "accepted" for r in batch.results):
        raise RuntimeError(f"Arm command rejected: {batch.reason}, {batch.results}")


def offsets(condition, sign):
    """Return commanded offsets on a 100 Hz clock relative to the initial TCP."""
    if condition in ("static", "hand_step"):
        return np.empty((0, 3))
    if condition == "stop":
        directions = np.tile([1.0, 0, 0], (100, 1))
    elif condition == "sweep":
        # Two oblique sweeps with immediate reversals, followed by a hold.
        axes = np.array([[1, 1, 0], [-1, -1, 0], [0, 1, 1], [0, -1, -1]])
        directions = np.repeat(np.tile(axes, (2, 1)), 25, axis=0) / np.sqrt(2)
    else:
        directions = np.repeat([[1, 0, 0], [-1, 0, 0]], 100, axis=0)
    speed = 0.02 if condition == "linear_slow" else 0.10
    return np.cumsum(directions, axis=0) * speed * CONTROL_NS * 1e-9 * sign


def snapshot_maxima(points):
    """Follow the same first 500 control snapshots through the entire hold."""
    result = np.empty((TICKS, points.shape[1]))
    last = TICKS * SUBSTEPS
    for tick in range(TICKS):
        start = tick * SUBSTEPS
        delta = points[start : last + 1] - points[start]
        squared = np.einsum("tgpc,tgpc->tgp", delta, delta)
        result[tick] = np.sqrt(squared.max(axis=(0, 2)))
    # For a long settling tail, each block's coordinate extrema enclose every
    # sample of each material point. Only skip blocks unable to raise a maximum.
    refs = points[:last:SUBSTEPS]
    for end in range(len(points), last + 1, -250):
        block = points[max(end - 250, last + 1) : end]
        far = np.maximum(abs(block.min(axis=0) - refs), abs(block.max(axis=0) - refs))
        upper = np.linalg.norm(far, axis=-1).max(axis=-1)
        for tick in np.flatnonzero(np.any(upper >= result, axis=1)):
            delta = block - refs[tick]
            exact = np.sqrt(np.einsum("tgpc,tgpc->tgp", delta, delta).max(axis=(0, 2)))
            result[tick] = np.maximum(result[tick], exact)
    return result


def joint_errors(angles, opening):
    # The compiled ideal branch gives all six hinge coordinates the same sign.
    driver = angles[..., 0]
    target = (1 - opening) * XARM_GRIPPER_DRIVER_TRAVEL_RAD
    errors = {}
    for i, arm in enumerate(ARMS):
        errors[f"{arm}/driver_left_minus_right"] = driver[:, i, 0] - driver[:, i, 1]
        for j, side in enumerate(SIDES):
            q = driver[:, i, j]
            errors[f"{arm}/{side}_driver_minus_target"] = q - target
            for k in (1, 2):
                errors[f"{arm}/{side}_{KINDS[k]}_minus_driver"] = angles[:, i, j, k] - q
    return errors


def episode(sim, probe, condition, opening, repeat):
    start_opening = opening
    if condition == "hand_step":
        start_opening = (
            1.0 if opening == 0.02 or (opening == 0.5 and repeat % 2 == 0) else 0.02
        )
    if repeat == 0 or condition == "hand_step":
        set_hands(sim, start_opening)
        sim.advance(WARMUP_S * 10**9)
    origins = {a: state.pose for a, state in sim.observe().items()}
    path = offsets(condition, (-1) ** repeat)
    if condition == "stop":
        # Baseline at issuance of the final ramp target, before the stopping tail.
        for offset in path[:-1]:
            move(sim, origins, offset)
            sim.advance(CONTROL_NS)
        move(sim, origins, path[-1])
    elif condition == "hand_step":
        set_hands(sim, opening)

    observed_ticks = TICKS * (10 if condition == "hand_step" else 1)
    count = observed_ticks * SUBSTEPS + 1
    points = np.empty((count, len(probe.ids), 8, 3))
    angles = np.empty((count, len(ARMS), len(SIDES), len(KINDS)))
    tcp = np.empty((count, len(ARMS), 3))
    velocities = np.empty((count, 2))
    for step in range(count):
        d = sim.data
        if d.ncon:
            raise RuntimeError(f"Contact in free-space trial at {d.time:g} s")
        points[step] = probe.points_mm(d)
        angles[step] = d.qpos[probe.qpos]
        tcp[step] = d.site_xpos[probe.tcp]
        velocities[step] = (
            np.max(abs(d.qvel[probe.arm_dofs])),
            np.max(abs(d.qvel[probe.hand_dofs])),
        )
        if step == count - 1:
            break
        tick, sub = divmod(step, SUBSTEPS)
        if condition != "stop" and sub == 0 and tick < len(path):
            move(sim, origins, path[tick])
        sim.advance(XARM_STEP_NS)

    tail_max = velocities[-(QUIET_TAIL_STEPS + 1) :].max(axis=0)
    if not np.all(tail_max <= [QUIET_ARM_RAD_S, QUIET_HAND_RAD_S]):
        raise RuntimeError(f"Unsettled tail: {condition}, {opening}, {tail_max}")
    window = snapshot_maxima(points)
    if condition == "static" and window.max() > STATIC_LIMIT_MM:
        raise RuntimeError(f"Static displacement {window.max():g} mm")
    dt = XARM_STEP_NS * 1e-9
    vel = np.diff(tcp, axis=0) / dt
    meta = {
        "repeat": repeat + 1,
        "observed_s": observed_ticks * CONTROL_NS / 1e9,
        "initial_opening_command": start_opening,
        "path_sign": (-1) ** repeat,
        "arm_commands_including_runup": len(path),
        "max_tcp_speed_m_s_per_arm": np.linalg.norm(vel, axis=-1).max(axis=0).tolist(),
        "max_tcp_accel_m_s2_per_arm": (
            np.linalg.norm(np.diff(vel, axis=0), axis=-1).max(axis=0) / dt
        ).tolist(),
        "final_250ms_max_arm_hand_speed_rad_s": tail_max.tolist(),
    }
    if len(path):
        target = np.array([origins[a].position for a in ARMS]) + path[-1]
        error = np.linalg.norm(tcp - target, axis=-1).max(axis=1)
        meta["final_tcp_target_error_mm"] = float(1000 * error[-1])
        if error[-1] > 0.001:
            raise RuntimeError(f"Did not reach final target: {error[-1]:g} m")
        if condition == "stop":
            arrival = int(np.flatnonzero(error < 0.001)[0])
            meta["both_tcp_within_1mm_s"] = arrival * dt
            first_snapshot = (arrival + SUBSTEPS - 1) // SUBSTEPS
            meta["post_arrival_snapshot_max_mm_by_geom"] = dict(
                zip(
                    probe.names,
                    window[first_snapshot:].max(axis=0).tolist(),
                    strict=True,
                )
            )
    if condition == "hand_step":
        late = points[TICKS * SUBSTEPS :]
        # Covers any additional snapshot taken in the extended quieting tail.
        tail_bound = np.linalg.norm(np.ptp(late, axis=0), axis=-1).max(axis=-1)
        meta["after_5s_any_snapshot_displacement_upper_mm_by_geom"] = dict(
            zip(probe.names, tail_bound.tolist(), strict=True)
        )
        if np.any(tail_bound > window.max(axis=0)):
            raise RuntimeError("Later snapshot could exceed the observed early maximum")
        # History relative to the hand-command snapshot, including its zero sample.
        delta = points[::SUBSTEPS] - points[0]
        history = np.linalg.norm(delta, axis=-1).max(axis=-1)
        meta["command_snapshot_mm_at_100hz_by_geom"] = {
            n: series.round(8).tolist()
            for n, series in zip(probe.names, history.T, strict=True)
        }
    return window, joint_errors(angles, opening), meta


def measure(condition, opening):
    windows, records, samples = [], [], []
    with prepared_mujoco_backend(
        dual_xarm7_arms(gripper=XARM7_GRIPPER),
        batch_safety_config=dual_xarm7_safety(),
    ) as sim:
        # Bind each row to the dynamics actually used by its four episodes.
        servos = {}
        for name, arm in sim._arms.items():
            model = sim.model
            servos[name] = {
                "kp": model.actuator_gainprm[arm.actuators, 0].tolist(),
                "kv": (-model.actuator_biasprm[arm.actuators, 2]).tolist(),
                "damping": model.dof_damping[arm.dofs].tolist(),
                "frictionloss": model.dof_frictionloss[arm.dofs].tolist(),
                "armature": model.dof_armature[arm.dofs].tolist(),
                "forcerange": model.actuator_forcerange[arm.actuators].tolist(),
            }
        probe = Probe(sim.model)
        for repeat in range(REPEATS):
            window, errors, meta = episode(sim, probe, condition, opening, repeat)
            windows.append(window)
            samples.append(errors)
            records.append(meta)
    combined = np.concatenate(windows)
    halves = np.split(combined, 2)
    geoms = {
        name: {
            **stats(combined[:, i]),
            "first_half": stats(halves[0][:, i]),
            "second_half": stats(halves[1][:, i]),
        }
        for i, name in enumerate(probe.names)
    }
    joints = {}
    for name in samples[0]:
        series = np.concatenate([s[name] for s in samples])
        joints[name] = {
            **stats(abs(series)),
            "signed_min": float(series.min()),
            "signed_max": float(series.max()),
        }
    return {
        "arm_servos": servos,
        "condition": condition,
        "opening": opening,
        "duration_s": sum(r["observed_s"] for r in records),
        "snapshot_count": len(combined),
        "geometry_mm": geoms,
        "joint_residuals_rad": joints,
        "episodes": records,
    }


def main():
    results = []
    print(
        "condition     opening    max(mm)    p99(mm)    p50(mm)   geom at max",
        flush=True,
    )
    for condition in CONDITIONS:
        for opening in OPENINGS:
            row = measure(condition, opening)
            results.append(row)
            geoms = row["geometry_mm"]
            winner = max(geoms, key=lambda g: geoms[g]["max"])
            s = geoms[winner]
            print(
                f"{condition:12} {opening:6.2f} {s['max']:10.6f} {s['p99']:10.6f} {s['p50']:10.6f}   {winner}",
                flush=True,
            )
    output = {
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "scope": "Prepared dual xArm7 fixture, free space, no grasped object. Nonzero sampled contact count aborts.",
        "geometry": "Eight corresponding compiled geom-local AABB corners in each gripper base frame. Exact box corners for pads, enclosing corners for knuckle meshes.",
        "windows": "Every 10 ms snapshot (0..4.99 s) to the episode end (5 s for held openings, 50 s for hand steps), including every 2 ms physics sample and the final settled hold. Quantiles are over per-snapshot maxima for each geom. For hand steps a separate coordinate-span bound checks all later snapshots.",
        "stop": "For the final 250 ms all arm joints must be at or below 1e-4 rad/s and all hand joints at or below 1e-6 rad/s. The stop trial starts at the final ramp command.",
        "joint_residuals": "Absolute p50, p99, max and signed extremes across all physics samples. Finger and inner knuckle compared to same-side measured driver, plus left-right driver mismatch.",
        "convergence": "First two vs last two episodes per geom. Repeated deterministic paths in both directions, not independent random trials.",
        "control_period_ns": CONTROL_NS,
        "sample_period_ns": XARM_STEP_NS,
        "warmup_s_before_first_episode_and_each_hand_step": WARMUP_S,
        "repeats": REPEATS,
        "arms_in_order": ARMS,
        "static_sanity_limit_mm": STATIC_LIMIT_MM,
        "results": results,
    }
    out = ROOT / "runs" / "finger-displacement.json"
    out.parent.mkdir(exist_ok=True)
    temp = out.with_suffix(".json.tmp")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    temp.replace(out)
    print(out)


if __name__ == "__main__":
    main()
