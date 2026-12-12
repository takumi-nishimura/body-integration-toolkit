"""Closed-loop single-arm tasks in MuJoCo. No hardware or external policy required."""

from __future__ import annotations

import argparse
import json
import subprocess
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import mujoco
import numpy as np

from body_integration_toolkit.backends.mujoco_quaternion import (
    quaternion_xyzw_from_matrix,
)
from body_integration_toolkit.backends.xarm_ik import solve_xarm_tcp_ik
from body_integration_toolkit.backends.xarm_model import (
    XARM_STEP_NS,
    XArmIndices,
    build_xarm_scene,
    pose_wxyz,
)
from body_integration_toolkit.bodies.assets import resolve_body_assets
from body_integration_toolkit.bodies.configuration import load_body
from body_integration_toolkit.bodies.hand import XARM_GRIPPER_MODEL
from body_integration_toolkit.contracts import Pose
from body_integration_toolkit.controllers.weighted_fusion import Sample, WeightedFusion

mj = cast(Any, mujoco)
ROOT = Path(__file__).resolve().parents[1]
PERIOD_NS = 10_000_000
DT = PERIOD_NS / 1e9
TABLE = 0.84
HALF = 0.022
PICK = np.array([0.40, -0.08, TABLE + HALF])
PLACE = np.array([0.45, 0.08, TABLE + HALF])
REACH = np.array([0.46, 0.10, 1.05])


def scene(pick: bool):
    """Keep task contacts separate from the toolkit's hardware and body-only scenes."""
    arm = replace(
        load_body(ROOT / "configs/bodies/upright_xarm7.yaml").arms[0],
        gripper=XARM_GRIPPER_MODEL,
    )
    assets = resolve_body_assets(ROOT / "models", arms=[arm])
    spec = build_xarm_scene([arm], assets, None)
    world = spec.worldbody
    world.add_geom(
        name="table",
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[0.19, 0.26, 0.02],
        pos=[0.43, 0, TABLE - 0.02],
        rgba=[0.33, 0.40, 0.47, 1],
    )
    if pick:
        cube = world.add_body(name="cube", pos=PICK)
        cube.add_freejoint(name="block_free")
        cube.add_geom(
            name="block",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[HALF] * 3,
            mass=0.055,
            rgba=[1, 0.36, 0.06, 1],
        )
        world.add_site(
            name="destination",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.032, 0.032, 0.0005],
            pos=[*PLACE[:2], TABLE + 0.0005],
            rgba=[0.1, 0.86, 0.6, 0.8],
        )
    else:
        world.add_site(
            name="destination",
            size=[0.012, 0, 0],
            pos=REACH,
            rgba=[0.1, 0.86, 0.6, 0.8],
        )
    model = spec.compile()
    data = mj.MjData(model)
    indices = XArmIndices.bind(model, arm.id)
    data.qpos[indices.qpos] = arm.initial_joints
    data.ctrl[indices.actuators] = arm.initial_joints
    mj.mj_forward(model, data)
    return model, data, indices


def clip(v: np.ndarray, limit: float) -> np.ndarray:
    return v * (limit / max(limit, float(np.linalg.norm(v))))


def fast(error: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Proportional position feedback capped at 190 mm/s."""
    return clip(5 * error, 0.19)


def damped(error: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Brake according to measured TCP velocity, capped at 120 mm/s."""
    return clip(3 * error - 0.35 * velocity, 0.12)


def run(task: str = "reach", weight: float = 0.5, on_frame=None) -> list[dict]:
    """Run a fresh simulation and return one transition per 10 ms control step."""
    if task not in ("reach", "pick-place") or not 0 <= weight <= 1:
        raise ValueError("Expected reach or pick-place and a fast weight in [0, 1]")
    pick = task == "pick-place"
    model, data, arm = scene(pick)
    scratch = mj.MjData(model)
    hand = model.actuator("upright_arm/gripper/fingers_actuator").id
    fusion = WeightedFusion(
        max_age_ns=PERIOD_NS,
        max_interval_ns=2 * PERIOD_NS,
        max_rotation_rad=0.1,
        max_step_m=0.004,
    )
    weights = {"fast": weight, "damped": 1 - weight}
    inputs = {name: np.zeros(3) for name in weights}
    trace: list[dict] = []
    block = model.geom("block").id if pick else None

    def position():
        return data.site_xpos[arm.tcp].copy()

    prev = position()

    def move(label: str, goal: np.ndarray, closed: bool = False, minimum: int = 0):
        nonlocal prev
        stable = 0
        for step in range(1, 351):
            tick = len(trace)
            t = tick * PERIOD_NS
            pos = position()
            velocity = (pos - prev) / DT
            prev = pos
            error = goal - pos
            commands = {
                "fast": fast(error, velocity),
                "damped": damped(error, velocity),
            }
            # Independent input paths share the same observation. Tick zero seeds fusion.
            samples = {}
            for name, v in commands.items():
                if tick:
                    inputs[name] += v * DT
                x, y, z = inputs[name]
                samples[name] = Sample(name, 0, tick, t, t, Pose((x, y, z)))
            pose = Pose(
                tuple(pos),
                quaternion_xyzw_from_matrix(data.site_xmat[arm.tcp].reshape(3, 3)),
            )
            decision = fusion.propose(t, samples, weights, pose)
            target = decision.limited_target
            if target is None or decision.command_id is None:
                raise RuntimeError(decision.reason)
            if not solve_xarm_tcp_ik(model, data, scratch, arm, target):
                raise RuntimeError(f"Unreachable target at {label} tick {tick}")
            data.ctrl[arm.actuators] = scratch.qpos[arm.qpos]
            data.ctrl[hand] = 200 if closed else 0
            data.mocap_pos[arm.marker] = target.position
            data.mocap_quat[arm.marker] = pose_wxyz(target)
            if not fusion.acknowledge(decision.command_id, target):
                raise RuntimeError("Fusion command was not acknowledged")
            # Compensate the arm's gravity and Coriolis forces, never the free object.
            data.qfrc_applied[arm.dofs] = data.qfrc_bias[arm.dofs]
            mj.mj_step(model, data, nstep=PERIOD_NS // XARM_STEP_NS)
            mj.mj_forward(model, data)
            after = position()
            row: dict = {
                "tick": tick,
                "time_ns": t,
                "after_time_ns": t + PERIOD_NS,
                "phase": label,
                "goal_m": goal.tolist(),
                "before_m": pos.tolist(),
                "after_m": after.tolist(),
                "target_m": target.position,
                "weights": decision.weights,
                "fast_m_s": commands["fast"].tolist(),
                "damped_m_s": commands["damped"].tolist(),
                "delta_m": decision.delta_position_m,
                "closed": closed,
            }
            if pick:
                row["cube_m"] = data.body("cube").xpos.tolist()
                row["cube_speed_m_s"] = float(
                    np.linalg.norm(data.joint("block_free").qvel[:3])
                )
                row["contacts"] = sorted(
                    {
                        model.geom(int(g)).name
                        for c in data.contact
                        if block in c.geom
                        for g in c.geom
                        if g != block
                    }
                )
            trace.append(row)
            if on_frame is not None:
                on_frame(model, data, row)
            stable = (
                stable + 1
                if np.linalg.norm(after - goal) < 0.002
                and np.linalg.norm(after - pos) / DT < 0.01
                else 0
            )
            if stable >= 15 and step >= minimum:
                return
        raise RuntimeError(f"{label} timed out at {position()}, goal {goal}")

    if not pick:
        move("reach", REACH)
    else:
        above = np.array([0, 0, 0.245])
        grasp = np.array([0, 0, 0.156])
        move("approach", PICK + above)
        move("lower", PICK + grasp)
        move("grasp", PICK + grasp, True, 80)
        move("lift", PICK + above, True)
        move("transfer", PLACE + above, True)
        move("place", PLACE + grasp, True)
        move("release", PLACE + grasp, False, 80)
        move("retreat", PLACE + above)
    return trace


def summarize(trace: list[dict]) -> dict:
    """Require sustained goal occupancy, and a real carry and release for the block."""
    last = trace[-1]
    pick = "cube_m" in last
    error = float(
        np.linalg.norm(
            np.array(last["cube_m" if pick else "after_m"]) - (PLACE if pick else REACH)
        )
    )
    result = {
        "task": "pick-place" if pick else "reach",
        "weights": last["weights"],
        "ticks": len(trace),
        "duration_s": len(trace) * PERIOD_NS / 1e9,
        "error_mm": error * 1000,
    }
    if not pick:
        settled = len(trace) >= 15 and all(
            np.linalg.norm(np.array(r["after_m"]) - REACH) < 0.002
            and np.linalg.norm(np.subtract(r["after_m"], r["before_m"])) / DT < 0.01
            for r in trace[-15:]
        )
        return dict(result, success=bool(settled))
    transfer = [r for r in trace if r["phase"] == "transfer"]
    carried = bool(transfer) and all(
        r["cube_m"][2] > PICK[2] + 0.05
        and all(
            any(f"/{side}_finger_pad_" in name for name in r["contacts"])
            for side in ("left", "right")
        )
        for r in transfer
    )
    released = len(trace) >= 15 and all(
        r["phase"] == "retreat"
        and not r["closed"]
        and r["contacts"] == ["table"]
        and r["cube_speed_m_s"] < 0.01
        and np.linalg.norm(np.array(r["cube_m"]) - PLACE) < 0.01
        for r in trace[-15:]
    )
    lift = max(r["cube_m"][2] for r in trace) - PICK[2]
    return dict(
        result,
        carried=bool(carried),
        released_on_goal=bool(released),
        lift_mm=float(lift * 1000),
        success=bool(carried and released),
    )


def video_frame_writer(path: Path, stack: ExitStack):
    """Stream every fourth physics observation to ffmpeg at real-time playback speed."""
    from PIL import Image, ImageDraw

    renderer = None
    process = None
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.32, 0, 1.04]
    camera.distance = 1.04
    camera.azimuth = 150
    camera.elevation = -26

    options = mj.MjvOption()
    options.geomgroup[3] = 0

    def write(model, data, row):
        nonlocal renderer, process
        if row["tick"] % 4:
            return
        if renderer is None:
            renderer = stack.enter_context(mj.Renderer(model, height=480, width=640))
            process = stack.enter_context(
                subprocess.Popen(
                    [
                        "ffmpeg",
                        "-loglevel",
                        "error",
                        "-n",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-s",
                        "640x480",
                        "-r",
                        "25",
                        "-i",
                        "pipe:0",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(path),
                    ],
                    stdin=subprocess.PIPE,
                )
            )
        assert process is not None and process.stdin is not None
        renderer.update_scene(data, camera=camera, scene_option=options)
        image = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 442, 640, 480), fill="#122332")
        draw.text(
            (15, 451),
            f"{data.time:5.2f} s    {row['phase'].upper()}",
            font_size=17,
            fill="white",
        )
        draw.text(
            (337, 451),
            f"FAST  {row['weights']['fast']:.0%}      DAMPED  {row['weights']['damped']:.0%}",
            font_size=16,
            fill="#7ae7ce",
        )
        # Show the two proposed speeds and the magnitude after vector fusion.
        for i, (label, speed, color) in enumerate(
            (
                ("FAST", np.linalg.norm(row["fast_m_s"]), "#ffb569"),
                ("DAMPED", np.linalg.norm(row["damped_m_s"]), "#7ae7ce"),
                ("FUSED", np.linalg.norm(row["delta_m"]) / DT, "white"),
            )
        ):
            y = 17 + i * 22
            draw.text((14, y - 4), label, font_size=12, fill=color)
            draw.rectangle((77, y, 172, y + 6), fill="#263844")
            if speed > 0:
                draw.rectangle((77, y, 77 + speed * 500, y + 6), fill=color)
        draw.text((77, 81), "0            190 mm/s", font_size=11, fill="white")
        process.stdin.write(image.tobytes())

    def finish():
        if process is not None and process.returncode:
            raise RuntimeError(f"ffmpeg exited with {process.returncode}")

    stack.callback(finish)
    return write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["reach", "pick-place"])
    parser.add_argument(
        "--fast-weight",
        type=float,
        default=0.5,
        help="Weight in [0,1]. Damped weight is the complement.",
    )
    parser.add_argument("--trace", type=Path, help="Write per-tick JSONL")
    parser.add_argument(
        "--video", type=Path, help="Render an MP4 (requires desktop OpenGL and ffmpeg)"
    )
    args = parser.parse_args()
    if args.video and args.video.suffix.lower() != ".mp4":
        parser.error("--video requires an .mp4 path")
    if args.video and args.trace and args.video.resolve() == args.trace.resolve():
        parser.error("Video and trace must have distinct output paths")
    for path in (args.trace, args.video):
        if path:
            if path.exists():
                parser.error(f"Output already exists: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        write = video_frame_writer(args.video, stack) if args.video else None
        trace = run(args.task, args.fast_weight, write)
    if args.trace:
        with args.trace.open("x") as f:
            for row in trace:
                print(json.dumps(row, allow_nan=False), file=f)
    result = summarize(trace)
    print(json.dumps(result, allow_nan=False))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
