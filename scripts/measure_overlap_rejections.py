"""Measure batch rejection frequency and arm-arm proximity for bimanual tasks.

Drives the dual-xArm MuJoCo backend with keyboard-like constant-velocity TCP
motion through representative bimanual task scenarios in the overlapping
workspace. Every batch rejection currently latches a HOLD that needs an
operator rearm, so the rejection count and the injected rearm pause time are
direct measures of the operation interruption cost of the binary-reject
response policy.

Usage: uv run --no-sync python scripts/measure_overlap_rejections.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from collections import Counter
from typing import Any, cast

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.xarm_fixtures import (  # noqa: E402
    XARM7_ASSETS,
    XARM7_GRIPPER,
    dual_xarm7_arms,
    dual_xarm7_safety,
    prepared_mujoco_backend,
)

from body_integration_toolkit.contracts import ArmCommand, Pose  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

SPEED_M_S = 0.10  # keyboard default linear_speed_m_s
TICK_NS = 20_000_000  # 50 Hz control period
REARM_TICKS = 25  # 0.5 s operator rearm + reaction time per rejection
MAX_RETRIES = 5  # consecutive rejections before the operator abandons a waypoint
REACH_TOLERANCE_M = 0.004
DISTMAX_M = 0.30


@dataclass
class Waypoint:
    xyz: tuple[float, float, float]
    dwell_ticks: int = 0


def _w(x: float, y: float, z: float, dwell: int = 0) -> Waypoint:
    return Waypoint((x, y, z), dwell)


def scenarios() -> dict[str, dict[str, list[Waypoint]]]:
    return {
        # Both hands grasp one object at the torso centerline, lift it and
        # carry it sideways together; hands stay ~12 cm apart.
        "center_pick_carry": {
            "left_arm": [
                _w(0.40, 0.06, 1.00),
                _w(0.40, 0.06, 0.87, dwell=15),
                _w(0.40, 0.06, 1.00),
                _w(0.45, 0.20, 1.00, dwell=10),
                _w(0.45, -0.10, 1.00, dwell=10),
                _w(0.40, 0.06, 1.00),
                _w(0.436, 0.219, 1.108),
            ],
            "right_arm": [
                _w(0.40, -0.06, 1.00),
                _w(0.40, -0.06, 0.87, dwell=15),
                _w(0.40, -0.06, 1.00),
                _w(0.45, 0.08, 1.00, dwell=10),
                _w(0.45, -0.22, 1.00, dwell=10),
                _w(0.40, -0.06, 1.00),
                _w(0.436, -0.219, 1.108),
            ],
        },
        # Both hands work on an object placed on the right side; the left arm
        # crosses the centerline into the right arm's traditional zone.
        "right_side_pick": {
            "left_arm": [
                _w(0.40, -0.08, 1.05),
                _w(0.40, -0.14, 1.00),
                _w(0.40, -0.14, 0.87, dwell=15),
                _w(0.40, -0.14, 1.05),
                _w(0.40, 0.05, 1.05),
                _w(0.436, 0.219, 1.108),
            ],
            "right_arm": [
                _w(0.40, -0.20, 1.05),
                _w(0.40, -0.26, 1.00),
                _w(0.40, -0.26, 0.87, dwell=15),
                _w(0.40, -0.26, 1.05),
                _w(0.40, -0.20, 1.05),
                _w(0.436, -0.219, 1.108),
            ],
        },
        # Hand-to-hand transfer at the center: the hands close to a few
        # centimetres while passing an object between the grippers.
        "handoff": {
            "left_arm": [
                _w(0.38, 0.04, 1.00, dwell=60),
                _w(0.42, 0.10, 1.00),
                _w(0.436, 0.219, 1.108),
            ],
            "right_arm": [
                _w(0.38, -0.12, 1.05),
                _w(0.38, -0.06, 1.00, dwell=10),
                _w(0.38, -0.03, 1.00, dwell=20),
                _w(0.38, -0.12, 1.05),
                _w(0.436, -0.219, 1.108),
            ],
        },
        # Stress case: both arms repeatedly swap sides through the shared
        # zone at full keyboard speed.
        "cross_sweep": {
            "left_arm": [
                _w(0.40, -0.25, 1.05),
                _w(0.40, 0.25, 1.05),
                _w(0.40, -0.25, 1.05),
                _w(0.40, 0.25, 1.05),
                _w(0.436, 0.219, 1.108),
            ],
            "right_arm": [
                _w(0.40, 0.25, 1.05),
                _w(0.40, -0.25, 1.05),
                _w(0.40, 0.25, 1.05),
                _w(0.40, -0.25, 1.05),
                _w(0.436, -0.219, 1.108),
            ],
        },
        # Baseline: both arms work in separate zones and should almost never
        # interact.
        "independent_zones": {
            "left_arm": [
                _w(0.40, 0.30, 1.00),
                _w(0.45, 0.15, 0.90, dwell=10),
                _w(0.35, 0.35, 1.00),
                _w(0.436, 0.219, 1.108),
            ],
            "right_arm": [
                _w(0.40, -0.30, 1.00),
                _w(0.45, -0.15, 0.90, dwell=10),
                _w(0.35, -0.35, 1.00),
                _w(0.436, -0.219, 1.108),
            ],
        },
    }


@dataclass
class ArmPlayback:
    waypoints: list[Waypoint]
    index: int = 0
    dwell: int = 0
    retries: int = 0
    failed_waypoints: int = 0
    done: bool = False


@dataclass
class TickRecord:
    tick: int
    outcome: str
    reasons: dict[str, str] = field(default_factory=dict)
    min_distance_m: float = DISTMAX_M


def _cross_arm_pairs(sim) -> list[tuple[int, int]]:
    model = sim.model
    left, right = [], []
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = model.body(model.geom_bodyid[geom]).name
        if body is None:
            continue
        if body.startswith("left_arm/"):
            left.append(geom)
        elif body.startswith("right_arm/"):
            right.append(geom)
    return [(g1, g2) for g1 in left for g2 in right]


def _min_cross_distance(sim, pairs: list[tuple[int, int]]) -> float:
    fromto = np.zeros(6)
    best = DISTMAX_M
    for g1, g2 in pairs:
        distance = cast(Any, mujoco).mj_geomDistance(
            sim.model, sim.data, g1, g2, best, fromto
        )
        if 0.0 <= distance < best:
            best = distance
    return best


def play_scenario(
    name: str,
    waypoints: dict[str, list[Waypoint]],
    *,
    fixed_snapshot: bool = False,
    model: str = "full_travel_envelope",
    warmup_s: int = 0,
) -> dict:
    from dataclasses import replace

    if fixed_snapshot:
        if model == "bounded_at_snapshot":
            raise ValueError("Forced fixed and bounded modes are mutually exclusive")
        model = "fixed_at_snapshot"
    arms = dual_xarm7_arms(gripper=XARM7_GRIPPER)
    safety = replace(dual_xarm7_safety(), gripper_motion_model=model)
    effective_models: Counter[str] = Counter()
    approach_models: Counter[str] = Counter()
    hand_gate_eligible = 0
    records: list[TickRecord] = []
    with prepared_mujoco_backend(arms, XARM7_ASSETS, batch_safety_config=safety) as sim:
        if warmup_s:
            sim.advance(warmup_s * 1_000_000_000)
        sim.advance(100_000_000)
        initial = sim.observe()
        orientations = {arm: initial[arm].pose.quaternion_xyzw for arm in waypoints}
        pairs = _cross_arm_pairs(sim)
        playback = {arm: ArmPlayback(list(points)) for arm, points in waypoints.items()}
        rearm_countdown = 0
        rejects = 0
        step_m = SPEED_M_S * TICK_NS / 1e9
        max_ticks = 4000

        for tick in range(max_ticks):
            states = sim.observe()
            if all(player.done for player in playback.values()):
                break
            commands = []
            tick_reasons: dict[str, str] = {}
            moving = rearm_countdown == 0
            if moving:
                for arm, player in playback.items():
                    if player.done:
                        continue
                    current = np.array(states[arm].pose.position)
                    target = np.array(player.waypoints[player.index].xyz)
                    delta = target - current
                    distance = float(np.linalg.norm(delta))
                    if distance <= REACH_TOLERANCE_M:
                        if player.dwell < player.waypoints[player.index].dwell_ticks:
                            player.dwell += 1
                            continue
                        player.index += 1
                        player.dwell = 0
                        player.retries = 0
                        if player.index >= len(player.waypoints):
                            player.done = True
                            continue
                        target = np.array(player.waypoints[player.index].xyz)
                        delta = target - current
                        distance = float(np.linalg.norm(delta))
                    if distance <= step_m:
                        step_target = target
                    else:
                        step_target = current + delta / distance * step_m
                    x, y, z = map(float, step_target)
                    pose = Pose((x, y, z), orientations[arm])
                    commands.append(
                        ArmCommand(arm, pose, tick * 100 + 1 + len(commands))
                    )

            outcomes: dict[str, tuple[str, str]] = {}
            if commands:
                if model == "fixed_at_snapshot":
                    # Counterfactual only: bypass the legacy fixed-hand entry gate.
                    for hand_name in sim._hands:
                        sim._hand_stationary_samples[hand_name] = 3
                else:
                    sim.set_batch_hand_motion_hint(False)
                if model == "bounded_at_snapshot":
                    hand_gate_eligible += (
                        sim._arm_batch_safety_config(False).gripper_motion_model
                        == model
                    )
                batch = sim.send_batch(commands)
                inspection = batch.evidence.get("batch_inspection", batch.evidence)
                collision = inspection.get("batch", {}).get("collision_model", {})
                effective = collision.get("gripper_motion_model", "unavailable")
                effective_models[effective] += 1
                # For the center pick, waypoints 0 and 1 approach and descend
                # to the grasp pose. Count once per batch, before any retry.
                if name == "center_pick_carry" and all(
                    playback[c.target_id].index <= 1 for c in commands
                ):
                    approach_models[effective] += 1
                by_target = batch.by_target()
                rejected_any = False
                for command in commands:
                    result = by_target[command.target_id]
                    reason = result.reason or (
                        result.send_result.reason if result.send_result else ""
                    )
                    outcomes[command.target_id] = (result.outcome, reason)
                    if result.outcome == "rejected":
                        rejected_any = True
                        tick_reasons[command.target_id] = reason
                if rejected_any:
                    rejects += 1
                    rearm_countdown = REARM_TICKS
                    for command in commands:
                        player = playback[command.target_id]
                        result = by_target[command.target_id]
                        if result.outcome == "rejected":
                            player.retries += 1
                            if player.retries >= MAX_RETRIES:
                                player.failed_waypoints += 1
                                player.retries = 0
                                player.index += 1
                                if player.index >= len(player.waypoints):
                                    player.done = True
            elif rearm_countdown > 0:
                pass

            if rearm_countdown > 0:
                rearm_countdown -= 1

            outcome = "idle"
            if commands:
                outcome = (
                    "rejected"
                    if any(o[0] == "rejected" for o in outcomes.values())
                    else "accepted"
                )
            records.append(
                TickRecord(
                    tick,
                    outcome,
                    tick_reasons,
                    _min_cross_distance(sim, pairs),
                )
            )
            sim.advance(TICK_NS)

    rejected_distances = np.array(
        [r.min_distance_m for r in records if r.outcome == "rejected"]
    )
    distances = np.array([r.min_distance_m for r in records])
    moving_distances = np.array(
        [r.min_distance_m for r in records if r.outcome == "accepted"]
    )
    reason_counts: dict[str, int] = {}
    for record in records:
        for reason in record.reasons.values():
            key = reason.split(":", 1)[0]
            reason_counts[key] = reason_counts.get(key, 0) + 1
    completion = {
        arm: {
            "waypoints_reached": player.index - player.failed_waypoints,
            "waypoints_failed": player.failed_waypoints,
            "waypoints_total": len(player.waypoints),
            "done": player.done,
        }
        for arm, player in playback.items()
    }
    accepted = [r for r in records if r.outcome == "accepted"]
    return {
        "scenario": name,
        "gripper_motion_model": model,
        "extra_warmup_s": warmup_s,
        "effective_model_batches": dict(effective_models),
        "approach_model_batches": dict(approach_models),
        "hand_gate_eligible_batches": hand_gate_eligible
        if model == "bounded_at_snapshot"
        else None,
        "ticks": len(records),
        "duration_s": round(len(records) * TICK_NS / 1e9, 2),
        "accepted_ticks": len(accepted),
        "batch_rejections": rejects,
        "rearm_pause_s_injected": round(rejects * REARM_TICKS * TICK_NS / 1e9, 2),
        "rejection_reasons_per_arm_event": reason_counts,
        "completion": completion,
        "min_distance_overall_m": round(float(distances.min()), 4),
        "rejected_tick_distance_percentiles_m": {
            "min": round(float(rejected_distances.min()), 4)
            if len(rejected_distances)
            else None,
            "p50": round(float(np.percentile(rejected_distances, 50)), 4)
            if len(rejected_distances)
            else None,
            "max": round(float(rejected_distances.max()), 4)
            if len(rejected_distances)
            else None,
        },
        "moving_distance_percentiles_m": {
            "p1": round(float(np.percentile(moving_distances, 1)), 4)
            if len(moving_distances)
            else None,
            "p10": round(float(np.percentile(moving_distances, 10)), 4)
            if len(moving_distances)
            else None,
            "p50": round(float(np.percentile(moving_distances, 50)), 4)
            if len(moving_distances)
            else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-bounded",
        choices=scenarios(),
        metavar="SCENARIO",
        help="Print matched standard and pre-settled replays without writing a file.",
    )
    args = parser.parse_args()
    if args.compare_bounded:
        name = args.compare_bounded
        for warmup_s in (0, 65):
            for model in ("full_travel_envelope", "bounded_at_snapshot"):
                result = play_scenario(
                    name, scenarios()[name], model=model, warmup_s=warmup_s
                )
                print(json.dumps(result, indent=2), flush=True)
        return
    results = []
    for name, waypoints in scenarios().items():
        for model in ("full_travel_envelope", "fixed_at_snapshot"):
            label = f"{name} ({model})"
            print(f"running {label} ...", flush=True)
            results.append(play_scenario(name, waypoints, model=model))
            print(json.dumps(results[-1], indent=2), flush=True)
    out = ROOT / "runs" / "overlap-measurement.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
