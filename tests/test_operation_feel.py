"""Focused tests for the L1 operation-feel command-shaping layer."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.configuration import (
    load_experiment_config,
    validate_experiment_schema,
)
from body_integration_toolkit.contracts import (
    ArmCommandResult,
    BatchSendResult,
    Pose,
    SendResult,
)
from body_integration_toolkit.controllers.operation_feel import (
    OperationFeelConfig,
    OperationFeelShaper,
)
from body_integration_toolkit.recording import read_session
from body_integration_toolkit.runtime import (
    ControlEpisode,
    backend_lifecycle,
    run_session,
)
from body_integration_toolkit.scenario import Experiment, packets

ROOT = Path(__file__).resolve().parents[1]
MINIMAL = ROOT / "configs/experiments/minimal.yaml"


def pose(x: float) -> Pose:
    return Pose((x, 0.0, 0.0))


def scaling_evidence(
    *,
    fraction: float = 0.5,
    reason: str = "ik_no_convergence",
) -> dict:
    return {
        "batch_inspection": {
            "implementation": "operation_feel_test_backend",
            "inspected_targets": ["left_arm"],
            "batch": {},
            "batch_status": "clear",
            "arms": {},
            "motion_scaling": {
                "original_reason": reason,
                "original_evidence": {},
                "fraction": fraction,
                "iterations": 5,
                "search": "bisection_tcp_interpolation",
                "certificate": "margin_certified",
            },
        }
    }


def clear_evidence(*, clearance_m: float, margin_m: float = 0.02) -> dict:
    return {
        "batch_inspection": {
            "implementation": "operation_feel_test_backend",
            "inspected_targets": ["left_arm"],
            "batch": {
                "collision_margin_m": margin_m,
                "effective_collision_margin_m": margin_m,
                "minimum_certified_clearance_m": clearance_m,
            },
            "batch_status": "clear",
            "arms": {},
        }
    }


def empty_backend_evidence() -> dict:
    return {
        "batch_inspection": {
            "implementation": "operation_feel_test_backend",
            "inspected_targets": ["left_arm"],
            "batch": {},
            "batch_status": "clear",
            "arms": {},
        }
    }


def workspace_evidence(*, minimum=(-1.0, -1.0, -1.0), maximum=(0.01, 1.0, 1.0)) -> dict:
    return {
        "batch_inspection": {
            "implementation": "operation_feel_test_backend",
            "inspected_targets": ["left_arm"],
            "batch": {},
            "batch_status": "clear",
            "arms": {
                "left_arm": {
                    "tcp_bounds": {
                        "minimum": list(minimum),
                        "maximum": list(maximum),
                        "inside": True,
                        "violations": [],
                        "frame": "body_root",
                        "unit": "m",
                    }
                }
            },
        }
    }


def test_operation_feel_experiment_schema_is_strict():
    config = load_experiment_config(MINIMAL)
    valid = copy.deepcopy(config)
    valid["operation_feel"] = {
        "enabled": True,
        "softening_distance_m": 0.03,
        "free_clearance_ratio": 2.5,
        "retreat_ramp_duration_ns": 80_000_000,
    }
    validate_experiment_schema(valid)

    invalid_values = [
        {"enabled": True, "unknown": 1},
        {"enabled": 1},
        {"softening_distance_m": 0.0},
        {"softening_distance_m": float("nan")},
        {"free_clearance_ratio": 1.0},
        {"retreat_ramp_duration_ns": 0},
        {"retreat_ramp_duration_ns": 10.0},
        "always_on",
    ]
    for value in invalid_values:
        invalid = copy.deepcopy(config)
        invalid["operation_feel"] = value
        with pytest.raises((TypeError, ValueError)):
            validate_experiment_schema(invalid)


def test_session_manifest_records_effective_operation_feel_config(tmp_path):
    ex = Experiment.load(MINIMAL)
    ex.config["operation_feel"] = {
        "enabled": False,
        "softening_distance_m": 0.01,
        "free_clearance_ratio": 1.5,
    }

    run_session(
        ex,
        ex.episodes,
        packets(ex, ex.episodes),
        tmp_path / "session",
        backend="mock",
        assets=ROOT / "models/xarm7",
    )

    manifest, _records = read_session(tmp_path / "session")
    assert manifest["operation_feel"] == {
        "enabled": False,
        "softening_distance_m": 0.01,
        "free_clearance_ratio": 1.5,
        "retreat_ramp_duration_ns": 100_000_000,
    }


def test_free_space_target_is_bit_identical_without_boundary_evidence():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    target = pose(0.004)

    shaped = shaper.shape(
        "left_arm", reference, target, time_ns=0, period_ns=10_000_000
    )

    assert shaped.target is target
    assert shaped.scale == 1.0
    assert shaped.evidence is None


def test_scaled_boundary_evidence_blocks_repeated_inward_motion():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    first_target = pose(0.004)
    accepted = pose(0.002)
    assert (
        shaper.shape(
            "left_arm", reference, first_target, time_ns=0, period_ns=10_000_000
        ).target
        is first_target
    )

    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=first_target,
        accepted_target=accepted,
        outcome="accepted",
        reason="",
        evidence=scaling_evidence(),
        command_id=1,
    )

    repeated_target = pose(0.006)
    shaped = shaper.shape(
        "left_arm", accepted, repeated_target, time_ns=10_000_000, period_ns=10_000_000
    )

    assert shaped.scale == 0.0
    assert shaped.target == accepted
    assert shaped.evidence is not None
    evidence = shaped.evidence
    assert evidence["input_target"]["position"] == list(repeated_target.position)
    assert evidence["shaped_target"]["position"] == list(accepted.position)
    assert evidence["constraint"]["reason"] == "ik_no_convergence"
    assert evidence["constraint"]["evidence_generation"] == 1
    assert evidence["config"] == OperationFeelConfig().evidence()
    json.dumps(evidence, allow_nan=False)


def test_retriable_rejection_blocks_inward_but_not_reverse():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    inward = pose(0.004)
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=inward,
        accepted_target=None,
        outcome="rejected",
        reason="path_clearance_violation",
        evidence=empty_backend_evidence(),
        command_id=1,
    )

    repeated = shaper.shape(
        "left_arm", reference, pose(0.008), time_ns=0, period_ns=10_000_000
    )
    assert repeated.scale == 0.0
    assert repeated.target == reference

    retreat_target = pose(-0.004)
    retreat = shaper.shape(
        "left_arm", reference, retreat_target, time_ns=0, period_ns=10_000_000
    )
    assert retreat.scale == pytest.approx(0.028)
    assert retreat.target.position[0] < reference.position[0]
    assert retreat.evidence is not None
    assert retreat.evidence["motion_class"] == "retreat"


def test_timed_retreat_ramps_from_a_small_outward_step_to_full_speed():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    inward = pose(0.004)
    wall_reference = pose(0.002)
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=inward,
        accepted_target=wall_reference,
        outcome="accepted",
        reason="",
        evidence=scaling_evidence(),
        command_id=1,
    )

    period_ns = 10_000_000
    retreat_target = pose(-0.002)
    first = shaper.shape(
        "left_arm",
        wall_reference,
        retreat_target,
        time_ns=0,
        period_ns=period_ns,
    )

    assert first.scale == pytest.approx(0.028)
    assert first.target.position[0] == pytest.approx(0.001888)
    assert first.evidence is not None
    assert first.evidence["motion_class"] == "retreat"
    assert first.evidence["retreat_ramp"]["elapsed_ns"] == period_ns

    middle = shaper.shape(
        "left_arm",
        wall_reference,
        retreat_target,
        time_ns=50_000_000,
        period_ns=period_ns,
    )
    assert middle.scale == pytest.approx(0.648)

    full = shaper.shape(
        "left_arm",
        wall_reference,
        retreat_target,
        time_ns=90_000_000,
        period_ns=period_ns,
    )
    assert full.scale == 1.0
    assert full.target is retreat_target
    assert full.evidence is not None
    assert full.evidence["retreat_ramp"]["scale"] == 1.0


def test_completed_retreat_ramp_is_unattenuated_and_reapproach_is_progressive():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    inward = pose(0.004)
    wall_reference = pose(0.002)
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=inward,
        accepted_target=wall_reference,
        outcome="accepted",
        reason="",
        evidence=scaling_evidence(),
        command_id=1,
    )

    retreat_target = pose(-0.002)
    shaper.shape(
        "left_arm", wall_reference, retreat_target, time_ns=0, period_ns=10_000_000
    )
    retreat = shaper.shape(
        "left_arm",
        wall_reference,
        retreat_target,
        time_ns=90_000_000,
        period_ns=10_000_000,
    )
    assert retreat.scale == 1.0
    assert retreat.target is retreat_target
    assert retreat.evidence is not None
    assert retreat.evidence["motion_class"] == "retreat"

    shaper.observe_result(
        "left_arm",
        reference=wall_reference,
        input_target=retreat_target,
        accepted_target=retreat_target,
        outcome="accepted",
        reason="",
        evidence=empty_backend_evidence(),
        command_id=2,
    )

    reapproach_target = pose(0.002)
    reapproach = shaper.shape(
        "left_arm",
        retreat_target,
        reapproach_target,
        time_ns=10_000_000,
        period_ns=10_000_000,
    )

    assert 0.0 < reapproach.scale < 1.0
    assert reapproach.scale == pytest.approx(0.104)
    assert reapproach.target.position[0] == pytest.approx(-0.001584)
    assert reapproach.evidence is not None
    assert reapproach.evidence["motion_class"] == "inward_like"


def test_hardware_collision_guard_evidence_layout_is_understood():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    inward = pose(0.004)
    wall_reference = pose(0.002)
    evidence = {
        "collision_guard": {
            "decision": "pass",
            "prediction": scaling_evidence()["batch_inspection"],
        }
    }
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=inward,
        accepted_target=wall_reference,
        outcome="accepted",
        reason="",
        evidence=evidence,
        command_id=1,
    )

    shaped = shaper.shape(
        "left_arm", wall_reference, pose(0.006), time_ns=0, period_ns=10_000_000
    )
    assert shaped.scale == 0.0
    assert shaped.evidence is not None
    assert shaped.evidence["constraint"]["reason"] == "ik_no_convergence"


def test_clearance_evidence_attenuates_before_contact_and_high_clearance_releases():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    first_target = pose(0.004)
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=first_target,
        accepted_target=first_target,
        outcome="accepted",
        reason="",
        evidence=clear_evidence(clearance_m=0.03),
        command_id=1,
    )

    next_target = pose(0.008)
    shaped = shaper.shape(
        "left_arm", first_target, next_target, time_ns=0, period_ns=10_000_000
    )
    assert shaped.scale == pytest.approx(0.5)
    assert shaped.target.position[0] == pytest.approx(0.006)

    shaper.observe_result(
        "left_arm",
        reference=first_target,
        input_target=next_target,
        accepted_target=shaped.target,
        outcome="accepted",
        reason="",
        evidence=clear_evidence(clearance_m=0.04),
        command_id=2,
    )
    release_target = pose(0.010)
    released = shaper.shape(
        "left_arm",
        shaped.target,
        release_target,
        time_ns=10_000_000,
        period_ns=10_000_000,
    )
    assert released.target is release_target
    assert released.scale == 1.0
    assert released.evidence is None


def test_disabled_configuration_bypasses_shaping():
    shaper = OperationFeelShaper(OperationFeelConfig(enabled=False))
    reference = pose(0.0)
    target = pose(0.004)
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=target,
        accepted_target=target,
        outcome="accepted",
        reason="",
        evidence=scaling_evidence(),
        command_id=1,
    )

    next_target = pose(0.008)
    shaped = shaper.shape(
        "left_arm", target, next_target, time_ns=0, period_ns=10_000_000
    )
    assert shaped.target is next_target
    assert shaped.scale == 1.0
    assert shaped.evidence is None


def test_workspace_bounds_attenuate_inward_but_not_retreat():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    first_target = pose(0.004)
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=first_target,
        accepted_target=first_target,
        outcome="accepted",
        reason="",
        evidence=workspace_evidence(),
        command_id=1,
    )

    inward_target = pose(0.008)
    inward = shaper.shape(
        "left_arm", first_target, inward_target, time_ns=0, period_ns=10_000_000
    )
    assert inward.scale == pytest.approx(0.216)
    assert inward.target.position[0] == pytest.approx(0.004864)
    assert inward.evidence is not None
    assert inward.evidence["constraint"]["kind"] == "workspace_bounds"
    workspace = inward.evidence["constraints"]["workspace_bounds"]
    assert workspace["axis"] == "x"
    assert workspace["limit"] == "maximum"
    assert workspace["distance_m"] == pytest.approx(0.006)

    retreat_target = pose(0.0)
    retreat = shaper.shape(
        "left_arm",
        first_target,
        retreat_target,
        time_ns=90_000_000,
        period_ns=10_000_000,
    )
    assert retreat.scale == 1.0
    assert retreat.target is retreat_target
    assert retreat.evidence is not None
    assert retreat.evidence["motion_class"] == "retreat"


def test_workspace_bounds_farther_than_softening_leave_free_space_unchanged():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    first_target = pose(0.004)
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=first_target,
        accepted_target=first_target,
        outcome="accepted",
        reason="",
        evidence=workspace_evidence(maximum=(0.1, 1.0, 1.0)),
        command_id=1,
    )

    next_target = pose(0.008)
    shaped = shaper.shape(
        "left_arm", first_target, next_target, time_ns=0, period_ns=10_000_000
    )
    assert shaped.target is next_target
    assert shaped.scale == 1.0
    assert shaped.evidence is None


def test_long_retreat_releases_contact_history():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    inward = pose(0.004)
    wall_reference = pose(0.002)
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=inward,
        accepted_target=wall_reference,
        outcome="accepted",
        reason="",
        evidence=scaling_evidence(),
        command_id=1,
    )

    retreat_target = pose(-0.018)
    shaper.shape(
        "left_arm", wall_reference, retreat_target, time_ns=0, period_ns=10_000_000
    )
    retreat = shaper.shape(
        "left_arm",
        wall_reference,
        retreat_target,
        time_ns=90_000_000,
        period_ns=10_000_000,
    )
    assert retreat.scale == 1.0
    shaper.observe_result(
        "left_arm",
        reference=wall_reference,
        input_target=retreat_target,
        accepted_target=retreat_target,
        outcome="accepted",
        reason="",
        evidence=empty_backend_evidence(),
        command_id=2,
    )

    reapproach_target = pose(-0.014)
    reapproach = shaper.shape(
        "left_arm",
        retreat_target,
        reapproach_target,
        time_ns=10_000_000,
        period_ns=10_000_000,
    )
    assert reapproach.target is reapproach_target
    assert reapproach.scale == 1.0
    assert reapproach.evidence is None


def test_low_clearance_still_attenuates_after_a_full_scalar_retreat():
    shaper = OperationFeelShaper()
    reference = pose(0.0)
    inward = pose(0.004)
    wall_reference = pose(0.002)
    shaper.observe_result(
        "left_arm",
        reference=reference,
        input_target=inward,
        accepted_target=wall_reference,
        outcome="accepted",
        reason="",
        evidence=scaling_evidence(),
        command_id=1,
    )

    retreat_target = pose(-0.018)
    shaper.observe_result(
        "left_arm",
        reference=wall_reference,
        input_target=retreat_target,
        accepted_target=retreat_target,
        outcome="accepted",
        reason="",
        evidence=clear_evidence(clearance_m=0.03),
        command_id=2,
    )

    reapproach_target = pose(-0.014)
    reapproach = shaper.shape(
        "left_arm",
        retreat_target,
        reapproach_target,
        time_ns=10_000_000,
        period_ns=10_000_000,
    )
    assert reapproach.scale == pytest.approx(0.5)
    assert reapproach.evidence is not None
    assert (
        reapproach.evidence["response_basis"]
        == "min_retreat_distance_and_certified_clearance"
    )


class RecordingMockBackend(MockBackend):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.written_targets: list[Pose] = []

    def send_batch(self, commands) -> BatchSendResult:
        items = tuple(commands)
        self.written_targets.extend(command.target for command in items)
        return super().send_batch(items)


class ScalingEvidenceBackend(MockBackend):
    """A mock boundary that scales the first positive-x step and echoes evidence."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.written_targets: list[Pose] = []
        self._baseline_x: float | None = None
        self._scaled_once = False

    @staticmethod
    def _accepted(command, target: Pose, evidence: dict) -> ArmCommandResult:
        sent = SendResult(
            target,
            "tcp_pose_xyzw",
            (*target.position, *target.quaternion_xyzw),
            evidence=evidence,
        )
        return ArmCommandResult(
            command.target_id,
            command.command_id,
            "accepted",
            "",
            sent,
            attempted=True,
        )

    def send_batch(self, commands) -> BatchSendResult:
        results = []
        for command in tuple(commands):
            self.written_targets.append(command.target)
            if self._baseline_x is None:
                self._baseline_x = command.target.position[0]
            crossing = (
                not self._scaled_once
                and command.target.position[0] > self._baseline_x + 0.003
            )
            if crossing:
                self._scaled_once = True
                current = self._targets[command.target_id]
                fraction = 0.5
                position = tuple(
                    a + fraction * (b - a)
                    for a, b in zip(
                        current.position, command.target.position, strict=True
                    )
                )
                executed = Pose(position, command.target.quaternion_xyzw)
                self._targets[command.target_id] = executed
                results.append(
                    self._accepted(command, executed, scaling_evidence(fraction=0.5))
                )
                continue
            base = super().send(command.target_id, command.target)
            evidence = empty_backend_evidence()
            sent = SendResult(
                base.accepted_target,
                base.command_space,
                base.sent_values,
                base.reason,
                evidence=evidence,
            )
            results.append(
                ArmCommandResult(
                    command.target_id,
                    command.command_id,
                    "accepted" if base.accepted_target is not None else "rejected",
                    base.reason,
                    sent,
                    attempted=True,
                )
            )
        return BatchSendResult(
            tuple(results),
            True,
            "",
            {"batch_inspection": empty_backend_evidence()["batch_inspection"]},
        )


def manual_frame(ex: Experiment, tick: int, input_x: float) -> dict:
    period = ex.config["period_ns"]
    time_ns = tick * period
    sample = {
        "operator_id": "A",
        "source_epoch": 0,
        "sequence": tick,
        "session_time_ns": time_ns,
        "available_time_ns": time_ns,
        "pose": {
            "position": [input_x, 0.0, 0.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
    }
    mapped = {"left_arm": {"A": sample}}
    return {
        "type": "tick",
        "episode_id": "solo",
        "tick": tick,
        "time_ns": time_ns,
        "decision_ns": time_ns,
        "events": [],
        "weights": {"left_arm": {"A": 1.0}},
        "samples": copy.deepcopy(mapped),
        "mapped_samples": mapped,
    }


def run_manual_episode(body: MockBackend, inputs: list[float]) -> list[dict]:
    ex = Experiment.load(MINIMAL)
    trial = ControlEpisode(
        ex,
        dict(ex.control_parameters),
        clock_id=ex.session_clock_id,
        clock_epoch=0,
    )
    records = []
    with backend_lifecycle(body) as active:
        active.enable()
        for tick, input_x in enumerate(inputs):
            records.append(trial.step(manual_frame(ex, tick, input_x), active))
    return records


def test_control_episode_free_space_targets_are_unmodified():
    ex = Experiment.load(MINIMAL)
    body = RecordingMockBackend(
        ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0
    )

    records = run_manual_episode(body, [0.0, 0.004])

    assert len(body.written_targets) == 2
    for record in records:
        target = record["targets"]["left_arm"]
        assert "operation_feel" not in target
    limited = records[1]["targets"]["left_arm"]["decision"]["limited_target"]
    assert body.written_targets[1].position == tuple(limited["position"])
    assert body.written_targets[1].quaternion_xyzw == tuple(limited["quaternion_xyzw"])


def test_control_episode_shapes_inward_without_reference_windup_and_allows_retreat():
    ex = Experiment.load(MINIMAL)
    body = ScalingEvidenceBackend(
        ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0
    )

    records = run_manual_episode(body, [0.0, 0.004, 0.008, 0.004, 0.008])

    assert len(body.written_targets) == 5
    first_scaled_x = records[1]["targets"]["left_arm"]["command_result"][
        "accepted_target"
    ]["position"][0]
    assert body.written_targets[1].position[0] == pytest.approx(
        body.written_targets[0].position[0] + 0.004
    )
    assert first_scaled_x == pytest.approx(body.written_targets[0].position[0] + 0.002)

    wall = records[2]["targets"]["left_arm"]["operation_feel"]
    assert wall["scale"] == 0.0
    assert wall["input_target"]["position"][0] > wall["shaped_target"]["position"][0]
    assert body.written_targets[2].position[0] == pytest.approx(first_scaled_x)
    json.dumps(wall, allow_nan=False)

    reference_after_pressure = records[3]["targets"]["left_arm"]["decision"][
        "reference"
    ]["position"][0]
    assert reference_after_pressure == pytest.approx(first_scaled_x)

    retreat = records[3]["targets"]["left_arm"]["operation_feel"]
    assert retreat["scale"] == pytest.approx(0.028)
    assert retreat["motion_class"] == "retreat"
    assert retreat["retreat_ramp"]["elapsed_ns"] == 10_000_000
    assert body.written_targets[3].position[0] == pytest.approx(
        first_scaled_x - 0.000112
    )

    reapproach = records[4]["targets"]["left_arm"]["operation_feel"]
    assert 0.0 < reapproach["scale"] < 1.0
    candidate_x = records[4]["targets"]["left_arm"]["decision"]["limited_target"][
        "position"
    ][0]
    assert body.written_targets[3].position[0] < body.written_targets[4].position[0]
    assert body.written_targets[4].position[0] < candidate_x


def test_control_episode_ramps_repeated_retreat_commands_over_control_time():
    ex = Experiment.load(MINIMAL)
    body = ScalingEvidenceBackend(
        ex.body.arms, clock_id=ex.session_clock_id, clock_epoch=0
    )

    records = run_manual_episode(body, [0.0, 0.004, 0.008, 0.004, 0.002, 0.0])

    retreat_scales = [
        records[index]["targets"]["left_arm"]["operation_feel"]["scale"]
        for index in (3, 4, 5)
    ]
    assert retreat_scales == pytest.approx([0.028, 0.104, 0.216])
    retreat_steps = [
        body.written_targets[index - 1].position[0]
        - body.written_targets[index].position[0]
        for index in (3, 4, 5)
    ]
    assert retreat_steps == pytest.approx([0.000112, 0.000208, 0.000432])
    assert retreat_steps == sorted(retreat_steps)
    ramp = records[5]["targets"]["left_arm"]["operation_feel"]["retreat_ramp"]
    assert ramp["elapsed_ns"] == 30_000_000
    assert ramp["duration_ns"] == 100_000_000
    json.dumps(records[5]["targets"]["left_arm"]["operation_feel"], allow_nan=False)
