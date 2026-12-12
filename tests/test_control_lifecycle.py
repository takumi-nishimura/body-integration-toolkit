import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.contracts import BodyState, Pose, SendResult
from body_integration_toolkit.recording import (
    SessionError,
    read_session,
    recover_records,
)
from body_integration_toolkit.runtime import (
    ControlExecutionError,
    backend_lifecycle,
    run_session,
)
from body_integration_toolkit.scenario import Experiment, packets
from body_integration_toolkit.tracking import measurement_status

ROOT = Path(__file__).resolve().parents[1]
DUAL = ROOT / "configs/experiments/dual_xarm7_demo.yaml"


def legacy_20ms(ex):
    ex.config["period_ns"] = 20_000_000
    ex.config["controller"].update(
        max_age_ns=40_000_000,
        max_interval_ns=60_000_000,
        max_rotation_rad=0.2,
        max_step_m=0.008,
    )
    return ex


def short_experiment(ticks=16, events=()):
    ex = legacy_20ms(Experiment.load(DUAL))
    episode = copy.deepcopy(ex.episodes[0])
    episode.update(id="lifecycle", active_targets=list(ex.arm_ids), weights={"A": 1})
    episode.pop("weight_changes", None)
    if events:
        episode["events"] = list(events)
    else:
        episode.pop("events", None)
    ex.config["ticks_per_episode"] = ticks
    ex.config["episodes"] = [episode]
    ex.validate()
    return ex


def run_with_backend(monkeypatch, tmp_path, ex, backend):
    from body_integration_toolkit import runtime

    def open_fake(experiment, backend_name, assets, **kwargs):
        assert backend_name == "mock"
        backend._clock_id = kwargs.get("clock_id", backend._clock_id)
        backend._clock_epoch = kwargs.get("clock_epoch", backend._clock_epoch)
        return backend

    monkeypatch.setattr(runtime, "open_backend", open_fake)
    return run_session(
        ex,
        ex.episodes,
        packets(ex, ex.episodes),
        tmp_path / "session",
        backend="mock",
        assets=ROOT / "models/xarm7",
    )


class FrozenArmMock(MockBackend):
    def __init__(self, arms, frozen):
        super().__init__(arms)
        self.frozen = frozen

    def advance(self, dt_ns: int) -> None:
        fixed = self._states[self.frozen]
        super().advance(dt_ns)
        self._states[self.frozen] = fixed


class StaleMock(MockBackend):
    def observe(self):
        states = super().observe()
        return {
            arm: type(state)(
                state.pose,
                state.joint_positions,
                observed_time_ns=(state.observed_time_ns or 0) - 60_000_000,
                available_time_ns=(state.available_time_ns or 0) - 60_000_000,
                clock_id=state.clock_id,
                clock_epoch=state.clock_epoch,
                validity=state.validity,
                reason=state.reason,
                origin=state.origin,
            )
            for arm, state in states.items()
        }


class CleanupFailureMock(MockBackend):
    def __init__(self, arms, operation):
        super().__init__(arms)
        self.operation = operation
        self.stop_calls = 0
        self.disconnect_calls = 0

    def stop(self):
        self.stop_calls += 1
        if self.operation == "stop":
            raise RuntimeError("simulated final stop failure")
        super().stop()

    def disconnect(self):
        self.disconnect_calls += 1
        super().disconnect()
        if self.operation == "disconnect":
            raise RuntimeError("simulated final disconnect failure")


class SendFailureMock(MockBackend):
    def __init__(self, arms, operation):
        super().__init__(arms)
        self.operation = operation
        self.running_observations = 0

    def send(self, target_id: str, target: Pose) -> SendResult:
        if self.operation == "send" and target_id == "right_arm":
            raise RuntimeError("simulated send link loss")
        return super().send(target_id, target)

    def advance(self, dt_ns: int) -> None:
        if self.operation == "advance":
            raise RuntimeError("simulated advance failure")
        super().advance(dt_ns)

    def observe(self):
        if self.lifecycle_state == "RUNNING":
            self.running_observations += 1
        if self.operation == "observe" and self.running_observations >= 3:
            raise RuntimeError("simulated observe failure")
        return super().observe()


def test_normal_mock_run_records_strict_command_state_and_replays(tmp_path):
    ex = short_experiment(ticks=8)
    output = tmp_path / "normal"
    result = run_session(
        ex,
        ex.episodes,
        packets(ex, ex.episodes),
        output,
        backend="mock",
        assets=ROOT / "models/xarm7",
    )
    assert result["rejected"] == 0
    manifest, records = read_session(output)
    assert manifest["schema_version"] == 3
    assert manifest["tracking"]["max_position_error_m"] == pytest.approx(0.03)
    assert manifest["backend_capabilities"]["per_target_hold"] is True
    tick = next(r for r in records if r["type"] == "tick")
    assert tick["control_fault"] is None
    for arm in ex.arm_ids:
        target = tick["targets"][arm]
        observed = target["observed"]
        assert observed["observed_time_ns"] == target["observed_time_ns"] == 0
        assert observed["available_time_ns"] == target["available_time_ns"] == 0
        assert observed["clock_id"] == target["clock_id"] == manifest["clock_id"]
        command = target["command_result"]
        assert command["outcome"] == "accepted"
        assert command["target_id"] == arm
        assert command["attempt_tick"] == 0
        assert command["command_id"] == target["decision"]["command_id"]
        assert command["accepted_target"] == target["command"]["accepted_target"]
        assert target["tracking"]["status"] == "ok"
        assert target["lifecycle"]["state_after"] == "RUNNING"


def test_normal_run_stops_and_disconnects_once_before_complete_receipt(
    monkeypatch, tmp_path
):
    ex = short_experiment(ticks=4)
    backend = CleanupFailureMock(ex.body.arms, "none")
    run_with_backend(monkeypatch, tmp_path, ex, backend)

    assert backend.stop_calls == 1
    assert backend.disconnect_calls == 1
    assert (
        json.loads((tmp_path / "session" / "status.json").read_text())["status"]
        == "complete"
    )


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("stop", "simulated final stop failure"),
        ("disconnect", "simulated final disconnect failure"),
    ],
)
def test_final_cleanup_failure_invalidates_receipt_after_recording(
    monkeypatch, tmp_path, operation, message
):
    ex = short_experiment(ticks=4)
    backend = CleanupFailureMock(ex.body.arms, operation)
    with pytest.raises(RuntimeError, match=message):
        run_with_backend(monkeypatch, tmp_path, ex, backend)

    assert backend.stop_calls == 1
    assert backend.disconnect_calls == 1
    session = tmp_path / "session"
    receipt = json.loads((session / "status.json").read_text())
    assert receipt["status"] == "invalid"
    assert message in receipt["reason"]
    rows = list(recover_records(session))
    ticks = [r for r in rows if r["type"] == "tick"]
    assert len(ticks) == 4
    assert any(r["type"] == "session_end" for r in rows)
    assert any(
        target["command_result"]["outcome"] == "accepted"
        for target in ticks[-1]["targets"].values()
    )


@pytest.mark.parametrize("operation", ["send", "advance", "observe"])
def test_backend_exception_preserves_known_command_results_in_recoverable_log(
    monkeypatch, tmp_path, operation
):
    ex = short_experiment(ticks=4)
    backend = SendFailureMock(ex.body.arms, operation)
    with pytest.raises(ControlExecutionError, match="simulated"):
        run_with_backend(monkeypatch, tmp_path, ex, backend)
    session = tmp_path / "session"
    receipt = json.loads((session / "status.json").read_text())
    assert receipt["status"] == "invalid"
    with pytest.raises(SessionError):
        read_session(session)
    rows = list(recover_records(session))
    tick = next(r for r in rows if r["type"] == "tick")
    left = tick["targets"]["left_arm"]["command_result"]
    assert left["outcome"] == "accepted"
    assert left["target_id"] == "left_arm"
    assert left["attempt_tick"] == 0
    assert left["command_id"] == tick["targets"]["left_arm"]["decision"]["command_id"]
    assert left["accepted_target"] is not None
    right = tick["targets"]["right_arm"]["command_result"]
    if operation == "send":
        assert right["outcome"] == "unknown"
        assert right["exception"]["type"] == "RuntimeError"
    else:
        assert right["outcome"] == "accepted"
        assert tick["control_fault"]["operation"] == operation
        assert tick["targets"]["left_arm"]["after"] is None


def test_stalled_arm_hold_reprepares_from_measurement_and_resumes_at_zero(
    monkeypatch, tmp_path
):
    events = [
        {
            "tick": 12,
            "kind": "rearm",
            "targets": ["left_arm"],
            "reason": "operator_verified",
        }
    ]
    ex = short_experiment(ticks=16, events=events)
    ex.input_profiles["A"]["rotation_vector_rad"] = [0, 0, 0]
    backend = FrozenArmMock(ex.body.arms, "left_arm")
    run_with_backend(monkeypatch, tmp_path, ex, backend)
    _, records = read_session(tmp_path / "session")
    ticks = [r for r in records if r["type"] == "tick"]
    left = [r["targets"]["left_arm"] for r in ticks]
    held = [i for i, t in enumerate(left) if t["decision"]["status"] == "HOLD"]
    assert held and min(held) < 12
    assert any("tracking_position_error" in t["decision"]["reason"] for t in left)
    assert all(
        "tracking_admittance" not in t
        for t in left[: min(held)]
        if t["command_result"]["outcome"] == "accepted"
    )
    assert all(
        t["command_result"]["outcome"] == "not_sent" for t in left[min(held) : 12]
    )
    assert all(
        t["targets"]["right_arm"]["command_result"]["outcome"] == "accepted"
        for t in ticks[:12]
    )
    baseline = left[12]
    assert baseline["lifecycle"]["rearm"] == "accepted"
    assert baseline["decision"]["delta_position_m"] == [0, 0, 0]
    assert baseline["command_result"]["outcome"] == "accepted"
    assert baseline["command"]["accepted_target"] == baseline["observed"]["pose"]
    assert left[13]["command_result"]["outcome"] == "accepted"


def test_boundary_admittance_still_holds_a_frozen_arm_without_progress(
    monkeypatch, tmp_path
):
    class BoundaryFrozenArmMock(FrozenArmMock):
        def send(self, target_id: str, target: Pose) -> SendResult:
            sent = super().send(target_id, target)
            if target_id == self.frozen and sent.accepted_target is not None:
                sent = replace(
                    sent,
                    evidence={
                        "batch_inspection": {
                            "motion_scaling": {
                                "original_reason": "tcp_outside_workspace_bounds",
                                "fraction": 0.5,
                            },
                            "arms": {
                                "left_arm": {
                                    "tcp_bounds": {
                                        "inside": False,
                                        "violations": [
                                            {"axis": "x", "limit": "maximum"}
                                        ],
                                        "workspace_escape": {"allowed": True},
                                    }
                                }
                            },
                        }
                    },
                )
            return sent

    ex = short_experiment(ticks=40)
    ex.input_profiles["A"]["translation_m"][0] = -abs(
        ex.input_profiles["A"]["translation_m"][0]
    )
    ex.input_profiles["A"]["rotation_vector_rad"] = [0, 0, 0]
    ex.config["operation_feel"] = {"enabled": False}
    ex.validate()
    backend = BoundaryFrozenArmMock(ex.body.arms, "left_arm")
    run_with_backend(monkeypatch, tmp_path, ex, backend)

    _, records = read_session(tmp_path / "session")
    ticks = [r for r in records if r["type"] == "tick"]
    left = [r["targets"]["left_arm"] for r in ticks]
    held = [i for i, t in enumerate(left) if t["decision"]["status"] == "HOLD"]

    assert held
    first_hold = min(held)
    assert first_hold < 30
    assert left[first_hold]["lifecycle"]["hold_reason"] == "tracking_progress_error"
    assert left[first_hold]["tracking_admittance"]["progress_timeout"]
    assert any(
        (target.get("tracking_admittance") or {}).get("applied")
        for target in left[:first_hold]
    )
    assert all(
        (target["tracking"].get("after_position_error_m") or 0.0) < 0.030
        for target in left[: first_hold + 1]
    )


def test_stale_or_unknown_state_clock_is_never_used_as_a_current_measurement(
    monkeypatch, tmp_path
):
    ex = short_experiment(ticks=5)
    backend = StaleMock(ex.body.arms)
    run_with_backend(monkeypatch, tmp_path, ex, backend)
    _, records = read_session(tmp_path / "session")
    ticks = [r for r in records if r["type"] == "tick"]
    for tick in ticks:
        for target in tick["targets"].values():
            assert target["decision"]["status"] == "HOLD"
            assert "stale_measurement" in target["decision"]["reason"]
            assert target["command_result"]["outcome"] == "not_sent"
            assert target["tracking"]["status"] == "stale"
    end = next(r for r in records if r["type"] == "episode_end")
    assert end["control_outcome"] == "held_or_rejected"


def test_rejected_send_is_distinct_from_unknown_and_not_sent(monkeypatch, tmp_path):
    class RejectRightMock(MockBackend):
        def send(self, target_id: str, target: Pose) -> SendResult:
            if target_id == "right_arm":
                return SendResult(None, "tcp_pose_xyzw", (), "rejected_by_test")
            return super().send(target_id, target)

    ex = short_experiment(ticks=4)
    backend = RejectRightMock(ex.body.arms)
    # This direct ControlEpisode path is exercised through run_session's normal lifecycle.
    from body_integration_toolkit import runtime

    def open_fake(experiment, backend_name, assets, **kwargs):
        backend._clock_id = kwargs.get("clock_id", backend._clock_id)
        backend._clock_epoch = kwargs.get("clock_epoch", backend._clock_epoch)
        return backend

    monkeypatch.setattr(runtime, "open_backend", open_fake)
    run_session(
        ex,
        ex.episodes,
        packets(ex, ex.episodes),
        tmp_path / "session",
        backend="mock",
        assets=ROOT / "models/xarm7",
    )
    _, records = read_session(tmp_path / "session")
    first = next(r for r in records if r["type"] == "tick")
    assert first["targets"]["left_arm"]["command_result"]["outcome"] == "accepted"
    right = first["targets"]["right_arm"]["command_result"]
    assert right["outcome"] == "rejected"
    assert right["reason"] == "rejected_by_test"
    second = [r for r in records if r["type"] == "tick"][1]
    assert second["targets"]["right_arm"]["command_result"]["outcome"] == "not_sent"
    assert "send_rejected" in second["targets"]["right_arm"]["decision"]["reason"]


def test_clearance_rejection_does_not_latch_and_operation_resumes(
    monkeypatch, tmp_path
):
    class ClearanceRejectMock(MockBackend):
        def __init__(self, arms, **kwargs):
            super().__init__(arms, **kwargs)
            self.rejects_remaining = 2

        def send(self, target_id: str, target: Pose) -> SendResult:
            if target_id == "right_arm" and self.rejects_remaining > 0:
                self.rejects_remaining -= 1
                return SendResult(None, "tcp_pose_xyzw", (), "path_clearance_violation")
            return super().send(target_id, target)

    ex = short_experiment(ticks=5)
    backend = ClearanceRejectMock(ex.body.arms)
    from body_integration_toolkit import runtime

    def open_fake(experiment, backend_name, assets, **kwargs):
        backend._clock_id = kwargs.get("clock_id", backend._clock_id)
        backend._clock_epoch = kwargs.get("clock_epoch", backend._clock_epoch)
        return backend

    monkeypatch.setattr(runtime, "open_backend", open_fake)
    run_session(
        ex,
        ex.episodes,
        packets(ex, ex.episodes),
        tmp_path / "session",
        backend="mock",
        assets=ROOT / "models/xarm7",
    )
    _, records = read_session(tmp_path / "session")
    ticks = [r for r in records if r["type"] == "tick"]
    right = [t["targets"]["right_arm"] for t in ticks]
    # The first two rejections are operational boundary information: the arm is
    # not latched, keeps issuing commands, and later sends are accepted again.
    assert right[0]["command_result"]["outcome"] == "rejected"
    assert right[0]["command_result"]["reason"] == "path_clearance_violation"
    assert right[1]["command_result"]["outcome"] == "rejected"
    assert all(t["decision"]["status"] != "HOLD" for t in right)
    assert right[2]["command_result"]["outcome"] == "accepted"
    assert right[3]["command_result"]["outcome"] == "accepted"


@pytest.mark.parametrize(
    "operational_reason",
    [
        "ik_no_convergence",
        "batch_not_evaluated_after_bounds_reject",
        "tcp_outside_workspace_bounds",
    ],
)
def test_ik_and_bounds_evaluations_do_not_latch_and_operation_resumes(
    monkeypatch, tmp_path, operational_reason
):
    class OperationalRejectMock(MockBackend):
        def __init__(self, arms, **kwargs):
            super().__init__(arms, **kwargs)
            self.rejects_remaining = 2

        def send(self, target_id: str, target: Pose) -> SendResult:
            if target_id == "right_arm" and self.rejects_remaining > 0:
                self.rejects_remaining -= 1
                return SendResult(None, "tcp_pose_xyzw", (), operational_reason)
            return super().send(target_id, target)

    ex = short_experiment(ticks=5)
    backend = OperationalRejectMock(ex.body.arms)
    run_with_backend(monkeypatch, tmp_path, ex, backend)

    _, records = read_session(tmp_path / "session")
    ticks = [r for r in records if r["type"] == "tick"]
    right = [t["targets"]["right_arm"] for t in ticks]
    assert right[0]["command_result"]["outcome"] == "rejected"
    assert right[0]["command_result"]["reason"] == operational_reason
    assert right[1]["command_result"]["outcome"] == "rejected"
    assert all(t["decision"]["status"] != "HOLD" for t in right)
    assert right[2]["command_result"]["outcome"] == "accepted"
    assert right[3]["command_result"]["outcome"] == "accepted"


def test_scaled_workspace_acceptance_does_not_wind_up_reference_on_reversal(
    monkeypatch, tmp_path
):
    class WorkspaceBoundaryMock(MockBackend):
        x_limit = 0.03

        def send(self, target_id: str, target: Pose) -> SendResult:
            if target.position[0] > self.x_limit:
                reference = self._targets[target_id]
                if reference.position[0] >= self.x_limit:
                    return SendResult(
                        None, "tcp_pose_xyzw", (), "tcp_outside_workspace_bounds"
                    )
                target = Pose(
                    (self.x_limit, target.position[1], target.position[2]),
                    target.quaternion_xyzw,
                )
            return super().send(target_id, target)

    ex = short_experiment(ticks=16)
    ex.config["episodes"][0]["active_targets"] = ["left_arm"]
    ex.validate()
    backend = WorkspaceBoundaryMock(ex.body.arms)
    run_with_backend(monkeypatch, tmp_path, ex, backend)

    _, records = read_session(tmp_path / "session")
    ticks = [r for r in records if r["type"] == "tick"]
    left = [t["targets"]["left_arm"] for t in ticks]
    rejected = [
        index
        for index, target in enumerate(left)
        if target["command_result"]["outcome"] == "rejected"
    ]
    assert rejected
    assert all(
        left[index]["command_result"]["reason"] == "tcp_outside_workspace_bounds"
        for index in rejected
    )
    assert all(t["decision"]["status"] != "HOLD" for t in left)
    assert left[rejected[0] + 1]["command_result"]["outcome"] == "accepted"

    limited_x = [t["decision"]["limited_target"]["position"][0] for t in left]
    accepted_x = [
        accepted["position"][0]
        if (accepted := t["command_result"]["accepted_target"]) is not None
        else None
        for t in left
    ]
    scaled_ticks = [
        index
        for index, (limited, accepted) in enumerate(zip(limited_x, accepted_x))
        if accepted is not None and accepted < limited
    ]
    assert scaled_ticks
    reference_x = left[0]["decision"]["reference"]["position"][0]
    for target, accepted in zip(left, accepted_x, strict=True):
        assert target["decision"]["reference"]["position"][0] == pytest.approx(
            reference_x
        )
        if accepted is not None:
            reference_x = accepted

    reversal = next(
        index
        for index, target in enumerate(left)
        if target["decision"]["delta_position_m"][0] < 0.0
    )
    assert reversal > 0
    current, previous = accepted_x[reversal], accepted_x[reversal - 1]
    assert current is not None and previous is not None
    assert current < previous


def test_mock_and_mujoco_share_the_explicit_lifecycle_and_capability_contract():
    pytest.importorskip("mujoco")
    from body_integration_toolkit.backends.sim.mujoco import MujocoBackend
    from body_integration_toolkit.bodies.configuration import load_body
    from tests.xarm_fixtures import checked_single_target_batch_inspector

    body = load_body(ROOT / "configs/bodies/dual_xarm7.yaml")
    arms = body.arms
    sim = MujocoBackend(
        arms,
        ROOT / "models/xarm7",
        batch_inspector=checked_single_target_batch_inspector,
        batch_safety_config=body.safety,
    )
    backends = [MockBackend(arms), sim]
    for backend in backends:
        arm = arms[0].id
        assert backend.lifecycle_state == "DISCONNECTED"
        assert (
            backend.send(arm, backend.observe()[arm].pose).reason
            == "backend_not_running"
        )
        capabilities = backend.capabilities()
        assert capabilities.per_target_hold is True
        assert capabilities.state_timing == "synchronous_logical"
        backend.connect()
        assert backend.lifecycle_state == "READY"
        backend.prepare()
        assert backend.lifecycle_state == "ARMED"
        assert (
            backend.send(arm, backend.observe()[arm].pose).reason
            == "backend_not_running"
        )
        backend.enable()
        assert backend.lifecycle_state == "RUNNING"
        target = backend.observe()[arm].pose
        assert backend.send(arm, target).accepted_target == target
        backend.hold((arm,), reason="test_hold")
        assert backend.send(arm, target).reason == "target_held:test_hold"
        backend.prepare((arm,))
        assert backend.send(arm, target).accepted_target == target
        backend.stop()
        assert backend.lifecycle_state == "STOPPED"
        assert backend.send(arm, target).reason == "backend_not_running"
        backend.disconnect()
        assert backend.lifecycle_state == "DISCONNECTED"
        backend.close()


def test_keyboard_interrupt_during_second_send_preserves_partial_tick_and_exit_type(
    monkeypatch, tmp_path
):
    class InterruptRightMock(MockBackend):
        def send(self, target_id: str, target: Pose) -> SendResult:
            if target_id == "right_arm":
                raise KeyboardInterrupt("operator interrupted send")
            return super().send(target_id, target)

    ex = short_experiment(ticks=4)
    backend = InterruptRightMock(ex.body.arms)
    with pytest.raises(KeyboardInterrupt, match="operator interrupted send"):
        run_with_backend(monkeypatch, tmp_path, ex, backend)
    session = tmp_path / "session"
    assert json.loads((session / "status.json").read_text())["status"] == "interrupted"
    rows = list(recover_records(session))
    tick = next(r for r in rows if r["type"] == "tick")
    left = tick["targets"]["left_arm"]["command_result"]
    assert left["outcome"] == "accepted" and left["accepted_target"] is not None
    right = tick["targets"]["right_arm"]["command_result"]
    assert right["outcome"] == "unknown"
    assert right["exception"]["type"] == "KeyboardInterrupt"
    assert tick["control_fault"]["operation"] == "send"


def test_keyboard_interrupt_primary_survives_compound_disconnect_failure(
    monkeypatch, tmp_path
):
    class InterruptDisconnectFailureMock(MockBackend):
        def __init__(self, arms):
            super().__init__(arms)
            self.disconnect_calls = 0

        def send(self, target_id: str, target: Pose) -> SendResult:
            if target_id == "right_arm":
                raise KeyboardInterrupt("operator interrupted send")
            return super().send(target_id, target)

        def disconnect(self):
            self.disconnect_calls += 1
            super().disconnect()
            raise RuntimeError("simulated interrupt cleanup failure")

    ex = short_experiment(ticks=4)
    backend = InterruptDisconnectFailureMock(ex.body.arms)
    with pytest.raises(KeyboardInterrupt, match="operator interrupted send") as raised:
        run_with_backend(monkeypatch, tmp_path, ex, backend)

    notes = "\n".join(raised.value.__notes__)
    assert "simulated interrupt cleanup failure" in notes
    assert backend.disconnect_calls == 1
    session = tmp_path / "session"
    receipt = json.loads((session / "status.json").read_text())
    assert receipt["status"] == "interrupted"
    assert "operator interrupted send" in receipt["reason"]
    tick = next(r for r in recover_records(session) if r["type"] == "tick")
    assert tick["targets"]["left_arm"]["command_result"]["outcome"] == "accepted"
    assert tick["targets"]["right_arm"]["command_result"]["outcome"] == "unknown"


def test_cleanup_stop_failure_still_disconnects_and_preserves_send_fault(
    monkeypatch, tmp_path
):
    class StopFailureMock(SendFailureMock):
        def __init__(self, arms):
            super().__init__(arms, "send")
            self.stop_calls = 0
            self.disconnect_calls = 0

        def stop(self):
            self.stop_calls += 1
            raise RuntimeError("simulated stop failure")

        def disconnect(self):
            self.disconnect_calls += 1
            super().disconnect()

    ex = short_experiment(ticks=4)
    backend = StopFailureMock(ex.body.arms)
    with pytest.raises(ControlExecutionError, match="simulated send link loss"):
        run_with_backend(monkeypatch, tmp_path, ex, backend)

    assert backend.stop_calls == 1
    assert backend.disconnect_calls == 1
    session = tmp_path / "session"
    assert json.loads((session / "status.json").read_text())["status"] == "invalid"
    rows = list(recover_records(session))
    tick = next(r for r in rows if r["type"] == "tick")
    assert tick["targets"]["left_arm"]["command_result"]["outcome"] == "accepted"
    assert tick["targets"]["right_arm"]["command_result"]["outcome"] == "unknown"
    assert tick["control_fault"]["operation"] == "send"


def test_send_fault_primary_survives_compound_stop_and_disconnect_failures(
    monkeypatch, tmp_path
):
    class CompoundFailureMock(SendFailureMock):
        def __init__(self, arms):
            super().__init__(arms, "send")
            self.stop_calls = 0
            self.disconnect_calls = 0

        def stop(self):
            self.stop_calls += 1
            raise RuntimeError("simulated compound stop failure")

        def disconnect(self):
            self.disconnect_calls += 1
            super().disconnect()
            raise RuntimeError("simulated compound disconnect failure")

    ex = short_experiment(ticks=4)
    backend = CompoundFailureMock(ex.body.arms)
    with pytest.raises(
        ControlExecutionError, match="simulated send link loss"
    ) as raised:
        run_with_backend(monkeypatch, tmp_path, ex, backend)

    notes = "\n".join(raised.value.__notes__)
    assert "simulated compound stop failure" in notes
    assert "simulated compound disconnect failure" in notes
    assert backend.stop_calls == 1
    assert backend.disconnect_calls == 1
    receipt = json.loads((tmp_path / "session" / "status.json").read_text())
    assert receipt["status"] == "invalid"
    assert "simulated send link loss" in receipt["reason"]
    rows = list(recover_records(tmp_path / "session"))
    tick = next(r for r in rows if r["type"] == "tick")
    assert tick["targets"]["left_arm"]["command_result"]["outcome"] == "accepted"
    assert tick["targets"]["right_arm"]["command_result"]["outcome"] == "unknown"


def test_lifecycle_normal_cleanup_attempts_disconnect_after_stop_failure():
    class CleanupFailureMock(MockBackend):
        def __init__(self, arms):
            super().__init__(arms)
            self.disconnect_calls = 0

        def stop(self):
            raise RuntimeError("simulated cleanup stop failure")

        def disconnect(self):
            self.disconnect_calls += 1
            super().disconnect()

    backend = CleanupFailureMock(short_experiment().body.arms)
    with (
        pytest.raises(RuntimeError, match="cleanup stop failure"),
        backend_lifecycle(backend),
    ):
        pass
    assert backend.disconnect_calls == 1
    assert backend.lifecycle_state == "DISCONNECTED"


def test_lifecycle_keyboard_interrupt_is_not_masked_by_cleanup_stop_failure():
    class CleanupFailureMock(MockBackend):
        def disconnect(self):
            self.disconnected = True
            super().disconnect()

        def stop(self):
            raise RuntimeError("simulated cleanup stop failure")

    backend = CleanupFailureMock(short_experiment().body.arms)
    with (
        pytest.raises(KeyboardInterrupt, match="operator stop"),
        backend_lifecycle(backend),
    ):
        raise KeyboardInterrupt("operator stop")
    assert backend.disconnected is True
    assert backend.lifecycle_state == "DISCONNECTED"


def test_measurement_status_rejects_unknown_epoch_and_nonmeasurement_origin():
    state = BodyState(
        Pose(),
        observed_time_ns=0,
        available_time_ns=0,
        clock_id="sim",
        clock_epoch=0,
        origin="simulated_measurement",
    )
    limits = {"max_measurement_age_ns": 10}
    assert measurement_status(state, 0, "sim", 0, limits)["fresh"]
    for mutated, reason in (
        (replace(state, clock_epoch=None), "measurement_epoch_unknown"),
        (replace(state, origin="accepted_target"), "measurement_origin_invalid"),
    ):
        result = measurement_status(mutated, 0, "sim", 0, limits)
        assert not result["fresh"]
        assert result["reason"] == reason


@pytest.mark.parametrize(
    "clock_fields",
    [{"clock_epoch": False}, {"observed_time_ns": False}, {"available_time_ns": False}],
)
def test_measurement_clock_does_not_coerce_a_boolean_to_zero(clock_fields):
    with pytest.raises(TypeError, match="requires an integer clock value"):
        BodyState(Pose(), **clock_fields)
