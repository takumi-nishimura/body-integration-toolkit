"""Fixed-input ControlEpisode snapshots captured before splitting ``step()``.

The scenarios are intentionally direct, deterministic and small.  Each fixture stores
only causally significant control fields, backend operation order and episode-level
command accounting; host wall-clock timing is excluded.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path

from body_integration_toolkit.backends.mock import MockBackend
from body_integration_toolkit.bodies.hand import (
    XARM_GRIPPER_OPENING_CONVENTION,
    XARM_GRIPPER_OPENING_UNIT,
)
from body_integration_toolkit.contracts import Pose, SendResult
from body_integration_toolkit.runtime import ControlEpisode, backend_lifecycle
from body_integration_toolkit.scenario import Experiment, frames
from tests.control_compare import control_sequence, first_control_difference

ROOT = Path(__file__).resolve().parents[1]
DUAL = ROOT / "configs/experiments/dual_xarm7_demo.yaml"
FIXTURE_DIR = Path(__file__).parent / "control_episode_pre_split"


def legacy_20ms(ex):
    ex.config["period_ns"] = 20_000_000
    ex.config["controller"].update(
        max_age_ns=40_000_000,
        max_interval_ns=60_000_000,
        max_rotation_rad=0.2,
        max_step_m=0.008,
    )
    return ex


class TracingMockBackend(MockBackend):
    """Mock backend with a deterministic log of public control operations."""

    def __init__(self, arms, **kwargs) -> None:
        super().__init__(arms, **kwargs)
        self.operation_log: list[dict] = []

    def _traced(
        self,
        operation: str,
        details: dict,
        invoke: Callable,
        describe: Callable | None = None,
    ):
        entry = {"operation": operation, **details}
        try:
            value = invoke()
        except BaseException as exc:
            self.operation_log.append(
                {
                    **entry,
                    "result": "exception",
                    "exception_type": type(exc).__name__,
                }
            )
            raise
        payload = describe(value) if describe is not None else {}
        self.operation_log.append({**entry, "result": "returned", **payload})
        return value

    @staticmethod
    def _ids(target_ids) -> list[str] | None:
        return None if target_ids is None else list(target_ids)

    @staticmethod
    def _send_description(result: SendResult) -> dict:
        return {
            "outcome": "accepted" if result.accepted_target is not None else "rejected",
            "reason": result.reason,
        }

    @staticmethod
    def _hand_description(result) -> dict:
        return {
            "outcome": "accepted"
            if result.accepted_command is not None
            else "rejected",
            "reason": result.reason,
        }

    def connect(self) -> None:
        invoke = super().connect
        self._traced("connect", {}, invoke)

    def prepare(self, target_ids=None) -> None:
        invoke = super().prepare
        self._traced(
            "prepare", {"target_ids": self._ids(target_ids)}, lambda: invoke(target_ids)
        )

    def enable(self, target_ids=None) -> None:
        invoke = super().enable
        self._traced(
            "enable", {"target_ids": self._ids(target_ids)}, lambda: invoke(target_ids)
        )

    def hold(self, target_ids=None, *, reason: str) -> None:
        invoke = super().hold
        self._traced(
            "hold",
            {"target_ids": self._ids(target_ids), "reason": reason},
            lambda: invoke(target_ids, reason=reason),
        )

    def stop(self) -> None:
        invoke = super().stop
        self._traced("stop", {}, invoke)

    def fault(self, reason: str) -> None:
        invoke = super().fault
        self._traced("fault", {"reason": reason}, lambda: invoke(reason))

    def disconnect(self) -> None:
        invoke = super().disconnect
        self._traced("disconnect", {}, invoke)

    def _observe_impl(self):
        return super().observe()

    def observe(self):
        return self._traced("observe", {}, self._observe_impl)

    def _observe_hands_impl(self):
        return super().observe_hands()

    def observe_hands(self):
        return self._traced("observe_hands", {}, self._observe_hands_impl)

    def _advance_impl(self, dt_ns: int) -> None:
        super().advance(dt_ns)

    def advance(self, dt_ns: int) -> None:
        self._traced("advance", {"dt_ns": dt_ns}, lambda: self._advance_impl(dt_ns))

    def _send_impl(self, target_id: str, target: Pose) -> SendResult:
        return super().send(target_id, target)

    def send(self, target_id: str, target: Pose) -> SendResult:
        return self._traced(
            "send",
            {"target_id": target_id},
            lambda: self._send_impl(target_id, target),
            self._send_description,
        )

    def _send_hand_impl(self, target_id: str, command):
        return super().send_hand(target_id, command)

    def send_hand(self, target_id: str, command):
        return self._traced(
            "send_hand",
            {"target_id": target_id},
            lambda: self._send_hand_impl(target_id, command),
            self._hand_description,
        )


class RightSendFailureBackend(TracingMockBackend):
    def _send_impl(self, target_id: str, target: Pose) -> SendResult:
        if target_id == "right_arm":
            raise RuntimeError("fixed right-arm transport failure")
        return super()._send_impl(target_id, target)


class RightSendRejectionBackend(TracingMockBackend):
    def _send_impl(self, target_id: str, target: Pose) -> SendResult:
        if target_id == "right_arm":
            return SendResult(None, "tcp_pose_xyzw", (), "fixed_right_rejection")
        return super()._send_impl(target_id, target)


class ObserveFailureBackend(TracingMockBackend):
    def __init__(self, arms, *, fail_at: int, **kwargs) -> None:
        super().__init__(arms, **kwargs)
        self.fail_at = fail_at
        self.observations = 0

    def _observe_impl(self):
        self.observations += 1
        if self.observations == self.fail_at:
            raise RuntimeError(f"fixed observe failure {self.fail_at}")
        return super()._observe_impl()


class FrozenLeftBackend(TracingMockBackend):
    def _advance_impl(self, dt_ns: int) -> None:
        fixed = self._states["left_arm"]
        super()._advance_impl(dt_ns)
        self._states["left_arm"] = fixed


def fixed_experiment(ticks: int, events=(), tracking: dict | None = None):
    ex = legacy_20ms(Experiment.load(DUAL))
    episode = copy.deepcopy(ex.episodes[0])
    episode.update(
        id="pre_split_fixed", active_targets=list(ex.arm_ids), weights={"A": 1}
    )
    episode.pop("weight_changes", None)
    if events:
        episode["events"] = list(events)
    else:
        episode.pop("events", None)
    ex.config["ticks_per_episode"] = ticks
    ex.config["episodes"] = [episode]
    if tracking is not None:
        ex.config["tracking"] = tracking
    ex.validate()
    return ex, episode


def backend_for(ex: Experiment, backend_type=TracingMockBackend, **kwargs):
    return backend_type(
        ex.body.arms,
        clock_id=ex.session_clock_id,
        clock_epoch=0,
        **kwargs,
    )


def run_fixed_episode(
    ex: Experiment,
    episode: dict,
    body: TracingMockBackend,
    *,
    mutate=None,
    tick_limit: int | None = None,
) -> dict:
    trial = ControlEpisode(
        ex,
        dict(ex.control_parameters),
        clock_id=ex.session_clock_id,
        clock_epoch=0,
    )
    records = []
    with backend_lifecycle(body) as active:
        active.enable()
        for index, frame in enumerate(frames(ex, episode)):
            if tick_limit is not None and index >= tick_limit:
                break
            if mutate is not None:
                frame = mutate(frame)
            records.append(trial.step(frame, active))
    return {
        "records": records,
        "operations": copy.deepcopy(body.operation_log),
        "episode_outcome": trial.outcome(),
        "command_totals": {
            "commands": trial.commands,
            "rejected": trial.rejected,
            "unknown": trial.unknown,
        },
    }


def add_fixed_gripper_input(frame: dict) -> dict:
    for arm, direction in (("left_arm", -1.0), ("right_arm", 1.0)):
        opening = min(1.0, max(0.0, 0.5 + direction * 0.1 * (frame["tick"] + 1)))
        frame["samples"][arm]["A"]["gripper"] = {
            "opening_fraction": opening,
            "unit": XARM_GRIPPER_OPENING_UNIT,
            "convention": XARM_GRIPPER_OPENING_CONVENTION,
            "intent": "close" if direction < 0 else "open",
            "rate_fraction_per_s": 0.5,
            "keys": ["fixed"],
        }
    return frame


def capture_scenarios() -> dict[str, dict]:
    scenarios = {}

    ex, episode = fixed_experiment(ticks=3)
    scenarios["normal"] = run_fixed_episode(ex, episode, backend_for(ex))

    ex, episode = fixed_experiment(ticks=3)
    scenarios["partial_send_failure"] = run_fixed_episode(
        ex,
        episode,
        backend_for(ex, RightSendFailureBackend),
        tick_limit=1,
    )

    ex, episode = fixed_experiment(ticks=3)
    scenarios["send_rejection_then_not_sent"] = run_fixed_episode(
        ex,
        episode,
        backend_for(ex, RightSendRejectionBackend),
        tick_limit=2,
    )

    ex, episode = fixed_experiment(ticks=3)
    scenarios["observe_before_failure"] = run_fixed_episode(
        ex,
        episode,
        backend_for(ex, ObserveFailureBackend, fail_at=1),
        tick_limit=1,
    )

    ex, episode = fixed_experiment(ticks=3)
    scenarios["observe_after_failure"] = run_fixed_episode(
        ex,
        episode,
        backend_for(ex, ObserveFailureBackend, fail_at=2),
        tick_limit=1,
    )

    events = [
        {
            "tick": 3,
            "kind": "rearm",
            "targets": ["left_arm"],
            "reason": "operator_verified",
        }
    ]
    tracking = {
        "max_position_error_m": 0.005,
        "max_orientation_error_rad": 100.0,
    }
    ex, episode = fixed_experiment(ticks=5, events=events, tracking=tracking)
    scenarios["hold_then_rearm"] = run_fixed_episode(
        ex,
        episode,
        backend_for(ex, FrozenLeftBackend),
    )

    ex, episode = fixed_experiment(ticks=3)
    scenarios["explicit_hand_input"] = run_fixed_episode(
        ex,
        episode,
        backend_for(ex),
        mutate=add_fixed_gripper_input,
    )

    return scenarios


def _jsonable(value):
    return json.loads(json.dumps(value))


def capture_fixture_payloads() -> dict[str, dict]:
    return {
        name: {
            "schema_version": 1,
            "control_sequence": _jsonable(control_sequence(result["records"])),
            "operations": _jsonable(result["operations"]),
            "episode_outcome": _jsonable(result["episode_outcome"]),
            "command_totals": _jsonable(result["command_totals"]),
        }
        for name, result in capture_scenarios().items()
    }


def write_fixtures(directory: Path = FIXTURE_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, payload in capture_fixture_payloads().items():
        (directory / f"{name}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )


def load_fixtures(directory: Path = FIXTURE_DIR) -> dict[str, dict]:
    return {
        path.stem: json.loads(path.read_text())
        for path in sorted(directory.glob("*.json"))
    }


def test_fixed_control_sequences_match_pre_split_snapshots():
    expected = load_fixtures()
    actual = capture_fixture_payloads()
    assert set(actual) == set(expected)
    for name in sorted(actual):
        difference = first_control_difference(
            expected[name]["control_sequence"], actual[name]["control_sequence"]
        )
        assert difference is None, f"{name}: {difference}"
        assert actual[name]["operations"] == expected[name]["operations"], name
        assert actual[name]["episode_outcome"] == expected[name]["episode_outcome"], (
            name
        )
        assert actual[name]["command_totals"] == expected[name]["command_totals"], name
