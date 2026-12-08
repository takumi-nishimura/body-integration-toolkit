"""A lagged Cartesian mock with independent send acknowledgement and observation."""

from collections.abc import Sequence
from math import exp

import numpy as np
from scipy.spatial.transform import Rotation

from ..bodies.hand import (
    HandCommand,
    HandSendResult,
    HandState,
    approximate_xarm_hand_state,
    joint_input,
    trigger_input,
)
from ..contracts import Arm, ArmCommandResult, BatchSendResult
from ..geometry import compose, multiply
from .base import BackendCapabilities, BackendLifecycle, BodyState, Pose, SendResult
from .batch import (
    control_exception_payload,
    not_sent_arm_result,
    validated_arm_commands,
)


class MockHand:
    """An instantaneous device-free hand that echoes accepted commands."""

    def __init__(self, joint_names: tuple[str, ...]):
        if len(set(joint_names)) != len(joint_names):
            raise ValueError("Duplicate hand joint name")
        self.joint_names = joint_names
        self._state = (
            joint_input(dict.fromkeys(joint_names, 0.0))
            if joint_names
            else trigger_input(0.0)
        )

    def send(self, command: HandCommand) -> HandCommand:
        if command.space != self._state.space or set(command.joint_names) != set(
            self.joint_names
        ):
            raise ValueError("Command does not match this hand's capabilities")
        if self.joint_names:
            by_name = dict(zip(command.joint_names, command.values, strict=True))
            command = joint_input({name: by_name[name] for name in self.joint_names})
        self._state = command
        return command

    def observe(self) -> HandCommand:
        return self._state


class MockBackend:
    def __init__(
        self,
        arms: Sequence[Arm],
        *,
        clock_id: str = "simulation_tick",
        clock_epoch: int = 0,
    ) -> None:
        self._states = {a.id: compose(a.mount, Pose((0, 0, 0.2))) for a in arms}
        self._targets = dict(self._states)
        self._clock_id = clock_id
        self._clock_epoch = clock_epoch
        self._time_ns = 0
        self._lifecycle = BackendLifecycle(tuple(self._states))
        self._hands = {arm.id: MockHand(()) for arm in arms if arm.gripper is not None}
        for hand in self._hands.values():
            hand.send(trigger_input(1.0))

    @property
    def lifecycle_state(self) -> str:
        return self._lifecycle.state

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            ("tcp_pose_xyzw",),
            ("tcp_pose_xyzw",),
            "synchronous_logical",
            "hold_current_position",
            True,
            "explicit_prepare_from_fresh_measurement",
        )

    def connect(self) -> None:
        self._lifecycle.connect()

    def prepare(self, target_ids=None) -> None:
        self._lifecycle.prepare(target_ids)

    def enable(self, target_ids=None) -> None:
        self._lifecycle.enable(target_ids)

    def hold(self, target_ids=None, *, reason: str) -> None:
        selected = self._lifecycle.hold(target_ids, reason=reason)
        for target in selected:
            self._targets[target] = self._states[target]

    def stop(self) -> None:
        self._lifecycle.stop()

    def fault(self, reason: str) -> None:
        self._lifecycle.fault(reason)

    def disconnect(self) -> None:
        self._lifecycle.disconnect()

    def _state(self, pose: Pose) -> BodyState:
        return BodyState(
            pose,
            observed_time_ns=self._time_ns,
            available_time_ns=self._time_ns,
            clock_id=self._clock_id,
            clock_epoch=self._clock_epoch,
            origin="simulated_measurement",
        )

    def observe(self) -> dict[str, BodyState]:
        return {arm: self._state(pose) for arm, pose in self._states.items()}

    def send(self, target_id: str, target: Pose) -> SendResult:
        if target_id not in self._states:
            return SendResult(None, "tcp_pose_xyzw", (), "unknown_target")
        if self.lifecycle_state != "RUNNING":
            return SendResult(None, "tcp_pose_xyzw", (), "backend_not_running")
        if target_id in self._lifecycle.target_holds:
            reason = self._lifecycle.target_holds[target_id]
            return SendResult(None, "tcp_pose_xyzw", (), f"target_held:{reason}")
        self._targets[target_id] = target
        return SendResult(
            target, "tcp_pose_xyzw", (*target.position, *target.quaternion_xyzw)
        )

    def send_batch(self, commands) -> BatchSendResult:
        """Write a prepared batch in order and stop after the first failure."""
        items = validated_arm_commands(commands)
        results: list[ArmCommandResult] = []
        aborted = False
        abort_reason = ""
        for command in items:
            if aborted:
                results.append(not_sent_arm_result(command, abort_reason))
                continue
            try:
                sent = self.send(command.target_id, command.target)
            except BaseException as exc:  # noqa: BLE001
                reason = type(exc).__name__
                payload = control_exception_payload(exc)
                results.append(
                    ArmCommandResult(
                        command.target_id,
                        command.command_id,
                        "unknown",
                        reason,
                        None,
                        payload,
                        attempted=True,
                    )
                )
                aborted = True
                abort_reason = "batch_aborted_after_unknown_write"
                continue
            if sent.accepted_target is not None:
                results.append(
                    ArmCommandResult(
                        command.target_id,
                        command.command_id,
                        "accepted",
                        sent.reason,
                        sent,
                        attempted=True,
                    )
                )
                continue
            results.append(
                ArmCommandResult(
                    command.target_id,
                    command.command_id,
                    "rejected",
                    sent.reason,
                    sent,
                    attempted=True,
                )
            )
            aborted = True
            abort_reason = "batch_aborted_after_rejected_write"
        evidence = {
            "batch_dispatch": "mock_ordered_write",
            "submitted_targets": [command.target_id for command in items],
        }
        return BatchSendResult(tuple(results), True, "", evidence)

    def observe_hands(self) -> dict[str, HandState]:
        return {
            arm: approximate_xarm_hand_state(
                hand.observe().values[0],
                observed_time_ns=self._time_ns,
                available_time_ns=self._time_ns,
                clock_id=self._clock_id,
                clock_epoch=self._clock_epoch,
            )
            for arm, hand in self._hands.items()
        }

    def send_hand(self, target_id: str, command: HandCommand) -> HandSendResult:
        hand = self._hands.get(target_id)
        if hand is None:
            return HandSendResult(
                None,
                "opening_fraction",
                (),
                "mock_opening_fraction",
                (),
                "unknown_target",
            )
        if self.lifecycle_state != "RUNNING":
            return HandSendResult(
                None,
                "opening_fraction",
                (),
                "mock_opening_fraction",
                (),
                "backend_not_running",
            )
        if target_id in self._lifecycle.target_holds:
            reason = self._lifecycle.target_holds[target_id]
            return HandSendResult(
                None,
                "opening_fraction",
                (),
                "mock_opening_fraction",
                (),
                f"target_held:{reason}",
            )
        applied = hand.send(command)
        return HandSendResult(
            applied,
            applied.space,
            applied.values,
            "mock_opening_fraction",
            applied.values,
        )

    def advance(self, dt_ns: int) -> None:
        if dt_ns <= 0:
            raise ValueError("The mock time must advance")
        if self.lifecycle_state not in {"READY", "ARMED", "RUNNING", "HOLD"}:
            raise ValueError(f"The mock cannot advance while {self.lifecycle_state}")
        alpha = 1.0 - exp(-dt_ns / 40_000_000)
        for arm, target in self._targets.items():
            current = self._states[arm]
            position = (1 - alpha) * np.asarray(current.position) + alpha * np.asarray(
                target.position
            )
            actual = Rotation.from_quat(current.quaternion_xyzw)
            delta = multiply(Rotation.from_quat(target.quaternion_xyzw), actual.inv())
            updated = multiply(Rotation.from_rotvec(alpha * delta.as_rotvec()), actual)
            self._states[arm] = Pose(tuple(position), tuple(updated.as_quat()))
        self._time_ns += dt_ns

    def close(self) -> None:
        self.disconnect()
