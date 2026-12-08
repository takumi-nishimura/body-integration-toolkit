"""Hand command and state contracts plus the static xArm gripper geometry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

XARM_GRIPPER_MODEL = "ufactory_xarm_gripper"
XARM_GRIPPER_DRIVER_TRAVEL_RAD = 0.85
XARM_GRIPPER_CTRL_RANGE = (0.0, 255.0)
XARM_GRIPPER_OPEN_PAD_CENTER_DISTANCE_M = 0.092924
XARM_GRIPPER_CLOSED_PAD_CENTER_DISTANCE_M = 0.00564045063423628
XARM_GRIPPER_PAD_THICKNESS_M = 0.004
XARM_GRIPPER_OPENING_UNIT = "fraction_of_xarm_gripper_driver_travel"
XARM_GRIPPER_OPENING_CONVENTION = "1_open_0_closed"


def xarm_ctrl_for_opening(opening_fraction: float) -> float:
    """Map one normalized opening to the upstream actuator command count."""
    trigger_input(opening_fraction)
    lower, upper = XARM_GRIPPER_CTRL_RANGE
    return lower + (1.0 - opening_fraction) * (upper - lower)


@dataclass(frozen=True)
class HandState:
    """Measured one-DOF gripper opening with explicit SI and normalized units.

    opening_fraction follows the xArm driver-travel convention: one is the open
    travel endpoint and zero is the closed travel endpoint. jaw_opening_m is the
    geometric gap between the opposing inner pad faces, not the actuator travel.
    """

    opening_fraction: float
    jaw_opening_m: float
    pad_center_distance_m: float
    driver_positions_rad: tuple[float, ...] = ()
    observed_time_ns: int | None = None
    available_time_ns: int | None = None
    clock_id: str | None = None
    clock_epoch: int | None = None
    origin: str = "simulated_measurement"

    def __post_init__(self) -> None:
        values = (
            self.opening_fraction,
            self.jaw_opening_m,
            self.pad_center_distance_m,
            *self.driver_positions_rad,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("Nonfinite hand state")
        if not 0 <= self.opening_fraction <= 1:
            raise ValueError("Observed opening fraction must be within travel")
        object.__setattr__(
            self,
            "driver_positions_rad",
            tuple(float(v) for v in self.driver_positions_rad),
        )


@dataclass(frozen=True)
class HandSendResult:
    """Local acknowledgement for a hand command and the applied actuator values."""

    accepted_command: HandCommand | None
    command_space: str
    sent_values: tuple[float, ...]
    actuator_space: str
    actuator_values: tuple[float, ...]
    reason: str = ""
    # No actuator write has occurred. Resubmit the desired opening on a later tick.
    retry_at_physics_ns: int | None = None


def approximate_xarm_hand_state(
    opening_fraction: float,
    *,
    observed_time_ns: int | None = None,
    available_time_ns: int | None = None,
    clock_id: str | None = None,
    clock_epoch: int | None = None,
) -> HandState:
    """Return the mock's linear geometric approximation for one xArm opening."""
    trigger_input(opening_fraction)
    center = XARM_GRIPPER_CLOSED_PAD_CENTER_DISTANCE_M + opening_fraction * (
        XARM_GRIPPER_OPEN_PAD_CENTER_DISTANCE_M
        - XARM_GRIPPER_CLOSED_PAD_CENTER_DISTANCE_M
    )
    return HandState(
        opening_fraction,
        max(0.0, center - XARM_GRIPPER_PAD_THICKNESS_M),
        center,
        ((1.0 - opening_fraction) * XARM_GRIPPER_DRIVER_TRAVEL_RAD,) * 2,
        observed_time_ns=observed_time_ns,
        available_time_ns=available_time_ns,
        clock_id=clock_id,
        clock_epoch=clock_epoch,
    )


@dataclass(frozen=True)
class HandCommand:
    space: str
    joint_names: tuple[str, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in self.values):
            raise ValueError("Nonfinite hand command")
        if self.space == "opening_fraction":
            if (
                self.joint_names
                or len(self.values) != 1
                or not 0 <= self.values[0] <= 1
            ):
                raise ValueError(
                    "Opening must be a single fraction between zero and one"
                )
        elif self.space == "joint_position_rad":
            if (
                not self.joint_names
                or len(set(self.joint_names)) != len(self.joint_names)
                or len(self.values) != len(self.joint_names)
            ):
                raise ValueError("Expected one value for each named hand joint")
        else:
            raise ValueError(f"Unknown hand command space {self.space}")


def trigger_input(opening: float) -> HandCommand:
    return HandCommand("opening_fraction", (), (opening,))


def joint_input(positions_rad: Mapping[str, float]) -> HandCommand:
    return HandCommand(
        "joint_position_rad", tuple(positions_rad), tuple(positions_rad.values())
    )
