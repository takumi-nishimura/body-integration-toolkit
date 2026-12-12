"""Keyboard-driven absolute controller poses in the common torso frame."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from math import hypot, isfinite
from numbers import Real
from threading import Lock

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import Pose
from ..geometry import multiply
from ..workflow.sample_alignment import Sample

# Positive and negative keys for torso x (forward), y (left), and z (up).
_BANKS = {"left_arm": ("WS", "AD", "EQ"), "right_arm": ("IK", "JL", "OU")}
# Open and close keys for the optional independent gripper on each arm.
_GRIPPER_BANKS = {"left_arm": ("R", "F"), "right_arm": ("Y", "H")}
_KEYS = (
    {key for axes in _BANKS.values() for pair in axes for key in pair}
    | {key for pair in _GRIPPER_BANKS.values() for key in pair}
    | {"SHIFT"}
)


class KeyboardInput:
    """Sample two independent keyboard banks as a single operator for one trial.

    Each arm accumulates its own absolute pose. Keys held at the sampling instant
    translate it along torso axes, or rotate it about those axes while SHIFT is held.
    Each bank has the configured speed even on diagonals. Supply actual key-down
    and key-up transitions and call clear_held on focus loss.
    """

    def __init__(
        self,
        arm_ids: Iterable[str],
        *,
        operator_id: str = "A",
        linear_speed_m_s: float = 0.10,
        angular_speed_rad_s: float = 0.50,
        grippers: Iterable[str] = (),
        gripper_speed_fraction_s: float = 0.5,
        initial_opening_fractions: Mapping[str, float] | None = None,
    ) -> None:
        ids = tuple(arm_ids)
        if len(ids) != len(_BANKS) or not all(arm in ids for arm in _BANKS):
            raise ValueError("Expected exactly one left_arm and one right_arm")
        if not isinstance(operator_id, str) or not operator_id.strip():
            raise ValueError("operator_id must be a nonempty string")
        gripper_ids = tuple(grippers)
        if (
            len(set(gripper_ids)) != len(gripper_ids)
            or not set(gripper_ids).issubset(_GRIPPER_BANKS)
            or not isinstance(gripper_speed_fraction_s, Real)
            or isinstance(gripper_speed_fraction_s, bool)
            or not isfinite(gripper_speed_fraction_s)
            or gripper_speed_fraction_s <= 0
        ):
            raise ValueError(
                "Expected distinct configured grippers and a positive speed"
            )
        initial_openings = dict(initial_opening_fractions or {})
        if set(initial_openings) != set(gripper_ids) or not all(
            isfinite(value) and 0 <= value <= 1 for value in initial_openings.values()
        ):
            raise ValueError(
                "Initial gripper openings must cover each gripper within [0, 1]"
            )
        for speed in (linear_speed_m_s, angular_speed_rad_s):
            if (
                not isinstance(speed, Real)
                or isinstance(speed, bool)
                or not isfinite(speed)
                or speed <= 0
            ):
                raise ValueError("Keyboard speeds must be finite positive numbers")
        self._operator_id = operator_id
        self._linear_speed = linear_speed_m_s
        self._angular_speed = angular_speed_rad_s
        self._poses = {arm: Pose() for arm in _BANKS}
        self._gripper_speed = float(gripper_speed_fraction_s)
        self._openings = {
            arm: float(initial_openings.get(arm, 1.0)) for arm in gripper_ids
        }
        self._gripper_intents = dict.fromkeys(gripper_ids, "hold")
        self._held: set[str] = set()
        self._last_tick: int | None = None
        self._time_ns = 0
        self._lock = Lock()

    def handle_key(self, name: str, pressed: bool) -> None:
        """Update a case-insensitive key state. Repeated events are idempotent."""
        if not isinstance(name, str) or not isinstance(pressed, bool):
            raise TypeError("Expected a key name and a boolean pressed state")
        key = name.upper()
        if key in _KEYS:
            with self._lock:
                if pressed:
                    self._held.add(key)
                else:
                    self._held.discard(key)

    @staticmethod
    def is_input_key(name: str) -> bool:
        """Return whether a key belongs to the continuous motion/gripper banks."""
        return isinstance(name, str) and name.upper() in _KEYS

    def sync_held(self, states: Mapping[str, bool]) -> None:
        """Replace the continuous key state with a snapshot taken at one instant.

        GLFW exposes the physical state after draining its event queue. After an
        unobserved host gap that snapshot is the only reliable synchronization
        point: event edges inside the gap have no timestamps, while their final
        state is observable now. Missing keys are treated as released so a
        partial snapshot cannot resurrect a stale held key.
        """
        if not isinstance(states, Mapping):
            raise TypeError("Expected a mapping of key names to boolean states")
        with self._lock:
            self._held = {key for key in _KEYS if bool(states.get(key, False))}

    def clear_held(self) -> None:
        """Release both banks and SHIFT immediately, preserving accumulated poses."""
        with self._lock:
            self._held.clear()

    def status_text(self) -> str:
        """Describe the latched keys and active velocity in torso coordinates."""
        with self._lock:
            banks = []
            for arm, pairs in _BANKS.items():
                keys = [k for pair in pairs for k in pair if k in self._held]
                keys.extend(k for k in _GRIPPER_BANKS[arm] if k in self._held)
                label = f"{arm.removesuffix('_arm').title()} [{' '.join(keys) or '-'}]"
                if arm in self._openings:
                    label += f" grip {self._openings[arm]:.2f}"
                banks.append(label)
            mode = (
                f"Rotation {self._angular_speed:g} rad/s"
                if "SHIFT" in self._held
                else f"Translation {self._linear_speed:g} m/s"
            )
            return "    ".join([*banks, mode])

    def _advance_pose(self, arm: str, pose: Pose, seconds: float) -> Pose:
        direction = np.array(
            [
                int(pos in self._held) - int(neg in self._held)
                for pos, neg in _BANKS[arm]
            ]
        )
        length = hypot(*direction)
        if length == 0:
            return pose
        unit = direction / length
        if "SHIFT" in self._held:
            increment = Rotation.from_rotvec(unit * (self._angular_speed * seconds))
            orientation = multiply(increment, Rotation.from_quat(pose.quaternion_xyzw))
            return Pose(pose.position, tuple(orientation.as_quat()))
        position = np.asarray(pose.position) + unit * (self._linear_speed * seconds)
        return Pose(tuple(position), pose.quaternion_xyzw)

    def _advance_gripper(self, arm: str, seconds: float) -> None:
        if seconds == 0:
            # Intent describes the interval being closed. A zero-duration host
            # catch-up sample must not rewrite that evidence before any time
            # has actually elapsed under the new key state.
            return
        open_key, close_key = _GRIPPER_BANKS[arm]
        direction = int(open_key in self._held) - int(close_key in self._held)
        if direction > 0:
            self._gripper_intents[arm] = "open"
        elif direction < 0:
            self._gripper_intents[arm] = "close"
        else:
            self._gripper_intents[arm] = "hold"
        if direction:
            opening = self._openings[arm] + direction * self._gripper_speed * seconds
            self._openings[arm] = min(1.0, max(0.0, opening))

    def sample(
        self, *, tick: int, time_ns: int, period_ns: int, elapsed_ns: int | None = None
    ) -> dict:
        """Emit the scenario sample mapping for one logical tick on the session clock.

        The first tick seeds both identity poses. Each subsequent new tick
        integrates one nominal period by default. The live runner can supply
        the observed held interval on its monotonic host clock instead. A
        retry of the last tick returns its original poses and timestamps.
        """
        if type(tick) is not int or tick < 0:
            raise ValueError("tick must be a nonnegative integer")
        if type(time_ns) is not int or time_ns < 0:
            raise ValueError("time_ns must be a nonnegative integer")
        if type(period_ns) is not int or period_ns <= 0:
            raise ValueError("period_ns must be a positive integer")
        if elapsed_ns is None:
            elapsed_ns = period_ns
        elif type(elapsed_ns) is not int or elapsed_ns < 0:
            raise ValueError("elapsed_ns must be a nonnegative integer")
        with self._lock:
            if tick != self._last_tick:
                if self._last_tick is not None:
                    if tick < self._last_tick or time_ns <= self._time_ns:
                        raise ValueError("New ticks and session times must increase")
                    seconds = elapsed_ns / 1_000_000_000
                    self._poses = {
                        arm: self._advance_pose(arm, pose, seconds)
                        for arm, pose in self._poses.items()
                    }
                    for arm in self._openings:
                        self._advance_gripper(arm, seconds)
                self._last_tick = tick
                self._time_ns = time_ns
            output = {}
            for arm, pose in self._poses.items():
                sample = asdict(
                    Sample(
                        operator_id=self._operator_id,
                        source_epoch=0,
                        sequence=tick,
                        session_time_ns=self._time_ns,
                        available_time_ns=self._time_ns,
                        pose=pose,
                    )
                )
                if arm in self._openings:
                    open_key, close_key = _GRIPPER_BANKS[arm]
                    sample["gripper"] = {
                        "opening_fraction": self._openings[arm],
                        "unit": "fraction_of_xarm_gripper_driver_travel",
                        "convention": "1_open_0_closed",
                        "intent": self._gripper_intents[arm],
                        "rate_fraction_per_s": self._gripper_speed,
                        "keys": {"open": open_key, "close": close_key},
                    }
                output[arm] = {self._operator_id: sample}
            return output
