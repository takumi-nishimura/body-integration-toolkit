"""Controller contract shared by the standard fusion and future replacements."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeAlias, runtime_checkable

from ..contracts import Pose
from .weighted_fusion import Decision, Sample

__all__ = [
    "DEFAULT_CONTROLLER_TYPE",
    "DEFAULT_REFERENCE_MODE",
    "Controller",
    "ControllerConfig",
    "ControllerDecision",
    "Sample",
]

DEFAULT_CONTROLLER_TYPE = "weighted_fusion"
DEFAULT_REFERENCE_MODE = "previous_target"

ControllerDecision: TypeAlias = Decision
"""Serializable per-target decision; identical to the legacy fusion Decision.

Every field, including the frozen interval endpoints and their source records, can
be serialized with dataclasses.asdict, so records and fusion_candidate messages keep
their existing wire shape whichever controller produced them.
"""


@runtime_checkable
class Controller(Protocol):
    """Decide, constrain and settle commands for one target on one session clock.

    One instance owns exactly one controlled target. On every tick the caller passes
    the aligned participant samples for that target, the current participant
    weights and the observed body pose. propose() returns a ControllerDecision whose
    status is CANDIDATE (a new constrained target with a fresh command ID), PENDING
    (an earlier command is still awaiting confirmation), SKIPPED (an already
    committed logical tick) or HOLD (latched until reset()).

    acknowledge() settles the outstanding command with the target that was actually
    sent, or with None and an outcome when it was rejected, not sent or unknown.
    Only a matching acknowledgement may advance the reference. hold() latches an
    externally verified fault without discarding a pending result, reset() re-arms
    explicitly, and note_input_rebase() authorizes the next valid input generation of
    one participant as a calibration baseline.
    """

    def reset(self) -> None: ...

    def note_input_rebase(self, operator: str) -> None: ...

    def hold(self, reason: str) -> None: ...

    def acknowledge(
        self,
        command_id: int,
        sent_target: Pose | None,
        *,
        outcome: str | None = None,
        reason: str = "",
    ) -> bool: ...

    def propose(
        self,
        time_ns: int,
        samples: Mapping[str, Sample],
        weights: Mapping[str, float],
        measured: Pose | None,
        *,
        decision_ns: int | None = None,
    ) -> ControllerDecision: ...


@dataclass(frozen=True)
class ControllerConfig:
    """Select a controller implementation and its construction parameters.

    controller_type names a registered implementation and mode its reference mode.
    parameters carries the remaining implementation-specific keyword arguments,
    such as the step, rotation, age and interval limits of weighted fusion. Future
    controllers, for example adaptive weighting or a learned policy, use the same
    slots with their own type name, modes and parameters.
    """

    controller_type: str = DEFAULT_CONTROLLER_TYPE
    mode: str = DEFAULT_REFERENCE_MODE
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("controller_type", "mode"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Controller {name} must be a nonempty string")
        if "mode" in self.parameters:
            raise ValueError("Controller mode belongs in ControllerConfig.mode")
        object.__setattr__(self, "parameters", dict(self.parameters))

    @classmethod
    def from_control(
        cls,
        control: Mapping[str, Any],
        *,
        controller_type: str = DEFAULT_CONTROLLER_TYPE,
        mode_override: str | None = None,
    ) -> ControllerConfig:
        """Build a configuration from an experiment's expanded control mapping."""
        parameters = dict(control)
        mode = parameters.pop("mode", DEFAULT_REFERENCE_MODE)
        return cls(
            controller_type,
            mode if mode_override is None else mode_override,
            parameters,
        )

    def controller_kwargs(self) -> dict[str, Any]:
        """Return the keyword arguments used to construct one per-target instance."""
        return {"mode": self.mode, **self.parameters}
