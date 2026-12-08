"""Explicit name-to-implementation resolution for controllers."""

from __future__ import annotations

from typing import Any

from .base import Controller, ControllerConfig
from .weighted_fusion import WEIGHTED_FUSION, WeightedFusion

__all__ = ["controller_types", "create_controller", "resolve_controller_type"]

_CONTROLLERS: dict[str, type[WeightedFusion]] = {WEIGHTED_FUSION: WeightedFusion}


def controller_types() -> tuple[str, ...]:
    """Return the registered controller type names in a stable order."""
    return tuple(sorted(_CONTROLLERS))


def resolve_controller_type(controller_type: str) -> type[WeightedFusion]:
    """Return the per-target class for a name, rejecting unknown names explicitly."""
    try:
        return _CONTROLLERS[controller_type]
    except (KeyError, TypeError):
        raise ValueError(
            f"Unknown controller type {controller_type!r}; "
            f"expected one of {', '.join(controller_types())}"
        ) from None


def create_controller(config: ControllerConfig, **overrides: Any) -> Controller:
    """Construct one per-target controller; overrides replace configured parameters."""
    if "mode" in overrides:
        raise ValueError("Override the reference mode through ControllerConfig.mode")
    controller_class = resolve_controller_type(config.controller_type)
    return controller_class(**{**config.controller_kwargs(), **overrides})
