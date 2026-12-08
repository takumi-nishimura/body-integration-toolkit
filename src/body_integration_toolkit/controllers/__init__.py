"""Controller contract, the standard WeightedFusion and controller resolution.

The dora orchestration lives in body_integration_toolkit.controllers.runner and is
imported explicitly by controller nodes.
"""

from .base import (
    DEFAULT_CONTROLLER_TYPE,
    DEFAULT_REFERENCE_MODE,
    Controller,
    ControllerConfig,
    ControllerDecision,
    Sample,
)
from .registry import controller_types, create_controller, resolve_controller_type
from .weighted_fusion import WEIGHTED_FUSION, WeightedFusion

__all__ = [
    "DEFAULT_CONTROLLER_TYPE",
    "DEFAULT_REFERENCE_MODE",
    "WEIGHTED_FUSION",
    "Controller",
    "ControllerConfig",
    "ControllerDecision",
    "Sample",
    "WeightedFusion",
    "controller_types",
    "create_controller",
    "resolve_controller_type",
]
