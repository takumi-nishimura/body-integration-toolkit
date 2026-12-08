"""Runtime body backends: ``sim/`` (MuJoCo), ``real/`` (xArm) and ``mock``.

Heavy dependencies stay behind their subpackages: ``backends.sim`` needs the
``sim`` extra, ``backends.real`` imports vendor SDKs only on connect, and
``backends.server`` needs dora. This package root imports none of them.
"""

from .base import (
    BackendCapabilities,
    BackendLifecycle,
    BodyBackend,
    BodyState,
    HandBackend,
    SendResult,
    conforms_to_body_backend,
)
from .mock import MockBackend, MockHand
from .registry import (
    BACKEND_ALIASES,
    BACKEND_KINDS,
    canonical_backend_kind,
    open_backend,
)

__all__ = [
    "BACKEND_ALIASES",
    "BACKEND_KINDS",
    "BackendCapabilities",
    "BackendLifecycle",
    "BodyBackend",
    "BodyState",
    "HandBackend",
    "MockBackend",
    "MockHand",
    "SendResult",
    "canonical_backend_kind",
    "conforms_to_body_backend",
    "open_backend",
]
