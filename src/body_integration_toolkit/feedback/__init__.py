"""Participant-facing sensory feedback: screen, HMD and haptic presentation.

Importing this package never imports GLFW, MuJoCo, an XR runtime or dora; each
is loaded only when a concrete surface or node loop is opened.
"""

from .base import (
    Feedback,
    FeedbackConfig,
    FeedbackError,
    NullFeedback,
    PresentationReceipt,
    feedback_ack_payload,
)
from .haptic import (
    HapticChannelGate,
    HapticDeviceUnavailableError,
    HapticFeedback,
    HapticReceipt,
    HapticStimulus,
    MockHapticFeedback,
)
from .hmd import (
    HmdFeedback,
    HmdFeedbackConfig,
    NullXrAdapter,
    XrAdapter,
    XrRuntimeUnavailableError,
)
from .screen import (
    OverviewScreenFeedback,
    ScreenFeedback,
    ScreenFeedbackRuntime,
    open_screen_feedback,
)
from .stereo import StereoFrame, StereoFramePairer, StereoPairError

__all__ = [
    "Feedback",
    "FeedbackConfig",
    "FeedbackError",
    "HapticChannelGate",
    "HapticDeviceUnavailableError",
    "HapticFeedback",
    "HapticReceipt",
    "HapticStimulus",
    "HmdFeedback",
    "HmdFeedbackConfig",
    "MockHapticFeedback",
    "NullFeedback",
    "NullXrAdapter",
    "OverviewScreenFeedback",
    "PresentationReceipt",
    "ScreenFeedback",
    "ScreenFeedbackRuntime",
    "StereoFrame",
    "StereoFramePairer",
    "StereoPairError",
    "XrAdapter",
    "XrRuntimeUnavailableError",
    "feedback_ack_payload",
    "open_screen_feedback",
]
