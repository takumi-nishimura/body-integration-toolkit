"""Participant HMD feedback node.

Inputs ``camera_frame`` (the ``head_left``/``head_right`` pair by default) and
``body_state``; optional output ``feedback_ack`` with ``--ack``. The Unity/OpenXR
transport is undecided (DESIGN 8.3), so without ``--headless`` the node stops
with ``XrRuntimeUnavailableError`` instead of silently showing nothing.

Usage::

    hmd.py PARTICIPANT [--stereo LEFT,RIGHT] [--destination NAME]
           [--headless] [--ack]

Each option falls back to the matching BIT_FEEDBACK_* environment variable.
"""

import os
import sys

from body_integration_toolkit.feedback.runner import (
    parse_feedback_args,
    run_hmd_feedback_node,
)


def main() -> None:
    run_hmd_feedback_node(parse_feedback_args(sys.argv[1:], os.environ, modality="hmd"))


if __name__ == "__main__":
    main()
