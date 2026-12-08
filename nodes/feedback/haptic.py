"""Participant haptic feedback node.

Inputs ``haptic_stimulus`` (force, vibration and contact kept as separate kinds)
and ``body_state``; optional output ``feedback_ack`` with ``--ack``. Each
stimulus is applied only while live on ``--clock-id`` and cancelled on expiry.
No device driver is selected yet (DESIGN 8.4), so ``--headless`` records the
stimuli on a mock device and anything else stops with an explicit error.

Usage::

    haptic.py PARTICIPANT [--clock-id ID] [--headless] [--ack]

Each option falls back to the matching BIT_FEEDBACK_* environment variable.
"""

import os
import sys

from body_integration_toolkit.feedback.runner import (
    parse_feedback_args,
    run_haptic_feedback_node,
)


def main() -> None:
    run_haptic_feedback_node(
        parse_feedback_args(sys.argv[1:], os.environ, modality="haptic")
    )


if __name__ == "__main__":
    main()
