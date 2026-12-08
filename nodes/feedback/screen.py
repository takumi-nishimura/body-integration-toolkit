"""Participant screen feedback node.

Inputs ``camera_frame`` and ``body_state`` from the backend (or from a stimulus
node such as ``delay_a`` inserted in between); optional output ``feedback_ack``
with ``--ack``. Nothing in the control loop waits for this node, so omitting it
is a valid no-visual-feedback condition.

Usage::

    screen.py PARTICIPANT [--camera ID | --stereo LEFT,RIGHT]
              [--destination NAME] [--image-size WxH] [--headless] [--ack]

Each option falls back to BIT_FEEDBACK_PARTICIPANT, BIT_FEEDBACK_CAMERA,
BIT_FEEDBACK_STEREO, BIT_FEEDBACK_DESTINATION, BIT_FEEDBACK_IMAGE_SIZE,
BIT_FEEDBACK_HEADLESS and BIT_FEEDBACK_ACK.
"""

import os
import sys

from body_integration_toolkit.feedback.runner import (
    parse_feedback_args,
    run_screen_feedback_node,
)


def main() -> None:
    run_screen_feedback_node(
        parse_feedback_args(sys.argv[1:], os.environ, modality="screen")
    )


if __name__ == "__main__":
    main()
