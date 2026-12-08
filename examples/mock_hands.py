"""Exercise aperture and named-joint mappings without an arm or hand SDK."""

from body_integration_toolkit.backends.mock import MockHand
from body_integration_toolkit.bodies.hand import joint_input, trigger_input

if __name__ == "__main__":
    gripper = MockHand(())
    fingers = MockHand(("index", "thumb"))
    gripper.send(trigger_input(0.65))
    fingers.send(joint_input({"thumb": -0.2, "index": 0.4}))
    print("Gripper:", gripper.observe())
    print("Articulated hand:", fingers.observe())
