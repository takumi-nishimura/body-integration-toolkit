import pytest

from body_integration_toolkit.backends.mock import MockHand
from body_integration_toolkit.bodies.hand import joint_input, trigger_input


def test_hands_can_exchange_operation_mapping_without_arm_control_changes():
    gripper = MockHand(())
    assert gripper.send(trigger_input(0.65)).values == (0.65,)
    fingers = MockHand(("index", "thumb"))
    observed = fingers.send(joint_input({"thumb": -0.2, "index": 0.4}))
    assert observed.joint_names == ("index", "thumb")
    assert observed.values == (0.4, -0.2)
    with pytest.raises(ValueError):
        fingers.send(trigger_input(0.65))
    with pytest.raises(ValueError):
        fingers.send(joint_input({"unmapped_finger": 0.6}))
    assert fingers.observe() == observed
