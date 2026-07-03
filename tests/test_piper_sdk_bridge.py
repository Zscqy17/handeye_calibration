import math

import numpy as np
from sensor_msgs.msg import JointState

from handeye_calibration_ros.piper_sdk_bridge import (
    command_to_sdk_values,
    euler_xyz_to_quaternion,
    piper_units_to_radians,
    radians_to_piper_units,
)


def test_joint_unit_conversion_round_trips_radians():
    radians = [0.0, 0.2, -1.3, 0.01, 1.2, -0.3]

    restored = [piper_units_to_radians(radians_to_piper_units(v)) for v in radians]

    assert np.allclose(restored, radians, atol=1e-5)


def test_command_to_sdk_values_maps_joint_names_speed_and_gripper():
    msg = JointState()
    msg.name = ['joint6', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'gripper']
    msg.position = [-0.3, 0.1, 0.2, -1.0, 0.0, 1.2, 0.01]
    msg.velocity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0]
    msg.effort = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]

    joints, gripper, speed, effort = command_to_sdk_values(msg, gripper_val_multiple=2)

    assert joints == [
        radians_to_piper_units(0.1),
        radians_to_piper_units(0.2),
        radians_to_piper_units(-1.0),
        radians_to_piper_units(0.0),
        radians_to_piper_units(1.2),
        radians_to_piper_units(-0.3),
    ]
    assert gripper == 20000
    assert speed == 30
    assert effort == 500


def test_command_to_sdk_values_clips_speed_and_effort():
    msg = JointState()
    msg.name = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper']
    msg.position = [0.0] * 7
    msg.velocity = [0.0] * 6 + [250.0]
    msg.effort = [0.0] * 6 + [0.1]

    _, _, speed, effort = command_to_sdk_values(msg)

    assert speed == 100
    assert effort == 500


def test_euler_xyz_to_quaternion_identity():
    q = euler_xyz_to_quaternion(0.0, 0.0, 0.0)

    assert np.allclose(q, [0.0, 0.0, 0.0, 1.0])


def test_euler_xyz_to_quaternion_pitch_90deg():
    q = euler_xyz_to_quaternion(0.0, math.pi / 2, 0.0)

    assert np.allclose(q, [0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)])
