import json
import numpy as np
import pytest
from sensor_msgs.msg import JointState
from handeye_calibration_ros.auto_calibration import (
    AutoCalibWaypoint,
    DEFAULT_ZERO_JOINT_NAMES,
    DEFAULT_ZERO_JOINT_POSITIONS,
    JOINTS_ZERO_REFERENCE_END_POSE,
    joint_error,
    joints_reached,
    make_joint_command,
    make_zero_joint_waypoint,
    waypoint_from_dict,
    waypoint_to_dict,
)
from handeye_calibration_ros.pose_math import PoseData


def make_pose():
    return PoseData.from_position_orientation([0.1, 0.2, 0.3], [0, 0, 0, 1])


def test_waypoint_round_trips_through_json_dict():
    waypoint = AutoCalibWaypoint(
        name='P01',
        joint_names=['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper'],
        joint_positions=[0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.0],
        end_pose=make_pose(),
        created_at='2026-06-30T20:00:00+08:00',
    )

    restored = waypoint_from_dict(json.loads(json.dumps(waypoint_to_dict(waypoint))))

    assert restored.name == 'P01'
    assert restored.joint_names == waypoint.joint_names
    assert np.allclose(restored.joint_positions, waypoint.joint_positions)
    assert np.allclose(restored.end_pose.translation, [0.1, 0.2, 0.3])


def test_joint_error_maps_by_joint_name_and_uses_first_six_joints():
    max_error, errors = joint_error(
        ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper'],
        [0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.7],
        ['joint6', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'gripper'],
        [0.49, 0.01, 0.08, -0.18, 0.31, -0.39, 0.0],
    )

    assert np.isclose(max_error, 0.02)
    assert np.isclose(errors['joint6'], 0.01)
    assert 'gripper' not in errors


def test_joint_error_rejects_mismatched_target_lengths():
    with pytest.raises(ValueError, match='target joint names and positions lengths differ'):
        joint_error(
            ['joint1', 'joint2'],
            [0.0],
            ['joint1', 'joint2'],
            [0.0, 0.0],
        )


def test_joint_error_rejects_mismatched_current_lengths():
    with pytest.raises(ValueError, match='current joint names and positions lengths differ'):
        joint_error(
            ['joint1', 'joint2'],
            [0.0, 0.0],
            ['joint1', 'joint2'],
            [0.0],
        )


def test_joints_reached_rejects_incomplete_target_waypoint():
    with pytest.raises(ValueError, match='target waypoint requires at least 6 joints'):
        joints_reached(['joint1'], [0.0], ['joint1'], [0.0], tolerance=0.01)


def test_joints_reached_uses_tolerance():
    target_names = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
    current_names = list(target_names)

    assert joints_reached(target_names, [0, 0, 0, 0, 0, 0],
                          current_names, [0.01, 0, 0, 0, 0, 0],
                          tolerance=0.02)
    assert not joints_reached(target_names, [0, 0, 0, 0, 0, 0],
                              current_names, [0.03, 0, 0, 0, 0, 0],
                              tolerance=0.02)


def test_make_joint_command_sets_speed_on_last_velocity_slot():
    waypoint = AutoCalibWaypoint(
        name='P01',
        joint_names=['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper'],
        joint_positions=[0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.0],
        end_pose=make_pose(),
        created_at='2026-06-30T20:00:00+08:00',
    )

    msg = make_joint_command(waypoint, speed_percent=30.0, gripper_effort=0.5)

    assert isinstance(msg, JointState)
    assert msg.name == waypoint.joint_names
    assert np.allclose(msg.position, waypoint.joint_positions)
    assert list(msg.velocity) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0]
    assert list(msg.effort) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]
    assert msg.velocity[-1] == 30.0
    assert msg.effort[-1] == 0.5


def test_make_joint_command_rejects_six_joint_waypoint():
    waypoint = AutoCalibWaypoint(
        name='P01',
        joint_names=['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'],
        joint_positions=[0.0, 0.1, -0.2, 0.3, -0.4, 0.5],
        end_pose=make_pose(),
        created_at='2026-06-30T20:00:00+08:00',
    )

    with pytest.raises(ValueError, match='joint command requires 7 joints'):
        make_joint_command(waypoint)


def test_make_joint_command_rejects_seven_names_with_six_positions():
    waypoint = AutoCalibWaypoint(
        name='P01',
        joint_names=['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper'],
        joint_positions=[0.0, 0.1, -0.2, 0.3, -0.4, 0.5],
        end_pose=make_pose(),
        created_at='2026-06-30T20:00:00+08:00',
    )

    with pytest.raises(ValueError, match='joint command requires 7 joints'):
        make_joint_command(waypoint)


def test_make_joint_command_rejects_six_names_with_seven_positions():
    waypoint = AutoCalibWaypoint(
        name='P01',
        joint_names=['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'],
        joint_positions=[0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.0],
        end_pose=make_pose(),
        created_at='2026-06-30T20:00:00+08:00',
    )

    with pytest.raises(ValueError, match='joint command requires 7 joints'):
        make_joint_command(waypoint)


def test_joints_zero_reference_pose_matches_user_feedback():
    assert DEFAULT_ZERO_JOINT_NAMES == ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper']
    assert DEFAULT_ZERO_JOINT_POSITIONS == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert np.allclose(JOINTS_ZERO_REFERENCE_END_POSE.translation,
                       [0.056127, 0.0, 0.213266])
    assert np.isclose(JOINTS_ZERO_REFERENCE_END_POSE.rpy[1],
                      np.deg2rad(84.999),
                      atol=1e-9)


def test_make_zero_joint_waypoint_copies_reference_pose():
    original_translation = JOINTS_ZERO_REFERENCE_END_POSE.translation.copy()
    waypoint = make_zero_joint_waypoint()

    waypoint.end_pose.translation[0] = 999.0
    next_waypoint = make_zero_joint_waypoint()

    assert np.allclose(JOINTS_ZERO_REFERENCE_END_POSE.translation, original_translation)
    assert np.allclose(next_waypoint.end_pose.translation, original_translation)
