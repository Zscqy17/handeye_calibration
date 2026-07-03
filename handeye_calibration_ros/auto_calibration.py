#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure helpers for automatic hand-eye calibration waypoint replay."""
from dataclasses import dataclass
from datetime import datetime, timezone
from sensor_msgs.msg import JointState

from handeye_calibration_ros.pose_math import (
    PoseData,
    pose_from_position_rpy,
)


DEFAULT_ZERO_JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper']
DEFAULT_ZERO_JOINT_POSITIONS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
JOINT_COMMAND_COUNT = 7
ARM_JOINT_COUNT = 6
JOINTS_ZERO_REFERENCE_END_POSE = pose_from_position_rpy(
    [0.056127, 0.0, 0.213266],
    [0.0, 84.999, 0.0],
    degrees=True,
)


@dataclass
class AutoCalibWaypoint:
    name: str
    joint_names: list
    joint_positions: list
    end_pose: PoseData
    created_at: str

    @classmethod
    def create(cls, name, joint_names, joint_positions, end_pose):
        return cls(
            name=name,
            joint_names=list(joint_names),
            joint_positions=[float(v) for v in joint_positions],
            end_pose=end_pose,
            created_at=datetime.now(timezone.utc).isoformat(),
        )


def waypoint_to_dict(waypoint):
    return {
        'name': waypoint.name,
        'joint_names': list(waypoint.joint_names),
        'joint_positions': [float(v) for v in waypoint.joint_positions],
        'created_at': waypoint.created_at,
        'end_pose': {
            'position': waypoint.end_pose.position,
            'orientation_xyzw': waypoint.end_pose.quaternion,
            'rpy_rad': waypoint.end_pose.rpy,
        },
    }


def waypoint_from_dict(data):
    pose = PoseData.from_position_orientation(
        data['end_pose']['position'],
        data['end_pose']['orientation_xyzw'],
        mode='eye_in_hand',
    )
    return AutoCalibWaypoint(
        name=data['name'],
        joint_names=list(data['joint_names']),
        joint_positions=[float(v) for v in data['joint_positions']],
        end_pose=pose,
        created_at=data.get('created_at', ''),
    )


def joint_error(target_names, target_positions, current_names, current_positions, command_joint_count=6):
    if len(target_names) != len(target_positions):
        raise ValueError('target joint names and positions lengths differ')
    if len(current_names) != len(current_positions):
        raise ValueError('current joint names and positions lengths differ')
    if len(target_names) < command_joint_count:
        raise ValueError(f'target waypoint requires at least {command_joint_count} joints')

    current_by_name = {name: float(pos) for name, pos in zip(current_names, current_positions)}
    errors = {}
    for name, target in list(zip(target_names, target_positions))[:command_joint_count]:
        if name not in current_by_name:
            errors[name] = float('inf')
        else:
            errors[name] = abs(float(target) - current_by_name[name])
    max_error = max(errors.values()) if errors else float('inf')
    return max_error, errors


def joints_reached(target_names, target_positions, current_names, current_positions, tolerance):
    max_error, _ = joint_error(target_names, target_positions, current_names, current_positions)
    return max_error <= float(tolerance)


def make_joint_command(waypoint, speed_percent=30.0, gripper_effort=0.5):
    if len(waypoint.joint_names) != JOINT_COMMAND_COUNT or len(waypoint.joint_positions) != JOINT_COMMAND_COUNT:
        raise ValueError('joint command requires 7 joints')

    msg = JointState()
    msg.name = list(waypoint.joint_names)
    msg.position = [float(v) for v in waypoint.joint_positions]
    msg.velocity = [0.0] * len(msg.position)
    msg.effort = [0.0] * len(msg.position)
    msg.velocity[ARM_JOINT_COUNT] = float(speed_percent)
    msg.effort[ARM_JOINT_COUNT] = float(gripper_effort)
    return msg


def make_zero_joint_waypoint():
    end_pose = PoseData(
        translation=JOINTS_ZERO_REFERENCE_END_POSE.translation.copy(),
        rotation_matrix=JOINTS_ZERO_REFERENCE_END_POSE.rotation_matrix.copy(),
    )
    return AutoCalibWaypoint.create(
        'joints_zero',
        DEFAULT_ZERO_JOINT_NAMES,
        DEFAULT_ZERO_JOINT_POSITIONS,
        end_pose,
    )
