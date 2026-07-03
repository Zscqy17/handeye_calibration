#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal Piper SDK bridge for the hand-eye calibration GUI.

Publishes the same feedback topics the GUI needs, while keeping SDK failures
inside timer callbacks so a transient read error does not kill the publisher.
"""
import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose


JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper']
ARM_JOINT_NAMES = JOINT_NAMES[:6]
PIPER_UNITS_PER_RAD = 180000.0 / math.pi


def _clip(value, lo, hi):
    return max(lo, min(hi, value))


def radians_to_piper_units(value):
    return int(round(float(value) * PIPER_UNITS_PER_RAD))


def piper_units_to_radians(value):
    return float(value) / PIPER_UNITS_PER_RAD


def euler_xyz_to_quaternion(roll, pitch, yaw):
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def command_to_sdk_values(msg, gripper_val_multiple=1):
    positions = {name: float(pos) for name, pos in zip(msg.name, msg.position)}
    joint_units = [
        radians_to_piper_units(positions.get(name, 0.0))
        for name in ARM_JOINT_NAMES
    ]
    gripper_pos = positions.get('gripper', float(msg.position[6]) if len(msg.position) >= 7 else 0.0)
    gripper_units = int(round(gripper_pos * 1_000_000.0)) * int(gripper_val_multiple)

    speed = 100
    if len(msg.velocity) >= 7 and any(float(v) != 0.0 for v in msg.velocity):
        speed = int(round(float(msg.velocity[6])))
    speed = int(_clip(speed, 1, 100))

    effort = 1000
    if len(msg.effort) >= 7 and math.isfinite(float(msg.effort[6])):
        effort = int(round(_clip(float(msg.effort[6]), 0.5, 3.0) * 1000.0))
    return joint_units, gripper_units, speed, effort


class PiperSdkBridge(Node):
    def __init__(self, sdk_interface_factory=None):
        super().__init__('handeye_piper_sdk_bridge')
        self.declare_parameter('can_port', 'can1')
        self.declare_parameter('auto_enable', True)
        self.declare_parameter('gripper_exist', True)
        self.declare_parameter('gripper_val_multiple', 1)
        self.declare_parameter('joint_command_topic', '/joint_states')
        self.declare_parameter('publish_rate_hz', 50.0)

        self.can_port = self.get_parameter('can_port').get_parameter_value().string_value
        self.auto_enable = self.get_parameter('auto_enable').get_parameter_value().bool_value
        self.gripper_exist = self.get_parameter('gripper_exist').get_parameter_value().bool_value
        self.gripper_val_multiple = self.get_parameter('gripper_val_multiple').get_parameter_value().integer_value
        self.gripper_val_multiple = int(_clip(self.gripper_val_multiple, 0, 10))
        self.joint_command_topic = self.get_parameter('joint_command_topic').get_parameter_value().string_value
        rate_hz = self.get_parameter('publish_rate_hz').get_parameter_value().double_value
        rate_hz = _clip(float(rate_hz), 1.0, 200.0)

        if sdk_interface_factory is None:
            from piper_sdk import C_PiperInterface
            sdk_interface_factory = C_PiperInterface

        self.piper = sdk_interface_factory(can_name=self.can_port)
        self.piper.ConnectPort()
        self._enabled = False
        self._last_enable_attempt = 0.0
        self._last_warn = 0.0

        self.joint_pub = self.create_publisher(JointState, '/joint_states_single', 10)
        self.joint_feedback_pub = self.create_publisher(JointState, '/joint_states_feedback', 10)
        self.end_pose_pub = self.create_publisher(Pose, '/end_pose', 10)
        self.create_subscription(JointState, self.joint_command_topic, self._joint_command_cb, 10)
        self.create_timer(1.0 / rate_hz, self._publish_feedback)
        self.get_logger().info(
            f'Piper SDK bridge started can_port={self.can_port} '
            f'cmd={self.joint_command_topic} rate={rate_hz:.1f}Hz'
        )

    def _warn_throttled(self, message, period=1.0):
        now = time.monotonic()
        if now - self._last_warn >= period:
            self.get_logger().warn(message)
            self._last_warn = now

    def _drivers_enabled(self):
        low = self.piper.GetArmLowSpdInfoMsgs()
        motors = [low.motor_1, low.motor_2, low.motor_3, low.motor_4, low.motor_5, low.motor_6]
        return all(bool(motor.foc_status.driver_enable_status) for motor in motors)

    def _maybe_enable(self):
        if not self.auto_enable or self._enabled:
            return
        now = time.monotonic()
        if now - self._last_enable_attempt < 1.0:
            return
        self._last_enable_attempt = now
        try:
            self.piper.EnableArm(7)
            if self.gripper_exist:
                self.piper.GripperCtrl(0, 1000, 0x01, 0)
            self._enabled = self._drivers_enabled()
            if self._enabled:
                self.get_logger().info('Piper arm enabled')
        except Exception as exc:
            self._warn_throttled(f'Piper auto-enable failed: {exc}')

    def _joint_command_cb(self, msg):
        try:
            self._maybe_enable()
            if self.auto_enable and not self._enabled:
                self._warn_throttled('Piper arm is not enabled yet; command skipped')
                return
            joints, gripper, speed, effort = command_to_sdk_values(
                msg,
                gripper_val_multiple=self.gripper_val_multiple,
            )
            self.piper.MotionCtrl_2(0x01, 0x01, speed)
            self.piper.JointCtrl(*joints)
            if self.gripper_exist:
                self.piper.GripperCtrl(abs(gripper), effort, 0x01, 0)
        except Exception as exc:
            self._warn_throttled(f'Piper joint command failed: {exc}')

    def _publish_feedback(self):
        try:
            self._maybe_enable()
            if hasattr(self.piper, 'isOk') and not self.piper.isOk():
                self._warn_throttled(f'{self.can_port} is not ready')
                return
            joint_msg = self._make_joint_state()
            self.joint_pub.publish(joint_msg)
            self.joint_feedback_pub.publish(joint_msg)
            self.end_pose_pub.publish(self._make_end_pose())
        except Exception as exc:
            self._warn_throttled(f'Piper feedback publish failed: {exc}')

    def _make_joint_state(self):
        joint = self.piper.GetArmJointMsgs().joint_state
        high = self.piper.GetArmHighSpdInfoMsgs()
        gripper = self.piper.GetArmGripperMsgs().gripper_state

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(JOINT_NAMES)
        msg.position = [
            piper_units_to_radians(joint.joint_1),
            piper_units_to_radians(joint.joint_2),
            piper_units_to_radians(joint.joint_3),
            piper_units_to_radians(joint.joint_4),
            piper_units_to_radians(joint.joint_5),
            piper_units_to_radians(joint.joint_6),
            float(gripper.grippers_angle) / 1_000_000.0,
        ]
        msg.velocity = [
            float(high.motor_1.motor_speed) / 1000.0,
            float(high.motor_2.motor_speed) / 1000.0,
            float(high.motor_3.motor_speed) / 1000.0,
            float(high.motor_4.motor_speed) / 1000.0,
            float(high.motor_5.motor_speed) / 1000.0,
            float(high.motor_6.motor_speed) / 1000.0,
        ]
        msg.effort = [
            float(high.motor_1.effort) / 1000.0,
            float(high.motor_2.effort) / 1000.0,
            float(high.motor_3.effort) / 1000.0,
            float(high.motor_4.effort) / 1000.0,
            float(high.motor_5.effort) / 1000.0,
            float(high.motor_6.effort) / 1000.0,
            float(gripper.grippers_effort) / 1000.0,
        ]
        return msg

    def _make_end_pose(self):
        raw = self.piper.GetArmEndPoseMsgs().end_pose
        pose = Pose()
        pose.position.x = float(raw.X_axis) / 1_000_000.0
        pose.position.y = float(raw.Y_axis) / 1_000_000.0
        pose.position.z = float(raw.Z_axis) / 1_000_000.0
        roll = math.radians(float(raw.RX_axis) / 1000.0)
        pitch = math.radians(float(raw.RY_axis) / 1000.0)
        yaw = math.radians(float(raw.RZ_axis) / 1000.0)
        qx, qy, qz, qw = euler_xyz_to_quaternion(roll, pitch, yaw)
        pose.orientation.x = qx
        pose.orientation.y = qy
        pose.orientation.z = qz
        pose.orientation.w = qw
        return pose


def main(args=None):
    rclpy.init(args=args)
    node = PiperSdkBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
