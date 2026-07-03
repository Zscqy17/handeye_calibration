#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal pyrealsense2 color camera bridge for the hand-eye GUI."""
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image, CameraInfo


def camera_info_from_intrinsics(intrinsics, stamp, frame_id):
    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.width = int(intrinsics.width)
    msg.height = int(intrinsics.height)
    msg.distortion_model = 'plumb_bob'
    msg.d = [float(v) for v in getattr(intrinsics, 'coeffs', [])]
    fx = float(intrinsics.fx)
    fy = float(intrinsics.fy)
    cx = float(intrinsics.ppx)
    cy = float(intrinsics.ppy)
    msg.k = [fx, 0.0, cx,
             0.0, fy, cy,
             0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0,
             0.0, 1.0, 0.0,
             0.0, 0.0, 1.0]
    msg.p = [fx, 0.0, cx, 0.0,
             0.0, fy, cy, 0.0,
             0.0, 0.0, 1.0, 0.0]
    return msg


class RealSensePyBridge(Node):
    def __init__(self, rs_module=None):
        super().__init__('handeye_realsense_py_bridge')
        self.declare_parameter(
            'serial',
            '',
            ParameterDescriptor(dynamic_typing=True),
        )
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30)
        self.declare_parameter('image_topic', '/cam_onarm/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/cam_onarm/camera/color/camera_info')
        self.declare_parameter('frame_id', 'cam_onarm_color_optical_frame')

        serial_value = self.get_parameter('serial').value
        self.serial = '' if serial_value in (None, '') else str(serial_value)
        self.width = self.get_parameter('width').get_parameter_value().integer_value
        self.height = self.get_parameter('height').get_parameter_value().integer_value
        self.fps = self.get_parameter('fps').get_parameter_value().integer_value
        self.image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self.camera_info_topic = self.get_parameter('camera_info_topic').get_parameter_value().string_value
        self.frame_id = self.get_parameter('frame_id').get_parameter_value().string_value

        if rs_module is None:
            import pyrealsense2 as rs
            rs_module = rs
        self.rs = rs_module
        self.pipeline = self.rs.pipeline()
        config = self.rs.config()
        if self.serial:
            config.enable_device(self.serial)
        config.enable_stream(
            self.rs.stream.color,
            int(self.width),
            int(self.height),
            self.rs.format.yuyv,
            int(self.fps),
        )
        profile = self.pipeline.start(config)
        color_stream = profile.get_stream(self.rs.stream.color).as_video_stream_profile()
        self.color_intrinsics = color_stream.get_intrinsics()

        self.image_pub = self.create_publisher(Image, self.image_topic, 10)
        self.info_pub = self.create_publisher(CameraInfo, self.camera_info_topic, 10)
        self.create_timer(1.0 / max(1, int(self.fps)), self._publish_frame)
        self.get_logger().info(
            f'pyrealsense2 color bridge started serial={self.serial or "auto"} '
            f'{self.width}x{self.height}@{self.fps} '
            f'image={self.image_topic} camera_info={self.camera_info_topic}'
        )

    def destroy_node(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass
        return super().destroy_node()

    def _publish_frame(self):
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            color_frame = frames.get_color_frame()
            if not color_frame:
                return
            raw = np.asanyarray(color_frame.get_data())
            image = cv2.cvtColor(raw, cv2.COLOR_YUV2BGR_YUYV)
            stamp = self.get_clock().now().to_msg()
            image_msg = Image()
            image_msg.header.stamp = stamp
            image_msg.header.frame_id = self.frame_id
            image_msg.height = int(image.shape[0])
            image_msg.width = int(image.shape[1])
            image_msg.encoding = 'bgr8'
            image_msg.is_bigendian = False
            image_msg.step = int(image.strides[0])
            image_msg.data = image.tobytes()

            info_msg = camera_info_from_intrinsics(
                self.color_intrinsics,
                stamp,
                self.frame_id,
            )
            self.image_pub.publish(image_msg)
            self.info_pub.publish(info_msg)
        except Exception as exc:
            self.get_logger().warn(f'pyrealsense2 frame publish failed: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = RealSensePyBridge()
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
