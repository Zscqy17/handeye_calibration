#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROS2 node: subscribes D435 image/camera_info + piper pose, runs ChArUco
board detection and hand-eye calibration. Decoupled from Qt: communicates via
plain callback hooks that the GUI wires to Qt signals."""
import time
import json
import threading
import subprocess
import re
import datetime
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image, CameraInfo, JointState
from geometry_msgs.msg import Pose
from cv_bridge import CvBridge
import cv2.aruco as aruco

from handeye_calibration_ros.charuco_detector import CharucoDetector
from handeye_calibration_ros.pose_math import PoseData, compute_handeye, compose_poses
from handeye_calibration_ros.calibration_report import (
    evaluate_reprojection_quality,
    pose_to_dict,
    refine_handeye_by_reprojection,
    select_samples_after_dropping_worst,
)
from handeye_calibration_ros.auto_calibration import (
    AutoCalibWaypoint,
    joint_error,
    make_joint_command,
    make_zero_joint_waypoint,
    waypoint_from_dict,
    waypoint_to_dict,
)


def _sensor_qos(depth=1):
    return QoSProfile(depth=depth,
                      reliability=QoSReliabilityPolicy.BEST_EFFORT,
                      history=QoSHistoryPolicy.KEEP_LAST)


class HandEyeCalibNode(Node):
    def __init__(self):
        super().__init__('handeye_calibration_gui')
        self.bridge = CvBridge()
        self._declare_params()
        self._load_params()
        self._build_detector()

        self.camera_matrix = None
        self.dist_coeffs = None
        self.latest_piper_pose = None
        self.latest_piper_stamp = 0.0
        self.latest_joint_state = None
        self.latest_joint_stamp = 0.0
        self.auto_waypoints = []
        self._auto_thread = None
        self._auto_stop = threading.Event()
        self._auto_lock = threading.Lock()
        self._auto_status = {'state': 'idle', 'message': '空闲'}
        self.sample_wait_timeout_sec = 1.0
        self._last_live_pose = None
        self._last_live_observation = None
        self._last_live_pose_stamp = 0.0
        self._board_lock = threading.Lock()
        self.piper_poses = []
        self.marker_poses = []
        self.charuco_observations = []
        self.result = None
        self.initial_result = None
        self.refinement_report = None
        self.sample_filter_report = None
        self.final_sample_indices = []
        self._lock = threading.Lock()
        self._feedback_lock = threading.Lock()
        self._subs = {}
        self._dbg = {'img': 0, 'info': 0, 'piper': 0}
        self._cam_proc = None          # subprocess of a camera we launched
        self.camera_serial = ''        # serial of the currently-running camera (if known)
        self.joint_command_pub = None

        # callback hooks (overwritten by GUI). defaults: no-op
        self.on_frame = lambda frame, live_pose: None
        self.on_status = lambda status: None
        self.on_result = lambda result: None
        self.on_auto_status = lambda status: None
        self.on_base_result = lambda result: None

        self._resubscribe()
        print(f'[handeye] 节点启动 mode={self.mode} board={self.squares_x}x{self.squares_y} '
              f'sq={self.square_length} mk={self.marker_length} dict={self.aruco_dict_name}', flush=True)

    # ---------- parameters ----------
    def _declare_params(self):
        self.declare_parameter('mode', 'eye_in_hand')
        self.declare_parameter('min_num', 10)
        self.declare_parameter('image_topic', '/cam_onarm/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/cam_onarm/camera/color/camera_info')
        self.declare_parameter('piper_topic', '/end_pose')
        self.declare_parameter('joint_feedback_topic', '/joint_states_single')
        self.declare_parameter('joint_command_topic', '/joint_states')
        self.declare_parameter('joint_tolerance_rad', 0.020)
        self.declare_parameter('move_timeout_sec', 20.0)
        self.declare_parameter('settle_sec', 5.0)
        self.declare_parameter('joint_command_speed', 30.0)
        self.declare_parameter('min_charuco_corners', 30)
        self.declare_parameter('min_charuco_coverage', 0.08)
        self.declare_parameter('squares_x', 14)
        self.declare_parameter('squares_y', 9)
        self.declare_parameter('square_length', 0.020)
        self.declare_parameter('marker_length', 0.015)
        self.declare_parameter('aruco_dict', 'DICT_5X5_100')
        self.declare_parameter('result_save_path', './result')

    def _load_params(self):
        v = self.get_parameter
        self.mode = v('mode').get_parameter_value().string_value
        self.min_num = v('min_num').get_parameter_value().integer_value
        self.image_topic = v('image_topic').get_parameter_value().string_value
        self.camera_info_topic = v('camera_info_topic').get_parameter_value().string_value
        self.piper_topic = v('piper_topic').get_parameter_value().string_value
        self.joint_feedback_topic = v('joint_feedback_topic').get_parameter_value().string_value
        self.joint_command_topic = v('joint_command_topic').get_parameter_value().string_value
        self.joint_tolerance_rad = v('joint_tolerance_rad').get_parameter_value().double_value
        self.move_timeout_sec = v('move_timeout_sec').get_parameter_value().double_value
        self.settle_sec = v('settle_sec').get_parameter_value().double_value
        self.joint_command_speed = v('joint_command_speed').get_parameter_value().double_value
        self.min_charuco_corners = v('min_charuco_corners').get_parameter_value().integer_value
        self.min_charuco_coverage = v('min_charuco_coverage').get_parameter_value().double_value
        self.squares_x = v('squares_x').get_parameter_value().integer_value
        self.squares_y = v('squares_y').get_parameter_value().integer_value
        self.square_length = v('square_length').get_parameter_value().double_value
        self.marker_length = v('marker_length').get_parameter_value().double_value
        self.aruco_dict_name = v('aruco_dict').get_parameter_value().string_value
        self.result_save_path = v('result_save_path').get_parameter_value().string_value

    def apply_params(self, **overrides):
        """Called by GUI on 'apply'. Updates params, rebuilds detector, resubscribes."""
        if overrides:
            self.set_parameters([Parameter(k, value=v) for k, v in overrides.items()])
        self._load_params()
        self._build_detector()
        self._resubscribe()

    def _build_detector(self):
        dict_id = getattr(aruco, self.aruco_dict_name, aruco.DICT_5X5_100)
        self.detector = CharucoDetector(
            squares_x=self.squares_x, squares_y=self.squares_y,
            square_length=self.square_length, marker_length=self.marker_length,
            dict_id=dict_id)

    # ---------- camera management (optional; lets the GUI switch cameras) ----
    @staticmethod
    def enumerate_cameras():
        """List RealSense cameras as [(serial, product), ...].

        Prefer librealsense serials because realsense2_camera's serial_no
        parameter matches those, not necessarily the USB descriptor iSerial.
        """
        try:
            rs = subprocess.run(['rs-enumerate-devices', '-s'],
                                capture_output=True, text=True, timeout=5).stdout
            cams = []
            for line in rs.splitlines():
                parts = re.split(r'\s{2,}', line.strip())
                if len(parts) >= 3 and parts[0] != 'Device Name':
                    serial = parts[1].strip()
                    if serial:
                        cams.append((serial, parts[0].strip()))
            if cams:
                return cams
        except Exception:
            pass

        out = []
        try:
            ls = subprocess.run(['lsusb'], capture_output=True, text=True, timeout=5).stdout
        except Exception:
            return out
        for line in ls.splitlines():
            if 'ID 8086:' not in line:
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            bus, dev = parts[1], parts[3].rstrip(':')
            prod = ' '.join(parts[6:])
            try:
                v = subprocess.run(['lsusb', '-s', f'{bus}:{dev}', '-v'],
                                   capture_output=True, text=True, timeout=5).stdout
                ser = None
                for l in v.splitlines():
                    if 'iSerial' in l:
                        fs = l.split()
                        if len(fs) >= 4:
                            ser = fs[3]
                        break
            except Exception:
                ser = None
            if ser:
                out.append((ser, prod))
        return out

    def relaunch_camera(self, serial):
        """Kill any running realsense2_camera_node and start one with `serial`
        at namespace /cam_onarm. Returns (ok, msg)."""
        try:
            subprocess.run(['pkill', '-9', '-f', 'realsense2_camera_node'], timeout=5)
        except Exception:
            pass
        if self._cam_proc is not None:
            try:
                self._cam_proc.terminate()
                self._cam_proc.wait(timeout=2)
            except Exception:
                pass
            self._cam_proc = None
        # reset reception counters so the GUI can see the new camera come up
        self._dbg = {'img': 0, 'info': 0, 'piper': self._dbg['piper']}
        time.sleep(1.0)
        yaml_path = '/tmp/cam_onarm_gui.yaml'
        try:
            with open(yaml_path, 'w') as f:
                f.write('/**:\n  ros__parameters:\n')
                f.write(f'    serial_no: "{serial}"\n')
                f.write('    camera_name: "camera"\n    enable_color: true\n')
                f.write('    enable_depth: false\n    align_depth.enable: false\n')
                f.write('    pointcloud.enable: false\n    enable_infra1: false\n')
                f.write('    enable_infra2: false\n')
                f.write('    rgb_camera.color_profile: "640x480x30"\n')
        except Exception as e:
            return False, f'写相机配置失败: {e}'
        try:
            logf = open('/tmp/cam_onarm_gui.log', 'w')
            self._cam_proc = subprocess.Popen(
                ['ros2', 'run', 'realsense2_camera', 'realsense2_camera_node', '--ros-args',
                 '-r', '__ns:=/cam_onarm', '--params-file', yaml_path],
                stdout=logf, stderr=subprocess.STDOUT)
        except Exception as e:
            return False, f'启动相机失败: {e}'
        self.camera_serial = serial
        return True, f'已切换到相机 {serial}（等几秒出图）'

    def stop_camera(self):
        """Stop a camera this node launched (call on shutdown)."""
        if self._cam_proc is not None:
            try:
                self._cam_proc.terminate()
                self._cam_proc.wait(timeout=2)
            except Exception:
                try:
                    self._cam_proc.kill()
                except Exception:
                    pass
            self._cam_proc = None

    def destroy_node(self):
        if not self._stop_auto_worker():
            self._emit_auto_status('error', '自动标定仍在停止中，暂不销毁节点')
            return False
        return super().destroy_node()

    # ---------- subscriptions ----------
    def _resubscribe(self):
        for s in self._subs.values():
            self.destroy_subscription(s)
        self._subs = {}
        if self.joint_command_pub is not None:
            self.destroy_publisher(self.joint_command_pub)
            self.joint_command_pub = None
        # QoS=10 (RELIABLE/KEEP_LAST) —— 与实测能收到帧的探针一致；
        # 本机用 BEST_EFFORT 订阅 realsense 图像收不到。
        self._subs['image'] = self.create_subscription(
            Image, self.image_topic, self._image_cb, 10)
        self._subs['cam_info'] = self.create_subscription(
            CameraInfo, self.camera_info_topic, self._cam_info_cb, 10)
        self._subs['piper'] = self.create_subscription(
            Pose, self.piper_topic, self._piper_cb, 10)
        self._subs['joint_feedback'] = self.create_subscription(
            JointState, self.joint_feedback_topic, self._joint_state_cb, 10)
        self.joint_command_pub = self.create_publisher(
            JointState, self.joint_command_topic, 10)
        print(f'[handeye] 订阅 image={self.image_topic} cam_info={self.camera_info_topic} '
              f'piper={self.piper_topic} (QoS=RELIABLE depth10)', flush=True)

    # ---------- callbacks (run in spin thread) ----------
    def _cam_info_cb(self, msg):
        self.camera_matrix = np.array(msg.k, dtype=float).reshape(3, 3)
        self.dist_coeffs = np.array(msg.d, dtype=float)
        self._dbg['info'] += 1
        if self._dbg['info'] == 1:
            print(f'[handeye] 收到 camera_info: K={self.camera_matrix.shape} dist_len={len(self.dist_coeffs)}', flush=True)
        self._emit_status()

    def _piper_cb(self, msg):
        with self._feedback_lock:
            self.latest_piper_pose = msg
            self.latest_piper_stamp = time.monotonic()
        self._dbg['piper'] += 1
        if self._dbg['piper'] == 1:
            print(f'[handeye] 收到 piper pose: pos=({msg.position.x:.3f},{msg.position.y:.3f},{msg.position.z:.3f})', flush=True)
        self._emit_status()

    def _joint_state_cb(self, msg):
        with self._feedback_lock:
            self.latest_joint_state = msg
            self.latest_joint_stamp = time.monotonic()
        self._emit_status()

    def _image_cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge convert failed: {e}')
            return
        self._dbg['img'] += 1
        if self._dbg['img'] == 1:
            print(f'[handeye] 收到第一帧图像: shape={frame.shape} dtype={frame.dtype}', flush=True)
        live_pose = None
        live_observation = None
        if self.camera_matrix is not None:
            result = self.detector.detect(frame, self.camera_matrix, self.dist_coeffs)
            live_pose = self.detector.board_pose(result)
            if live_pose is not None:
                try:
                    live_observation = self.detector.observation(
                        result,
                        image_shape=frame.shape,
                    )
                except Exception as e:
                    self.get_logger().warn(f'charuco observation failed: {e}')
            annotated = result.annotated_image
        else:
            annotated = frame
        live_pose_stamp = time.monotonic() if live_pose is not None else 0.0
        with self._board_lock:
            self._last_live_pose = live_pose
            self._last_live_observation = live_observation
            self._last_live_pose_stamp = live_pose_stamp
        if self._dbg['img'] % 30 == 0:
            print(f'[handeye] 已收 {self._dbg["img"]} 帧 | cam_info={self._dbg["info"]} piper={self._dbg["piper"]} '
                  f'| 内参={"有" if self.camera_matrix is not None else "无"} 标定板={"检测到" if live_pose is not None else "未检测到"}', flush=True)
        self.on_frame(annotated, live_pose)
        self._emit_status(live_pose)

    def _emit_status(self, live_pose=None):
        if live_pose is None:
            live_pose, _ = self._board_snapshot()
        with self._feedback_lock:
            latest_piper_pose = self.latest_piper_pose
            latest_piper_stamp = self.latest_piper_stamp
        piper_fresh = (latest_piper_pose is not None
                       and (time.monotonic() - latest_piper_stamp) < 1.0)
        status = {
            'image_ok': self._dbg['img'] > 0,
            'cam_info_ok': self.camera_matrix is not None,
            'piper_ok': latest_piper_pose is not None,
            'piper_fresh': piper_fresh,
            'board_ok': live_pose is not None,
            'collected': len(self.piper_poses),
            'min_num': self.min_num,
            'live_pose': live_pose,
        }
        try:
            self.on_status(status)
        except Exception:
            pass

    def _current_end_pose_data(self):
        with self._feedback_lock:
            latest_piper_pose = self.latest_piper_pose
        if latest_piper_pose is None:
            return None
        ok, pose = self._validated_piper_pose_data(
            latest_piper_pose,
            mode='eye_in_hand',
        )
        if not ok:
            return None
        return pose

    def _feedback_snapshot(self):
        with self._feedback_lock:
            return (
                self.latest_joint_state,
                self.latest_joint_stamp,
                self.latest_piper_pose,
                self.latest_piper_stamp,
            )

    def _board_snapshot(self):
        with self._board_lock:
            return self._last_live_pose, self._last_live_pose_stamp

    def _board_sample_snapshot(self):
        live_pose, live_stamp = self._board_snapshot()
        with self._board_lock:
            if (live_pose is self._last_live_pose
                    and live_stamp == self._last_live_pose_stamp):
                return live_pose, live_stamp, self._last_live_observation
        return live_pose, live_stamp, None

    def _validated_piper_pose_data(self, piper_pose, mode='eye_in_hand'):
        pp = piper_pose.position
        po = piper_pose.orientation
        position = np.asarray([pp.x, pp.y, pp.z], dtype=float)
        quaternion = np.asarray([po.x, po.y, po.z, po.w], dtype=float)
        if not (np.all(np.isfinite(position)) and np.all(np.isfinite(quaternion))):
            return False, 'piper 位姿包含无效数值'
        if np.linalg.norm(quaternion) <= 1e-12:
            return False, 'piper 位姿四元数无效'
        try:
            pose = PoseData.from_position_orientation(
                position,
                quaternion,
                mode=mode,
            )
        except Exception:
            return False, 'piper 位姿四元数无效'
        return True, pose

    def record_auto_waypoint(self):
        joint_state, joint_stamp, piper_pose, piper_stamp = self._feedback_snapshot()
        if joint_state is None:
            return False, '未收到关节反馈'
        if piper_pose is None:
            return False, '未收到 piper 位姿'
        if (len(joint_state.name) != 7
                or len(joint_state.position) != 7):
            return False, '关节反馈格式无效'
        now = time.monotonic()
        if not (now - joint_stamp < 1.0):
            return False, '关节反馈已过期'
        if not (now - piper_stamp < 1.0):
            return False, 'piper 位姿已过期'

        joint_positions = np.asarray(joint_state.position, dtype=float)
        if not np.all(np.isfinite(joint_positions)):
            return False, '关节反馈包含无效数值'

        ok, end_pose = self._validated_piper_pose_data(
            piper_pose,
            mode='eye_in_hand',
        )
        if not ok:
            return False, end_pose

        name = f'P{len(self.auto_waypoints) + 1:02d}'
        waypoint = AutoCalibWaypoint.create(
            name,
            joint_state.name,
            joint_positions,
            end_pose,
        )
        self.auto_waypoints.append(waypoint)
        self._emit_auto_status('idle', f'已记录 {name}', waypoint=name)
        return True, f'已记录 {name}'

    def remove_last_auto_waypoint(self):
        if not self.auto_waypoints:
            return False, '无自动点位'
        removed = self.auto_waypoints.pop()
        self._emit_auto_status('idle', f'已删除 {removed.name}')
        return True, f'已删除 {removed.name}'

    def clear_auto_waypoints(self):
        self.auto_waypoints.clear()
        self._emit_auto_status('idle', '已清空自动点位')
        return True, '已清空自动点位'

    def save_auto_waypoints(self, path):
        try:
            data = {
                'version': 1,
                'mode': self.mode,
                'waypoints': [waypoint_to_dict(wp) for wp in self.auto_waypoints],
            }
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write('\n')
        except Exception as e:
            return False, f'保存自动点位失败: {e}'
        return True, f'已保存 {len(self.auto_waypoints)} 个自动点位'

    def load_auto_waypoints(self, path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError('自动点位文件格式无效')
            if type(data.get('version')) is not int or data['version'] != 1:
                raise ValueError('不支持的自动点位文件版本')
            if not isinstance(data.get('mode'), str):
                raise ValueError('自动点位模式格式无效')
            if 'waypoints' not in data or not isinstance(data['waypoints'], list):
                raise ValueError('自动点位列表格式无效')
            waypoints = [
                self._validated_loaded_waypoint(wp_data)
                for wp_data in data['waypoints']
            ]
        except Exception as e:
            return False, f'加载自动点位失败: {e}'

        self.auto_waypoints = waypoints
        message = f'已加载 {len(self.auto_waypoints)} 个自动点位'
        self._emit_auto_status('idle', message, mode=data.get('mode', ''))
        return True, message

    def _validated_loaded_waypoint(self, wp_data):
        if not isinstance(wp_data, dict):
            raise ValueError('自动点位格式无效')
        if not isinstance(wp_data.get('name'), str) or not wp_data['name']:
            raise ValueError('自动点位名称无效')
        if (not isinstance(wp_data.get('joint_names'), list)
                or not isinstance(wp_data.get('joint_positions'), list)):
            raise ValueError('自动点位关节格式无效')
        if (len(wp_data['joint_names']) != 7
                or len(wp_data['joint_positions']) != 7):
            raise ValueError('自动点位关节格式无效')
        if not all(isinstance(name, str) and name for name in wp_data['joint_names']):
            raise ValueError('自动点位关节名称无效')
        end_pose_data = wp_data.get('end_pose')
        if not isinstance(end_pose_data, dict):
            raise ValueError('自动点位末端位姿格式无效')
        position = end_pose_data.get('position')
        orientation = end_pose_data.get('orientation_xyzw')
        rpy = end_pose_data.get('rpy_rad')
        if (not isinstance(position, list)
                or not isinstance(orientation, list)
                or not isinstance(rpy, list)):
            raise ValueError('自动点位末端位姿格式无效')
        if len(position) != 3 or len(orientation) != 4 or len(rpy) != 3:
            raise ValueError('自动点位末端位姿格式无效')
        self._validate_number_list(wp_data['joint_positions'], '自动点位关节包含无效数值')
        end_pose_values = self._validate_number_list(
            position + orientation + rpy,
            '自动点位末端位姿包含无效数值',
        )
        if not np.all(np.isfinite(end_pose_values)):
            raise ValueError('自动点位末端位姿包含无效数值')
        waypoint = waypoint_from_dict(wp_data)
        if (len(waypoint.joint_names) != 7
                or len(waypoint.joint_positions) != 7):
            raise ValueError('自动点位关节格式无效')
        if not all(isinstance(name, str) and name for name in waypoint.joint_names):
            raise ValueError('自动点位关节名称无效')
        joint_positions = np.asarray(waypoint.joint_positions, dtype=float)
        if not np.all(np.isfinite(joint_positions)):
            raise ValueError('自动点位关节包含无效数值')
        if (not np.all(np.isfinite(waypoint.end_pose.translation))
                or not np.all(np.isfinite(waypoint.end_pose.rotation_matrix))):
            raise ValueError('自动点位末端位姿包含无效数值')
        return waypoint

    @staticmethod
    def _validate_number_list(values, error_message):
        if not all(type(value) in (int, float) for value in values):
            raise ValueError(error_message)
        numbers = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(numbers)):
            raise ValueError(error_message)
        return numbers

    def _publish_waypoint_command(self, waypoint):
        msg = make_joint_command(
            waypoint,
            speed_percent=self.joint_command_speed,
            gripper_effort=0.5,
        )
        self.joint_command_pub.publish(msg)

    def publish_zero_joint_command(self):
        waypoint = make_zero_joint_waypoint()
        self._publish_waypoint_command(waypoint)
        self._emit_auto_status('moving', '已发布 joints=0 验证姿态')
        return True, '已发布 joints=0 验证姿态'

    def start_auto_calibration(self):
        with self._auto_lock:
            if len(self.auto_waypoints) < self.min_num:
                return False, f'自动点位不足：需要 >= {self.min_num} 个 (当前 {len(self.auto_waypoints)})'
            if self._auto_thread is not None and self._auto_thread.is_alive():
                return False, '自动标定正在运行'

            self._auto_stop.clear()
            self._auto_thread = threading.Thread(
                target=self._run_auto_calibration_loop,
                daemon=True,
            )
            self._emit_auto_status('moving', '自动标定已启动')
            self._auto_thread.start()
        return True, '自动标定已启动'

    def stop_auto_calibration(self):
        self._stop_auto_worker()
        self._emit_auto_status('stopped', '正在停止自动标定')
        return True, '正在停止自动标定'

    def _stop_auto_worker(self):
        self._auto_stop.set()
        thread = self._auto_thread
        if thread is not None and not thread.is_alive():
            with self._auto_lock:
                if self._auto_thread is thread:
                    self._auto_thread = None
        return thread is None or not thread.is_alive()

    def _waypoint_reached(self, waypoint):
        joint_state, joint_stamp, _, _ = self._feedback_snapshot()
        if joint_state is None:
            return False, float('inf'), '未收到关节反馈'
        if time.monotonic() - joint_stamp > 1.0:
            return False, float('inf'), '关节反馈已过期'
        try:
            max_error, _ = joint_error(
                waypoint.joint_names,
                waypoint.joint_positions,
                joint_state.name,
                joint_state.position,
            )
        except Exception:
            return False, float('inf'), '关节反馈格式无效'
        return max_error <= self.joint_tolerance_rad, max_error, ''

    def _wait_for_waypoint(self, waypoint, index, total):
        start = time.monotonic()
        max_error = float('inf')
        feedback_error = ''
        while time.monotonic() - start < self.move_timeout_sec:
            if self._auto_stop.is_set():
                return False, '用户停止'
            reached, max_error, feedback_error = self._waypoint_reached(waypoint)
            self._publish_waypoint_command(waypoint)
            status_message = f'{waypoint.name} 移动中 ({index}/{total})'
            if feedback_error:
                status_message = f'{status_message}，{feedback_error}'
            self._emit_auto_status(
                'moving',
                status_message,
                waypoint=waypoint.name,
                index=index,
                total=total,
                max_joint_error=max_error,
                joint_feedback_error=feedback_error,
            )
            if reached:
                return True, f'{waypoint.name} 已到位'
            time.sleep(0.05)
        if np.isfinite(max_error):
            detail = f'最大关节误差 {max_error:.4f} rad'
        else:
            detail = feedback_error or '关节反馈不可用'
        msg = f'{waypoint.name} 到位超时，{detail}，改用当前实际位姿继续'
        self._emit_auto_status(
            'settling',
            msg,
            waypoint=waypoint.name,
            index=index,
            total=total,
            max_joint_error=max_error,
            joint_feedback_error=feedback_error,
            timeout_continue=True,
        )
        return True, msg

    def _settle_waypoint(self, waypoint, index, total):
        start = time.monotonic()
        duration = max(0.0, float(self.settle_sec))
        while True:
            if self._auto_stop.is_set():
                return False, '用户停止'
            elapsed = time.monotonic() - start
            remaining = max(0.0, duration - elapsed)
            self._emit_auto_status(
                'settling',
                f'{waypoint.name} 静止中 ({index}/{total})',
                waypoint=waypoint.name,
                index=index,
                total=total,
                settle_remaining_sec=remaining,
            )
            if elapsed >= duration:
                return True, f'{waypoint.name} 已静止'
            time.sleep(min(0.05, remaining))

    def _wait_for_fresh_sample_inputs(self, min_sample_stamp, waypoint, index, total):
        start = time.monotonic()
        timeout = max(0.0, float(self.sample_wait_timeout_sec))
        while True:
            if self._auto_stop.is_set():
                return False, '用户停止'

            live, live_stamp = self._board_snapshot()
            _, _, piper_pose, piper_stamp = self._feedback_snapshot()
            now = time.monotonic()
            pending = []
            if live is None:
                pending.append('未检测到标定板')
            elif live_stamp <= min_sample_stamp:
                pending.append('未收到新的标定板图像')
            if piper_pose is None:
                pending.append('未收到 piper 位姿')
            elif not (now - piper_stamp < 1.0):
                pending.append('piper 位姿已过期')
            elif piper_stamp <= min_sample_stamp:
                pending.append('未收到新的 piper 位姿')

            if not pending:
                return True, '采样输入已刷新'

            msg = '，'.join(pending)
            self._emit_auto_status(
                'sampling',
                f'{waypoint.name} 等待新图像/位姿 ({index}/{total})',
                waypoint=waypoint.name,
                index=index,
                total=total,
                sample_wait_message=msg,
            )
            elapsed = now - start
            if elapsed >= timeout:
                return False, msg
            time.sleep(min(0.05, timeout - elapsed))

    def _run_auto_calibration_loop(self):
        try:
            waypoints = list(self.auto_waypoints)
            if len(waypoints) < self.min_num:
                msg = f'自动点位不足：需要 >= {self.min_num} 个 (当前 {len(waypoints)})'
                self._emit_auto_status('error', msg)
                return False, msg

            old_piper_poses = list(self.piper_poses)
            old_marker_poses = list(self.marker_poses)
            old_charuco_observations = list(self.charuco_observations)
            old_result = self.result
            old_initial_result = self.initial_result
            old_refinement_report = self.refinement_report
            samples_reset = False
            completed = False
            total = len(waypoints)
            for index, waypoint in enumerate(waypoints, start=1):
                ok, msg = self._wait_for_waypoint(waypoint, index, total)
                if not ok:
                    state = 'stopped' if self._auto_stop.is_set() else 'error'
                    self._emit_auto_status(state, msg, waypoint=waypoint.name, index=index, total=total)
                    return False, msg

                ok, msg = self._settle_waypoint(waypoint, index, total)
                if not ok:
                    state = 'stopped' if self._auto_stop.is_set() else 'error'
                    self._emit_auto_status(state, msg, waypoint=waypoint.name, index=index, total=total)
                    return False, msg

                min_sample_stamp = time.monotonic()

                if self._auto_stop.is_set():
                    msg = '用户停止'
                    self._emit_auto_status('stopped', msg, waypoint=waypoint.name, index=index, total=total)
                    return False, msg

                ok, msg = self._wait_for_fresh_sample_inputs(
                    min_sample_stamp,
                    waypoint,
                    index,
                    total,
                )
                if not ok:
                    state = 'stopped' if self._auto_stop.is_set() else 'error'
                    self._emit_auto_status(state, msg, waypoint=waypoint.name, index=index, total=total)
                    return False, msg

                if not samples_reset:
                    self.reset_samples()
                    samples_reset = True
                if self._auto_stop.is_set():
                    msg = '用户停止'
                    self._emit_auto_status('stopped', msg, waypoint=waypoint.name, index=index, total=total)
                    return False, msg
                self._emit_auto_status(
                    'sampling',
                    f'{waypoint.name} 采样中 ({index}/{total})',
                    waypoint=waypoint.name,
                    index=index,
                    total=total,
                )
                ok, msg = self.collect_sample(
                    min_board_stamp=min_sample_stamp,
                    min_piper_stamp=min_sample_stamp,
                )
                if self._auto_stop.is_set():
                    msg = '用户停止'
                    self._emit_auto_status('stopped', msg, waypoint=waypoint.name, index=index, total=total)
                    return False, msg
                if not ok:
                    if self._is_sample_quality_failure(msg):
                        skip_msg = f'{waypoint.name} 跳过: {msg}'
                        self._emit_auto_status(
                            'sampling',
                            skip_msg,
                            waypoint=waypoint.name,
                            index=index,
                            total=total,
                            quality_skip=True,
                            accepted_samples=len(self.piper_poses),
                        )
                        continue
                    msg = f'{waypoint.name} 采样失败: {msg}'
                    self._emit_auto_status('error', msg, waypoint=waypoint.name, index=index, total=total)
                    return False, msg

            if self._auto_stop.is_set():
                msg = '用户停止'
                self._emit_auto_status('stopped', msg)
                return False, msg

            valid_samples = len(self.piper_poses)
            if valid_samples < self.min_num:
                msg = f'有效样本不足：需要 >= {self.min_num} 个 (当前 {valid_samples})'
                self._emit_auto_status(
                    'error',
                    msg,
                    total=total,
                    accepted_samples=valid_samples,
                )
                return False, msg

            self._emit_auto_status('computing', '正在计算手眼标定', total=total)
            ok, result = self.compute(emit=False)
            if self._auto_stop.is_set():
                msg = '用户停止'
                self._emit_auto_status('stopped', msg)
                return False, msg
            if not ok:
                msg = f'自动标定计算失败: {result}'
                self._emit_auto_status('error', msg)
                return False, msg

            if self._auto_stop.is_set():
                msg = '用户停止'
                self._emit_auto_status('stopped', msg)
                return False, msg
            if not self._emit_result_if_running(self.on_result, result):
                msg = '用户停止'
                self._emit_auto_status('stopped', msg)
                return False, msg
            try:
                ok, base_result = self.camera_pose_in_base()
                if ok and not self._emit_result_if_running(self.on_base_result, base_result):
                    msg = '用户停止'
                    self._emit_auto_status('stopped', msg)
                    return False, msg
            except Exception:
                pass

            if self._auto_stop.is_set():
                msg = '用户停止'
                self._emit_auto_status('stopped', msg)
                return False, msg
            if not self._emit_done_if_running(total):
                msg = '用户停止'
                self._emit_auto_status('stopped', msg)
                return False, msg
            completed = True
            return True, '自动标定完成'
        except Exception as e:
            msg = f'自动标定异常: {e}'
            state = 'stopped' if self._auto_stop.is_set() else 'error'
            self._emit_auto_status(state, msg)
            return False, msg
        finally:
            if 'old_piper_poses' in locals() and not locals().get('completed', False):
                with self._lock:
                    self.piper_poses = old_piper_poses
                    self.marker_poses = old_marker_poses
                    self.charuco_observations = old_charuco_observations
                    self.result = old_result
                    self.initial_result = old_initial_result
                    self.refinement_report = old_refinement_report
            current = threading.current_thread()
            with self._auto_lock:
                if self._auto_thread is current:
                    self._auto_thread = None

    def _emit_result_if_running(self, callback, result):
        if self._auto_stop.is_set():
            return False
        try:
            callback(result)
        except Exception:
            pass
        return not self._auto_stop.is_set()

    def _emit_done_if_running(self, total):
        if self._auto_stop.is_set():
            return False
        self._emit_auto_status('done', '自动标定完成', total=total)
        return not self._auto_stop.is_set()

    @staticmethod
    def _is_sample_quality_failure(message):
        return isinstance(message, str) and message.startswith('采样质量不足')

    def camera_pose_in_base(self):
        if self.result is None:
            return False, '无手眼标定结果'
        if self.mode == 'eye_to_hand':
            return True, self.result
        _, _, piper_pose, piper_stamp = self._feedback_snapshot()
        if piper_pose is None:
            return False, '未收到 piper 位姿'
        if not (time.monotonic() - piper_stamp < 1.0):
            return False, 'piper 位姿已过期'
        ok, base_to_end = self._validated_piper_pose_data(
            piper_pose,
            mode='eye_in_hand',
        )
        if not ok:
            return False, base_to_end
        return True, compose_poses(base_to_end, self.result)

    def refresh_base_result(self):
        ok, result = self.camera_pose_in_base()
        if not ok:
            return False, result
        try:
            self.on_base_result(result)
        except Exception:
            pass
        return True, '已刷新相机 @ base'

    def _emit_auto_status(self, state, message, **extra):
        status = {
            'state': state,
            'message': message,
            'waypoint_count': len(self.auto_waypoints),
            'min_num': self.min_num,
        }
        status.update(extra)
        self._auto_status = status
        try:
            self.on_auto_status(status)
        except Exception:
            pass

    # ---------- sample control (called from GUI thread) ----------
    def _sample_quality_error(self, observation):
        if observation is None:
            return '采样质量不足：未保存 ChArUco 角点观测'

        point_count = int(getattr(observation, 'point_count', 0))
        min_corners = max(0, int(self.min_charuco_corners))
        if point_count < min_corners:
            return f'采样质量不足：角点 {point_count}/{min_corners}'

        min_coverage = max(0.0, float(self.min_charuco_coverage))
        if min_coverage <= 0.0:
            return None
        coverage = getattr(observation, 'coverage_ratio', None)
        if coverage is None:
            return '采样质量不足：未计算角点覆盖率'
        try:
            coverage = float(coverage)
        except Exception:
            return '采样质量不足：角点覆盖率无效'
        if not np.isfinite(coverage):
            return '采样质量不足：角点覆盖率无效'
        if coverage < min_coverage:
            return f'采样质量不足：覆盖 {coverage:.3f}/{min_coverage:.3f}'
        return None

    def collect_sample(self, min_board_stamp=None, min_piper_stamp=None):
        _, _, piper_pose, piper_stamp = self._feedback_snapshot()
        if piper_pose is None:
            return False, '未收到 piper 位姿'
        if not (time.monotonic() - piper_stamp < 1.0):
            return False, 'piper 位姿已过期'
        if min_piper_stamp is not None and piper_stamp <= min_piper_stamp:
            return False, '未收到新的 piper 位姿'
        live, live_stamp, observation = self._board_sample_snapshot()
        if live is None:
            return False, '未检测到标定板'
        if min_board_stamp is not None and live_stamp <= min_board_stamp:
            return False, '未收到新的标定板图像'
        quality_error = self._sample_quality_error(observation)
        if quality_error is not None:
            return False, quality_error
        ok, piper_pose = self._validated_piper_pose_data(
            piper_pose,
            mode=self.mode,
        )
        if not ok:
            return False, piper_pose
        with self._lock:
            self.piper_poses.append(piper_pose)
            self.marker_poses.append(live)
            self.charuco_observations.append(observation)
            n = len(self.piper_poses)
        return True, f'已采集 {n}/{self.min_num}'

    def remove_last_sample(self):
        with self._lock:
            if not self.piper_poses:
                return False, '无样本'
            self.piper_poses.pop()
            self.marker_poses.pop()
            if self.charuco_observations:
                self.charuco_observations.pop()
            return True, f'已采集 {len(self.piper_poses)}/{self.min_num}'

    def reset_samples(self):
        with self._lock:
            self.piper_poses.clear()
            self.marker_poses.clear()
            self.charuco_observations.clear()
            self.result = None
            self.initial_result = None
            self.refinement_report = None
            self.sample_filter_report = None
            self.final_sample_indices = []

    def compute(self, emit=True):
        with self._lock:
            n = len(self.piper_poses)
            if n < self.min_num:
                return False, f'需要 >= {self.min_num} 组 (当前 {n})'
            piper_poses = list(self.piper_poses)
            marker_poses = list(self.marker_poses)
            observations = list(self.charuco_observations)
            while len(observations) < len(piper_poses):
                observations.append(None)
            try:
                initial_result = compute_handeye(piper_poses,
                                                 marker_poses, self.mode)
            except Exception as e:
                return False, f'标定失败: {e}'
            all_result = initial_result
            all_refinement_report = self._refine_result(
                piper_poses,
                marker_poses,
                observations,
                initial_result,
            )
            if (all_refinement_report.get('available')
                    and all_refinement_report.get('accepted')
                    and all_refinement_report.get('refined_pose') is not None):
                all_result = all_refinement_report['refined_pose']

            all_quality = all_refinement_report.get('refined_quality')
            if not all_quality:
                all_quality = evaluate_reprojection_quality(
                    piper_poses=piper_poses,
                    marker_poses=marker_poses,
                    observations=observations,
                    handeye_result=all_result,
                    camera_matrix=self.camera_matrix,
                    dist_coeffs=self.dist_coeffs,
                    mode=self.mode,
                )
            sample_filter_report = select_samples_after_dropping_worst(
                all_quality,
                total_samples=len(piper_poses),
                drop_fraction=0.4,
                min_remaining=5,
            )

            final_indices = sample_filter_report.get('kept_sample_indices', list(range(n)))
            final_initial = initial_result
            final_result = all_result
            final_refinement_report = all_refinement_report
            if sample_filter_report.get('available') and sample_filter_report.get('drop_count', 0) > 0:
                filtered_piper = [piper_poses[index] for index in final_indices]
                filtered_marker = [marker_poses[index] for index in final_indices]
                filtered_observations = [observations[index] for index in final_indices]
                try:
                    final_initial = compute_handeye(filtered_piper, filtered_marker, self.mode)
                    final_result = final_initial
                    final_refinement_report = self._refine_result(
                        filtered_piper,
                        filtered_marker,
                        filtered_observations,
                        final_initial,
                    )
                    if (final_refinement_report.get('available')
                            and final_refinement_report.get('accepted')
                            and final_refinement_report.get('refined_pose') is not None):
                        final_result = final_refinement_report['refined_pose']
                except Exception as e:
                    sample_filter_report = dict(sample_filter_report)
                    sample_filter_report['recompute_failed'] = True
                    sample_filter_report['recompute_error'] = str(e)
                    final_indices = list(range(n))
                    final_initial = initial_result
                    final_result = all_result
                    final_refinement_report = all_refinement_report

            self.initial_result = final_initial
            self.result = final_result
            self.refinement_report = final_refinement_report
            self.sample_filter_report = sample_filter_report
            self.final_sample_indices = list(final_indices)
            result = self.result
        if emit:
            self.on_result(result)
        return True, result

    def _refine_result(self, piper_poses, marker_poses, observations, initial_result):
        try:
            return refine_handeye_by_reprojection(
                piper_poses=piper_poses,
                marker_poses=marker_poses,
                observations=observations,
                initial_handeye=initial_result,
                camera_matrix=self.camera_matrix,
                dist_coeffs=self.dist_coeffs,
                mode=self.mode,
            )
        except Exception as e:
            return {
                'available': False,
                'accepted': False,
                'reason': f'optimization failed: {e}',
            }

    def _jsonable_refinement_value(self, value):
        if isinstance(value, PoseData):
            return pose_to_dict(value)
        if isinstance(value, dict):
            return {
                key: self._jsonable_refinement_value(val)
                for key, val in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self._jsonable_refinement_value(val) for val in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value

    def build_calibration_report(self):
        with self._lock:
            result = self.result
            initial_result = self.initial_result or self.result
            refinement_report = self.refinement_report
            sample_filter_report = self.sample_filter_report
            final_sample_indices = list(self.final_sample_indices)
            piper_poses = list(self.piper_poses)
            marker_poses = list(self.marker_poses)
            observations = list(self.charuco_observations)
        if result is None:
            raise ValueError('无手眼标定结果')

        while len(observations) < len(piper_poses):
            observations.append(None)
        if not final_sample_indices:
            final_sample_indices = list(range(len(piper_poses)))
        final_index_set = set(final_sample_indices)
        quality_piper_poses = [piper_poses[index] for index in final_sample_indices]
        quality_marker_poses = [marker_poses[index] for index in final_sample_indices]
        quality_observations = [observations[index] for index in final_sample_indices]

        quality = evaluate_reprojection_quality(
            piper_poses=quality_piper_poses,
            marker_poses=quality_marker_poses,
            observations=quality_observations,
            handeye_result=result,
            camera_matrix=self.camera_matrix,
            dist_coeffs=self.dist_coeffs,
            mode=self.mode,
        )

        ok, base_pose = self.camera_pose_in_base()
        if ok:
            base_to_camera = pose_to_dict(base_pose)
        else:
            base_to_camera = {
                'available': False,
                'reason': base_pose,
            }

        result_key = 'end_to_camera' if self.mode == 'eye_in_hand' else 'base_to_camera'
        refined_pose = None
        refinement_json = None
        if refinement_report is not None:
            refined_pose = refinement_report.get('refined_pose')
            refinement_json = self._jsonable_refinement_value(refinement_report)
        selected = 'refined' if (
            refinement_report is not None
            and refinement_report.get('available')
            and refinement_report.get('accepted')
            and refined_pose is result
        ) else 'initial'
        samples = []
        for index, (piper_pose, marker_pose) in enumerate(zip(piper_poses, marker_poses), start=1):
            observation = observations[index - 1] if index - 1 < len(observations) else None
            samples.append({
                'index': index,
                'used_in_final': (index - 1) in final_index_set,
                'piper_pose': pose_to_dict(piper_pose),
                'target_to_camera': pose_to_dict(marker_pose),
                'charuco_observation': observation.to_dict() if observation is not None else None,
            })

        return {
            'version': 2,
            'created_at': datetime.datetime.now().isoformat(timespec='seconds'),
            'mode': self.mode,
            'sample_count': len(piper_poses),
            'topics': {
                'image': self.image_topic,
                'camera_info': self.camera_info_topic,
                'piper': self.piper_topic,
                'joint_feedback': self.joint_feedback_topic,
                'joint_command': self.joint_command_topic,
            },
            'camera': {
                'serial': self.camera_serial,
                'camera_matrix': self.camera_matrix.tolist() if self.camera_matrix is not None else None,
                'dist_coeffs': self.dist_coeffs.tolist() if self.dist_coeffs is not None else None,
            },
            'board': {
                'squares_x': self.squares_x,
                'squares_y': self.squares_y,
                'square_length_m': self.square_length,
                'marker_length_m': self.marker_length,
                'aruco_dict': self.aruco_dict_name,
            },
            'result': {
                'selected': selected,
                result_key: pose_to_dict(result),
                'handeye_transform': pose_to_dict(result),
                'initial_handeye_transform': pose_to_dict(initial_result),
                'refined_handeye_transform': pose_to_dict(refined_pose),
            },
            'base_to_camera': base_to_camera,
            'quality': quality,
            'refinement': refinement_json or {
                'available': False,
                'accepted': False,
                'reason': 'not run',
            },
            'sample_filter': sample_filter_report or {
                'available': False,
                'reason': 'not run',
                'total_samples': len(piper_poses),
                'kept_sample_indices': final_sample_indices,
                'dropped_sample_indices': [],
            },
            'samples': samples,
        }
