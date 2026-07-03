import json
import time
import inspect
import threading
import io

import rclpy
import numpy as np
from geometry_msgs.msg import Pose
from sensor_msgs.msg import JointState, CameraInfo
from scipy.spatial.transform import Rotation
from handeye_calibration_ros import handeye_node
from handeye_calibration_ros.handeye_node import HandEyeCalibNode
from handeye_calibration_ros.pose_math import PoseData
from handeye_calibration_ros.calibration_report import CharucoObservation


def test_node_constructs_and_declares_params():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        assert node.mode in ('eye_in_hand', 'eye_to_hand')
        assert node.min_num >= 5
        assert node.detector is not None
        assert node.image_topic.endswith('image_raw')
        assert node.squares_x == 14 and node.squares_y == 9
        assert abs(node.square_length - 0.020) < 1e-9
        assert node.settle_sec == 5.0
        assert node.min_charuco_corners == 30
        assert abs(node.min_charuco_coverage - 0.08) < 1e-12
        # callback hooks are present and callable (default no-ops)
        node.on_frame(None, None)
        node.on_status({})
        node.on_result(None)
        # sample ops are callable without crashing when empty
        ok, _ = node.remove_last_sample()
        assert ok is False
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_apply_params_changes_topics():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.apply_params(image_topic='/foo/image_raw',
                          camera_info_topic='/foo/camera_info',
                          min_num=7, squares_x=12, squares_y=8,
                          square_length=0.030, marker_length=0.022,
                          aruco_dict='DICT_4X4_50')
        assert node.image_topic == '/foo/image_raw'
        assert node.min_num == 7
        assert node.squares_x == 12
        assert node.squares_y == 8
        assert abs(node.marker_length - 0.022) < 1e-9
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_enumerate_cameras_returns_list():
    cams = HandEyeCalibNode.enumerate_cameras()
    assert isinstance(cams, list)
    for c in cams:
        assert isinstance(c, tuple) and len(c) == 2 and c[0]


def test_relaunch_camera_signature():
    import inspect
    sig = inspect.signature(HandEyeCalibNode.relaunch_camera)
    assert 'serial' in sig.parameters


def test_relaunch_camera_uses_color_only_realsense_config(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    popen_calls = []

    class NonClosingStringIO(io.StringIO):
        def close(self):
            pass

    written = NonClosingStringIO()
    try:
        monkeypatch.setattr(handeye_node.subprocess, 'run',
                            lambda *args, **kwargs: None)
        monkeypatch.setattr(handeye_node.time, 'sleep',
                            lambda *_args, **_kwargs: None)
        monkeypatch.setattr(handeye_node, 'open',
                            lambda *args, **kwargs: written,
                            raising=False)

        class Proc:
            def terminate(self):
                pass

            def wait(self, timeout=None):
                pass

        def fake_popen(*args, **kwargs):
            popen_calls.append((args, kwargs))
            return Proc()

        monkeypatch.setattr(handeye_node.subprocess, 'Popen', fake_popen)

        ok, message = node.relaunch_camera('406122070888')

        yaml_text = written.getvalue()
        assert ok is True
        assert '已切换到相机 406122070888' in message
        assert 'enable_color: true' in yaml_text
        assert 'enable_depth: false' in yaml_text
        assert 'align_depth.enable: false' in yaml_text
        assert 'depth_module.depth_profile' not in yaml_text
        assert popen_calls
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_piper_callback_emits_status_without_image():
    rclpy.init()
    node = HandEyeCalibNode()
    statuses = []
    node.on_status = statuses.append
    try:
        msg = Pose()
        msg.position.x = 0.1
        node._piper_cb(msg)

        assert statuses
        assert statuses[-1]['piper_ok'] is True
        assert statuses[-1]['piper_fresh'] is True
        assert statuses[-1]['image_ok'] is False
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_enumerate_cameras_uses_librealsense_serials(monkeypatch):
    class Result:
        stdout = """
 30/06 19:29:13,765 ERROR [context] noisy librealsense log
Device Name                   Serial Number       Firmware Version
Intel RealSense D435I         406122070888        5.15.1.55
Intel RealSense D435          841512070525        5.14.0
"""

    def fake_run(cmd, capture_output, text, timeout):
        assert cmd == ['rs-enumerate-devices', '-s']
        return Result()

    monkeypatch.setattr(handeye_node.subprocess, 'run', fake_run)

    assert HandEyeCalibNode.enumerate_cameras() == [
        ('406122070888', 'Intel RealSense D435I'),
        ('841512070525', 'Intel RealSense D435'),
    ]


def make_joint_state(positions=None):
    msg = JointState()
    msg.name = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper']
    msg.position = positions or [0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.0]
    return msg


def make_pose_msg(position=(0.1, 0.2, 0.3), rpy=(0.0, 0.0, 0.0)):
    msg = Pose()
    msg.position.x, msg.position.y, msg.position.z = position
    q = Rotation.from_euler('XYZ', rpy).as_quat()
    msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = q
    return msg


def make_charuco_observation(point_count=40, image_size=(640, 480),
                             x_span=320.0, y_span=240.0):
    ids = np.arange(point_count, dtype=np.int32)
    image_points = np.column_stack([
        np.linspace(10.0, 10.0 + x_span, point_count),
        np.linspace(20.0, 20.0 + y_span, point_count),
    ])
    object_points = np.column_stack([
        np.linspace(0.0, 0.1, point_count),
        np.zeros(point_count),
        np.zeros(point_count),
    ])
    return CharucoObservation(
        ids=ids,
        image_points=image_points,
        object_points=object_points,
        image_size=image_size,
    )


def append_collected_sample(node):
    node.piper_poses.append(PoseData([0.0, 0.0, 0.0], np.eye(3)))
    node.marker_poses.append(PoseData([0.0, 0.0, 1.0], np.eye(3)))
    node.charuco_observations.append(make_charuco_observation())


def record_default_auto_waypoint(node):
    node._joint_state_cb(make_joint_state())
    node._piper_cb(make_pose_msg(position=(0.4, 0.0, 0.2)))
    ok, _ = node.record_auto_waypoint()
    assert ok is True


def record_auto_waypoints(node, count):
    for index in range(count):
        positions = [
            0.01 * index,
            0.1 + 0.01 * index,
            -0.2 + 0.01 * index,
            0.3 + 0.01 * index,
            -0.4 + 0.01 * index,
            0.5 + 0.01 * index,
            0.0,
        ]
        node._joint_state_cb(make_joint_state(positions=positions))
        node._piper_cb(make_pose_msg(position=(0.4 + 0.01 * index, 0.0, 0.2)))
        ok, _ = node.record_auto_waypoint()
        assert ok is True


def test_record_auto_waypoint_requires_joint_and_end_pose():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        ok, msg = node.record_auto_waypoint()
        assert ok is False
        assert '关节反馈' in msg

        node._joint_state_cb(make_joint_state())
        ok, msg = node.record_auto_waypoint()
        assert ok is False
        assert 'piper 位姿' in msg
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_record_auto_waypoint_saves_joint_and_end_pose():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node._joint_state_cb(make_joint_state())
        node._piper_cb(make_pose_msg(position=(0.4, 0.0, 0.2)))

        ok, msg = node.record_auto_waypoint()

        assert ok is True
        assert 'P01' in msg
        assert len(node.auto_waypoints) == 1
        waypoint = node.auto_waypoints[0]
        assert waypoint.name == 'P01'
        assert waypoint.joint_positions == [0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.0]
        assert np.allclose(waypoint.end_pose.translation, [0.4, 0.0, 0.2])
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_save_and_load_auto_waypoints_restores_key_fields(tmp_path):
    rclpy.init()
    node = HandEyeCalibNode()
    statuses = []
    node.on_auto_status = statuses.append
    try:
        node.mode = 'eye_in_hand'
        node._joint_state_cb(make_joint_state())
        node._piper_cb(make_pose_msg(position=(0.4, 0.0, 0.2)))
        ok, _ = node.record_auto_waypoint()
        assert ok is True

        second_positions = [0.2, 0.3, -0.1, 0.6, -0.5, 0.4, 0.1]
        node._joint_state_cb(make_joint_state(positions=second_positions))
        node._piper_cb(make_pose_msg(position=(0.5, 0.1, 0.3)))
        ok, _ = node.record_auto_waypoint()
        assert ok is True

        path = tmp_path / 'auto_waypoints.json'
        ok, message = node.save_auto_waypoints(path)
        assert ok is True
        assert '已保存' in message
        saved = json.loads(path.read_text(encoding='utf-8'))
        assert saved['version'] == 1
        assert saved['mode'] == 'eye_in_hand'
        assert len(saved['waypoints']) == 2

        node.auto_waypoints.clear()
        ok, message = node.load_auto_waypoints(path)

        assert ok is True
        assert '已加载' in message
        assert len(node.auto_waypoints) == 2
        assert node.auto_waypoints[0].name == 'P01'
        assert node.auto_waypoints[0].joint_names[:6] == [
            'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
        assert node.auto_waypoints[0].joint_positions == [
            0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.0]
        assert np.allclose(node.auto_waypoints[0].end_pose.translation, [0.4, 0.0, 0.2])
        assert statuses[-1]['waypoint_count'] == 2
        assert '已加载' in statuses[-1]['message']
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_load_auto_waypoints_missing_or_bad_json_preserves_existing_waypoints(tmp_path):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        record_default_auto_waypoint(node)
        original_waypoints = list(node.auto_waypoints)

        ok, message = node.load_auto_waypoints(tmp_path / 'missing.json')
        assert ok is False
        assert '加载自动点位失败' in message
        assert node.auto_waypoints == original_waypoints

        bad_json = tmp_path / 'bad.json'
        bad_json.write_text('{bad json', encoding='utf-8')
        ok, message = node.load_auto_waypoints(bad_json)
        assert ok is False
        assert '加载自动点位失败' in message
        assert node.auto_waypoints == original_waypoints
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_load_auto_waypoints_rejects_invalid_schema_without_replacing_existing_waypoints(tmp_path):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        record_default_auto_waypoint(node)
        original_waypoints = list(node.auto_waypoints)

        invalid_payloads = [
            [],
            {'version': 2, 'mode': 'eye_in_hand', 'waypoints': []},
            {'version': True, 'mode': 'eye_in_hand', 'waypoints': []},
            {'version': 1, 'waypoints': []},
            {'version': 1, 'mode': False, 'waypoints': []},
            {'version': 1, 'mode': 'eye_in_hand'},
            {'version': 1, 'mode': 'eye_in_hand', 'waypoints': {}},
        ]
        for index, payload in enumerate(invalid_payloads):
            path = tmp_path / f'invalid_{index}.json'
            path.write_text(json.dumps(payload), encoding='utf-8')

            ok, message = node.load_auto_waypoints(path)

            assert ok is False
            assert '加载自动点位失败' in message
            assert node.auto_waypoints == original_waypoints
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_load_auto_waypoints_rejects_invalid_nested_waypoint_without_replacing_existing(tmp_path):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        record_default_auto_waypoint(node)
        valid_path = tmp_path / 'valid.json'
        ok, _ = node.save_auto_waypoints(valid_path)
        assert ok is True
        valid_payload = json.loads(valid_path.read_text(encoding='utf-8'))
        original_waypoints = list(node.auto_waypoints)

        invalid_payloads = []
        non_string_name = json.loads(json.dumps(valid_payload))
        non_string_name['waypoints'][0]['name'] = 123
        invalid_payloads.append(non_string_name)

        short_joints = json.loads(json.dumps(valid_payload))
        short_joints['waypoints'][0]['joint_names'] = ['joint1']
        short_joints['waypoints'][0]['joint_positions'] = [0.0]
        invalid_payloads.append(short_joints)

        bool_joint_name = json.loads(json.dumps(valid_payload))
        bool_joint_name['waypoints'][0]['joint_names'][1] = True
        invalid_payloads.append(bool_joint_name)

        nonfinite_joint = json.loads(json.dumps(valid_payload))
        nonfinite_joint['waypoints'][0]['joint_positions'][2] = float('nan')
        invalid_payloads.append(nonfinite_joint)

        infinite_joint = json.loads(json.dumps(valid_payload))
        infinite_joint['waypoints'][0]['joint_positions'][2] = float('inf')
        invalid_payloads.append(infinite_joint)

        string_joint_names = json.loads(json.dumps(valid_payload))
        string_joint_names['waypoints'][0]['joint_names'] = 'abcdefg'
        invalid_payloads.append(string_joint_names)

        string_joint_positions = json.loads(json.dumps(valid_payload))
        string_joint_positions['waypoints'][0]['joint_positions'] = '0000000'
        invalid_payloads.append(string_joint_positions)

        string_rpy = json.loads(json.dumps(valid_payload))
        string_rpy['waypoints'][0]['end_pose']['rpy_rad'] = 'not-an-array'
        invalid_payloads.append(string_rpy)

        string_joint_position_value = json.loads(json.dumps(valid_payload))
        string_joint_position_value['waypoints'][0]['joint_positions'][1] = '0.1'
        invalid_payloads.append(string_joint_position_value)

        bool_joint_position_value = json.loads(json.dumps(valid_payload))
        bool_joint_position_value['waypoints'][0]['joint_positions'][1] = True
        invalid_payloads.append(bool_joint_position_value)

        bool_position_value = json.loads(json.dumps(valid_payload))
        bool_position_value['waypoints'][0]['end_pose']['position'][0] = True
        invalid_payloads.append(bool_position_value)

        string_rpy_value = json.loads(json.dumps(valid_payload))
        string_rpy_value['waypoints'][0]['end_pose']['rpy_rad'][1] = '0.0'
        invalid_payloads.append(string_rpy_value)

        for index, payload in enumerate(invalid_payloads):
            path = tmp_path / f'invalid_nested_{index}.json'
            path.write_text(json.dumps(payload), encoding='utf-8')

            ok, message = node.load_auto_waypoints(path)

            assert ok is False
            assert '加载自动点位失败' in message
            assert node.auto_waypoints == original_waypoints
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_save_auto_waypoints_reports_write_failure(tmp_path):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        path = tmp_path / 'missing' / 'auto_waypoints.json'

        ok, message = node.save_auto_waypoints(path)

        assert ok is False
        assert '保存自动点位失败' in message
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_publish_waypoint_command_publishes_joint_state():
    rclpy.init()
    node = HandEyeCalibNode()
    published = []

    class Publisher:
        def publish(self, msg):
            published.append(msg)

    try:
        node._joint_state_cb(make_joint_state())
        node._piper_cb(make_pose_msg(position=(0.4, 0.0, 0.2)))
        ok, _ = node.record_auto_waypoint()
        assert ok is True
        node.joint_command_speed = 42.0
        node.joint_command_pub = Publisher()

        node._publish_waypoint_command(node.auto_waypoints[0])

        assert len(published) == 1
        msg = published[0]
        assert isinstance(msg, JointState)
        assert msg.name[:6] == ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
        assert list(msg.position) == [0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.0]
        assert msg.velocity[-1] == node.joint_command_speed
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_move_to_zero_joints_publishes_zero_command():
    rclpy.init()
    node = HandEyeCalibNode()
    published = []

    class Publisher:
        def publish(self, msg):
            published.append(msg)

    try:
        node.joint_command_pub = Publisher()

        ok, msg = node.publish_zero_joint_command()

        assert ok is True
        assert 'joints=0' in msg
        assert published
        assert list(published[0].position[:6]) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_resubscribe_destroys_previous_joint_command_publisher(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    destroyed = []
    original_destroy_publisher = node.destroy_publisher
    try:
        old_pub = node.joint_command_pub

        def record_destroyed(pub):
            destroyed.append(pub)
            return original_destroy_publisher(pub)

        monkeypatch.setattr(node, 'destroy_publisher', record_destroyed)

        node.apply_params(joint_command_topic='/new_joint_command')

        assert old_pub in destroyed
        assert node.joint_command_pub is not None
        assert node.joint_command_topic == '/new_joint_command'
        assert node.joint_command_pub is not old_pub
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_record_auto_waypoint_rejects_invalid_joint_feedback_shape():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node._piper_cb(make_pose_msg())

        node._joint_state_cb(make_joint_state(positions=[0.0] * 6))
        node.latest_joint_state.name = node.latest_joint_state.name[:6]
        ok, msg = node.record_auto_waypoint()
        assert ok is False
        assert '关节反馈格式无效' in msg

        node._joint_state_cb(make_joint_state(positions=[0.0] * 6))
        ok, msg = node.record_auto_waypoint()
        assert ok is False
        assert '关节反馈格式无效' in msg

        assert node.auto_waypoints == []
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_record_auto_waypoint_rejects_stale_feedback():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node._joint_state_cb(make_joint_state())
        node._piper_cb(make_pose_msg())

        node.latest_joint_stamp = time.monotonic() - 2.0
        ok, msg = node.record_auto_waypoint()
        assert ok is False
        assert '关节反馈已过期' in msg

        node._joint_state_cb(make_joint_state())
        node.latest_piper_stamp = time.monotonic() - 2.0
        ok, msg = node.record_auto_waypoint()
        assert ok is False
        assert 'piper 位姿已过期' in msg

        assert node.auto_waypoints == []
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_record_auto_waypoint_rejects_nonfinite_joint_positions():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node._piper_cb(make_pose_msg())

        for bad_value in (float('nan'), float('inf')):
            positions = [0.0, 0.1, -0.2, 0.3, -0.4, 0.5, 0.0]
            positions[2] = bad_value
            node._joint_state_cb(make_joint_state(positions=positions))

            ok, msg = node.record_auto_waypoint()

            assert ok is False
            assert '关节反馈包含无效数值' in msg
            assert node.auto_waypoints == []
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_record_auto_waypoint_rejects_zero_piper_quaternion():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node._joint_state_cb(make_joint_state())
        msg = make_pose_msg()
        msg.orientation.x = 0.0
        msg.orientation.y = 0.0
        msg.orientation.z = 0.0
        msg.orientation.w = 0.0
        node._piper_cb(msg)

        ok, status = node.record_auto_waypoint()

        assert ok is False
        assert 'piper 位姿四元数无效' in status
        assert node.auto_waypoints == []
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_record_auto_waypoint_rejects_nonfinite_piper_pose_fields():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node._joint_state_cb(make_joint_state())

        bad_position = make_pose_msg()
        bad_position.position.y = float('nan')
        node._piper_cb(bad_position)
        ok, status = node.record_auto_waypoint()

        assert ok is False
        assert 'piper 位姿包含无效数值' in status
        assert node.auto_waypoints == []

        bad_orientation = make_pose_msg()
        bad_orientation.orientation.z = float('inf')
        node._piper_cb(bad_orientation)
        ok, status = node.record_auto_waypoint()

        assert ok is False
        assert 'piper 位姿包含无效数值' in status
        assert node.auto_waypoints == []
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_record_auto_waypoint_uses_single_feedback_snapshot(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    calls = []
    try:
        node._joint_state_cb(make_joint_state())
        node._piper_cb(make_pose_msg(position=(0.7, 0.8, 0.9)))
        joint_state = node.latest_joint_state
        joint_stamp = node.latest_joint_stamp
        piper_pose = node.latest_piper_pose
        piper_stamp = node.latest_piper_stamp

        def snapshot():
            calls.append(1)
            node.latest_joint_state = make_joint_state(positions=[0.0] * 6)
            node.latest_piper_pose = None
            return joint_state, joint_stamp, piper_pose, piper_stamp

        monkeypatch.setattr(node, '_feedback_snapshot', snapshot, raising=False)

        ok, msg = node.record_auto_waypoint()

        assert ok is True
        assert 'P01' in msg
        assert calls == [1]
        assert len(node.auto_waypoints) == 1
        assert np.allclose(node.auto_waypoints[0].end_pose.translation, [0.7, 0.8, 0.9])
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_camera_pose_in_base_uses_latest_end_pose_and_result():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.result = PoseData(translation=[0.1, 0.0, 0.0],
                               rotation_matrix=np.eye(3))
        node._piper_cb(make_pose_msg(position=(1.0, 2.0, 3.0),
                                     rpy=(0.0, 0.0, np.pi / 2)))

        ok, base_pose = node.camera_pose_in_base()

        assert ok is True
        assert np.allclose(base_pose.translation, [1.0, 2.1, 3.0], atol=1e-9)
        expected_rotation = Rotation.from_euler('XYZ', [0.0, 0.0, np.pi / 2]).as_matrix()
        assert np.allclose(base_pose.rotation_matrix, expected_rotation, atol=1e-9)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_refresh_base_result_emits_base_pose():
    rclpy.init()
    node = HandEyeCalibNode()
    emitted = []
    node.on_base_result = emitted.append
    try:
        node.result = PoseData(translation=[0.1, 0.0, 0.0],
                               rotation_matrix=np.eye(3))
        node._piper_cb(make_pose_msg(position=(1.0, 2.0, 3.0),
                                     rpy=(0.0, 0.0, np.pi / 2)))

        ok, msg = node.refresh_base_result()

        assert ok is True
        assert 'base' in msg
        assert emitted
        assert np.allclose(emitted[0].translation, [1.0, 2.1, 3.0], atol=1e-9)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_camera_pose_in_base_rejects_stale_end_pose():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.result = PoseData(translation=[0.1, 0.0, 0.0],
                               rotation_matrix=np.eye(3))
        node._piper_cb(make_pose_msg(position=(1.0, 2.0, 3.0)))
        node.latest_piper_stamp = time.monotonic() - 2.0

        ok, status = node.camera_pose_in_base()

        assert ok is False
        assert 'piper 位姿已过期' in status
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_camera_pose_in_base_only_uses_live_piper_feedback():
    sig = inspect.signature(HandEyeCalibNode.camera_pose_in_base)
    assert list(sig.parameters) == ['self']


def test_camera_pose_in_base_rejects_invalid_live_piper_pose():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.result = PoseData(translation=[0.1, 0.0, 0.0],
                               rotation_matrix=np.eye(3))

        zero_quaternion = make_pose_msg(position=(1.0, 2.0, 3.0))
        zero_quaternion.orientation.x = 0.0
        zero_quaternion.orientation.y = 0.0
        zero_quaternion.orientation.z = 0.0
        zero_quaternion.orientation.w = 0.0
        node._piper_cb(zero_quaternion)
        ok, status = node.camera_pose_in_base()

        assert ok is False
        assert 'piper 位姿四元数无效' in status

        bad_position = make_pose_msg(position=(1.0, 2.0, 3.0))
        bad_position.position.x = float('nan')
        node._piper_cb(bad_position)
        ok, status = node.camera_pose_in_base()

        assert ok is False
        assert 'piper 位姿包含无效数值' in status
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_camera_pose_in_base_eye_to_hand_returns_result_without_end_pose():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.mode = 'eye_to_hand'
        result = PoseData(
            translation=[0.2, -0.1, 0.5],
            rotation_matrix=Rotation.from_euler('XYZ', [0.1, -0.2, 0.3]).as_matrix(),
        )
        node.result = result

        ok, base_pose = node.camera_pose_in_base()

        assert ok is True
        assert np.allclose(base_pose.translation, result.translation)
        assert np.allclose(base_pose.rotation_matrix, result.rotation_matrix)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_build_calibration_report_includes_reprojection_quality_and_full_inputs():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        camera_info = CameraInfo()
        camera_info.k = [
            500.0, 0.0, 320.0,
            0.0, 500.0, 240.0,
            0.0, 0.0, 1.0,
        ]
        camera_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        node._cam_info_cb(camera_info)
        node.result = PoseData([0.0, 0.0, 0.0], np.eye(3))
        node._piper_cb(make_pose_msg(position=(0.0, 0.0, 0.0)))
        object_points = np.asarray(
            [[0.00, 0.00, 0.0],
             [0.04, 0.00, 0.0],
             [0.00, 0.04, 0.0],
             [0.04, 0.04, 0.0]],
            dtype=float,
        )
        ids = np.arange(len(object_points), dtype=np.int32)
        image_points = np.asarray(
            [[320.0, 240.0],
             [340.0, 240.0],
             [320.0, 260.0],
             [340.0, 260.0]],
            dtype=float,
        )
        node.piper_poses = [PoseData([0.0, 0.0, 0.0], np.eye(3)) for _ in range(5)]
        node.marker_poses = [PoseData([0.0, 0.0, 1.0], np.eye(3)) for _ in range(5)]
        node.charuco_observations = [
            CharucoObservation(ids=ids, image_points=image_points, object_points=object_points)
            for _ in range(5)
        ]

        report = node.build_calibration_report()

        assert report['version'] == 2
        assert report['mode'] == 'eye_in_hand'
        assert report['sample_count'] == 5
        assert report['topics']['image'] == node.image_topic
        assert report['camera']['camera_matrix'][0][0] == 500.0
        assert report['board']['squares_x'] == node.squares_x
        assert report['result']['end_to_camera']['position'] == [0.0, 0.0, 0.0]
        assert report['base_to_camera']['position'] == [0.0, 0.0, 0.0]
        assert report['quality']['pixel_reprojection']['available'] is True
        assert report['quality']['pixel_reprojection']['rms_px'] < 1e-9
        assert len(report['samples']) == 5
        assert report['samples'][0]['charuco_observation']['ids'] == [0, 1, 2, 3]
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_compute_auto_refines_handeye_result_and_report_saves_initial_and_refined(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        initial = PoseData([0.1, 0.0, 0.0], np.eye(3))
        refined = PoseData([0.01, 0.0, 0.0], np.eye(3))
        node.min_num = 5
        node.camera_matrix = np.eye(3)
        node.dist_coeffs = np.zeros(5)
        node.piper_poses = [PoseData([0.0, 0.0, 0.0], np.eye(3)) for _ in range(5)]
        node.marker_poses = [PoseData([0.0, 0.0, 1.0], np.eye(3)) for _ in range(5)]
        node.charuco_observations = [
            CharucoObservation(
                ids=[0],
                image_points=[[0.0, 0.0]],
                object_points=[[0.0, 0.0, 0.0]],
            )
            for _ in range(5)
        ]

        def fake_refine(**kwargs):
            assert kwargs['initial_handeye'] is initial
            return {
                'available': True,
                'accepted': True,
                'refined_pose': refined,
                'initial_quality': {
                    'pixel_reprojection': {'available': True, 'rms_px': 8.0},
                },
                'refined_quality': {
                    'pixel_reprojection': {'available': True, 'rms_px': 1.5},
                },
                'delta': {
                    'translation_norm_m': 0.09,
                    'rotation_angle_rad': 0.0,
                },
            }

        monkeypatch.setattr(handeye_node, 'compute_handeye',
                            lambda piper, marker, mode: initial)
        monkeypatch.setattr(handeye_node, 'refine_handeye_by_reprojection',
                            fake_refine, raising=False)

        ok, result = node.compute()
        report = node.build_calibration_report()
        json.dumps(report)

        assert ok is True
        assert result is refined
        assert node.initial_result is initial
        assert node.result is refined
        assert report['result']['selected'] == 'refined'
        assert report['result']['initial_handeye_transform']['position'] == [0.1, 0.0, 0.0]
        assert report['result']['refined_handeye_transform']['position'] == [0.01, 0.0, 0.0]
        assert report['refinement']['accepted'] is True
        assert report['refinement']['refined_quality']['pixel_reprojection']['rms_px'] == 1.5
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_compute_drops_worst_40_percent_samples_and_recomputes(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        all_initial = PoseData([0.1, 0.0, 0.0], np.eye(3))
        all_refined = PoseData([0.09, 0.0, 0.0], np.eye(3))
        filtered_initial = PoseData([0.02, 0.0, 0.0], np.eye(3))
        filtered_refined = PoseData([0.01, 0.0, 0.0], np.eye(3))
        node.min_num = 10
        node.camera_matrix = np.eye(3)
        node.dist_coeffs = np.zeros(5)
        node.piper_poses = [
            PoseData([float(index), 0.0, 0.0], np.eye(3))
            for index in range(10)
        ]
        node.marker_poses = [
            PoseData([0.0, 0.0, 1.0 + index * 0.01], np.eye(3))
            for index in range(10)
        ]
        node.charuco_observations = [
            CharucoObservation(
                ids=[0],
                image_points=[[0.0, 0.0]],
                object_points=[[0.0, 0.0, 0.0]],
            )
            for _ in range(10)
        ]
        compute_lengths = []

        def fake_compute_handeye(piper_poses, marker_poses, mode):
            compute_lengths.append(len(piper_poses))
            return all_initial if len(piper_poses) == 10 else filtered_initial

        def fake_refine(**kwargs):
            sample_count = len(kwargs['piper_poses'])
            if sample_count == 10:
                per_sample = [
                    {'sample_index': index, 'rms_px': float(index + 1), 'point_count': 30 + index}
                    for index in range(10)
                ]
                return {
                    'available': True,
                    'accepted': True,
                    'refined_pose': all_refined,
                    'initial_quality': {'pixel_reprojection': {'available': True, 'rms_px': 8.0}},
                    'refined_quality': {
                        'pixel_reprojection': {
                            'available': True,
                            'rms_px': 7.0,
                            'per_sample': per_sample,
                        },
                    },
                    'delta': {'translation_norm_m': 0.01, 'rotation_angle_rad': 0.0},
                }
            assert [pose.translation[0] for pose in kwargs['piper_poses']] == list(range(6))
            return {
                'available': True,
                'accepted': True,
                'refined_pose': filtered_refined,
                'initial_quality': {'pixel_reprojection': {'available': True, 'rms_px': 2.0}},
                'refined_quality': {'pixel_reprojection': {'available': True, 'rms_px': 1.0}},
                'delta': {'translation_norm_m': 0.001, 'rotation_angle_rad': 0.0},
            }

        monkeypatch.setattr(handeye_node, 'compute_handeye', fake_compute_handeye)
        monkeypatch.setattr(handeye_node, 'refine_handeye_by_reprojection',
                            fake_refine, raising=False)

        ok, result = node.compute()
        report = node.build_calibration_report()

        assert ok is True
        assert result is filtered_refined
        assert compute_lengths == [10, 6]
        assert node.final_sample_indices == list(range(6))
        assert report['sample_filter']['drop_count'] == 4
        assert report['sample_filter']['dropped_sample_indices'] == [9, 8, 7, 6]
        assert report['sample_filter']['per_sample'][9]['used_in_final'] is False
        assert report['samples'][6]['used_in_final'] is False
        assert report['samples'][0]['used_in_final'] is True
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_collect_sample_uses_single_piper_feedback_snapshot(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    calls = []
    try:
        node._last_live_pose = PoseData(translation=[0.0, 0.0, 0.5],
                                        rotation_matrix=np.eye(3))
        node._last_live_observation = make_charuco_observation()
        piper_pose = make_pose_msg(position=(0.2, 0.3, 0.4))
        piper_stamp = time.monotonic()
        node.latest_piper_pose = None
        node.latest_piper_stamp = 0.0

        def snapshot():
            calls.append(1)
            return None, 0.0, piper_pose, piper_stamp

        monkeypatch.setattr(node, '_feedback_snapshot', snapshot, raising=False)

        ok, msg = node.collect_sample()

        assert ok is True
        assert '已采集 1/' in msg
        assert calls == [1]
        assert len(node.piper_poses) == 1
        assert np.allclose(node.piper_poses[0].translation, [0.2, 0.3, 0.4])
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_collect_sample_rejects_when_charuco_corner_count_is_too_low():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.min_charuco_corners = 10
        node.min_charuco_coverage = 0.01
        node._piper_cb(make_pose_msg(position=(0.2, 0.3, 0.4)))
        node._last_live_pose = PoseData(translation=[0.0, 0.0, 0.5],
                                        rotation_matrix=np.eye(3))
        node._last_live_pose_stamp = time.monotonic()
        node._last_live_observation = make_charuco_observation(point_count=6)

        ok, message = node.collect_sample()

        assert ok is False
        assert '采样质量不足' in message
        assert '角点 6/10' in message
        assert len(node.piper_poses) == 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_collect_sample_rejects_when_charuco_coverage_is_too_small():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.min_charuco_corners = 10
        node.min_charuco_coverage = 0.08
        node._piper_cb(make_pose_msg(position=(0.2, 0.3, 0.4)))
        node._last_live_pose = PoseData(translation=[0.0, 0.0, 0.5],
                                        rotation_matrix=np.eye(3))
        node._last_live_pose_stamp = time.monotonic()
        node._last_live_observation = make_charuco_observation(
            point_count=20,
            x_span=20.0,
            y_span=20.0,
        )

        ok, message = node.collect_sample()

        assert ok is False
        assert '采样质量不足' in message
        assert '覆盖 0.001/0.080' in message
        assert len(node.piper_poses) == 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_start_auto_calibration_requires_enough_waypoints():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.min_num = 2
        record_default_auto_waypoint(node)

        ok, message = node.start_auto_calibration()

        assert ok is False
        assert '自动点位不足' in message
        assert node._auto_thread is None
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_auto_calibration_loop_samples_each_waypoint_and_emits_done(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    statuses = []
    base_results = []
    results = []
    waited = []
    settled = []
    sampled = []
    try:
        node.min_num = 3
        node.on_auto_status = statuses.append
        node.on_base_result = base_results.append
        node.on_result = results.append
        record_auto_waypoints(node, node.min_num)
        result = PoseData(translation=[0.1, 0.0, 0.0],
                          rotation_matrix=np.eye(3))
        base_result = PoseData(translation=[0.5, 0.0, 0.2],
                               rotation_matrix=np.eye(3))

        def fake_wait(waypoint, index, total):
            waited.append((waypoint.name, index, total))
            return True, f'{waypoint.name} 已到位'

        def fake_settle(waypoint, index, total):
            settled.append((waypoint.name, index, total))
            return True, f'{waypoint.name} 已静止'

        def fake_collect_sample(min_board_stamp=None, min_piper_stamp=None):
            assert min_board_stamp is not None
            assert min_piper_stamp is not None
            sampled.append(waited[-1][0])
            append_collected_sample(node)
            return True, f'已采集 {len(sampled)}/{node.min_num}'

        def fake_compute(emit=True):
            assert emit is False
            node.result = result
            return True, result

        monkeypatch.setattr(node, '_wait_for_waypoint', fake_wait)
        monkeypatch.setattr(node, '_settle_waypoint', fake_settle)
        monkeypatch.setattr(node, '_wait_for_fresh_sample_inputs',
                            lambda min_sample_stamp, waypoint, index, total: (True, '采样输入已刷新'))
        monkeypatch.setattr(node, 'collect_sample', fake_collect_sample)
        monkeypatch.setattr(node, 'compute', fake_compute)
        monkeypatch.setattr(node, 'camera_pose_in_base', lambda: (True, base_result))

        ok, message = node._run_auto_calibration_loop()

        assert ok is True
        assert message == '自动标定完成'
        assert waited == [('P01', 1, 3), ('P02', 2, 3), ('P03', 3, 3)]
        assert settled == waited
        assert sampled == ['P01', 'P02', 'P03']
        assert statuses[-1]['state'] == 'done'
        assert '自动标定完成' in statuses[-1]['message']
        assert results == [result]
        assert base_results == [base_result]
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_auto_calibration_loop_skips_quality_gate_failure_and_continues(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    statuses = []
    sampled = []
    try:
        node.min_num = 1
        node.on_auto_status = statuses.append
        record_auto_waypoints(node, 2)
        result = PoseData(translation=[0.1, 0.0, 0.0],
                          rotation_matrix=np.eye(3))

        def fake_collect_sample(min_board_stamp=None, min_piper_stamp=None):
            if not sampled:
                sampled.append('quality-skip')
                return False, '采样质量不足：角点 4/30'
            sampled.append('accepted')
            append_collected_sample(node)
            return True, '已采集 1/1'

        def fake_compute(emit=True):
            assert emit is False
            assert len(node.piper_poses) == 1
            node.result = result
            return True, result

        monkeypatch.setattr(node, '_wait_for_waypoint',
                            lambda waypoint, index, total: (True, '到位'))
        monkeypatch.setattr(node, '_settle_waypoint',
                            lambda waypoint, index, total: (True, '静止'))
        monkeypatch.setattr(node, '_wait_for_fresh_sample_inputs',
                            lambda min_sample_stamp, waypoint, index, total: (True, '采样输入已刷新'))
        monkeypatch.setattr(node, 'collect_sample', fake_collect_sample)
        monkeypatch.setattr(node, 'compute', fake_compute)
        monkeypatch.setattr(node, 'camera_pose_in_base', lambda: (False, 'skip'))

        ok, message = node._run_auto_calibration_loop()

        assert ok is True
        assert message == '自动标定完成'
        assert sampled == ['quality-skip', 'accepted']
        skipped = [status for status in statuses if status.get('quality_skip')]
        assert skipped
        assert '跳过' in skipped[0]['message']
        assert statuses[-1]['state'] == 'done'
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_wait_for_waypoint_publishes_command_and_returns_success():
    rclpy.init()
    node = HandEyeCalibNode()
    statuses = []
    published = []

    class Publisher:
        def publish(self, msg):
            published.append(msg)

    try:
        node.on_auto_status = statuses.append
        record_default_auto_waypoint(node)
        waypoint = node.auto_waypoints[0]
        node.joint_command_pub = Publisher()
        node.move_timeout_sec = 0.1

        ok, message = node._wait_for_waypoint(waypoint, 1, 1)

        assert ok is True
        assert '到位' in message
        assert len(published) >= 1
        assert list(published[0].position) == waypoint.joint_positions
        assert statuses[-1]['state'] == 'moving'
        assert statuses[-1]['max_joint_error'] <= node.joint_tolerance_rad
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_wait_for_waypoint_timeout_does_not_abort_on_joint_error(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    published = []

    class Publisher:
        def publish(self, msg):
            published.append(msg)

    try:
        record_default_auto_waypoint(node)
        waypoint = node.auto_waypoints[0]
        node._joint_state_cb(make_joint_state(positions=[1.0] * 7))
        node.latest_joint_stamp = 0.0
        node.joint_command_pub = Publisher()
        # Legacy strict flag must not make joint-error timeout abort calibration.
        node.allow_timeout_sampling = False
        node.move_timeout_sec = 0.1
        times = [0.0, 0.0, 0.0, 0.2]

        def fake_monotonic():
            return times.pop(0) if times else 0.2

        monkeypatch.setattr(handeye_node.time, 'monotonic', fake_monotonic)
        monkeypatch.setattr(handeye_node.time, 'sleep', lambda _: None)

        ok, message = node._wait_for_waypoint(waypoint, 1, 1)

        assert ok is True
        assert 'P01' in message
        assert '到位超时' in message
        assert '最大关节误差' in message
        assert '当前实际位姿' in message
        assert published
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_wait_for_waypoint_timeout_can_continue_with_current_pose(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    statuses = []
    published = []

    class Publisher:
        def publish(self, msg):
            published.append(msg)

    try:
        node.on_auto_status = statuses.append
        record_default_auto_waypoint(node)
        waypoint = node.auto_waypoints[0]
        node._joint_state_cb(make_joint_state(positions=[1.0] * 7))
        node.latest_joint_stamp = 0.0
        node.joint_command_pub = Publisher()
        node.move_timeout_sec = 0.1
        times = [0.0, 0.0, 0.0, 0.2]

        def fake_monotonic():
            return times.pop(0) if times else 0.2

        monkeypatch.setattr(handeye_node.time, 'monotonic', fake_monotonic)
        monkeypatch.setattr(handeye_node.time, 'sleep', lambda _: None)

        ok, message = node._wait_for_waypoint(waypoint, 1, 1)

        assert ok is True
        assert '到位超时' in message
        assert '当前实际位姿' in message
        assert published
        assert statuses[-1]['timeout_continue'] is True
        assert statuses[-1]['max_joint_error'] > node.joint_tolerance_rad
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_wait_for_waypoint_continues_without_fresh_joint_feedback(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    published = []
    statuses = []

    class Publisher:
        def publish(self, msg):
            published.append(msg)

    try:
        node.on_auto_status = statuses.append
        record_default_auto_waypoint(node)
        waypoint = node.auto_waypoints[0]
        node.latest_joint_state = None
        node.latest_joint_stamp = 0.0
        node.joint_command_pub = Publisher()
        node.move_timeout_sec = 0.1
        times = [0.0, 0.0, 0.0, 0.2]

        def fake_monotonic():
            return times.pop(0) if times else 0.2

        monkeypatch.setattr(handeye_node.time, 'monotonic', fake_monotonic)
        monkeypatch.setattr(handeye_node.time, 'sleep', lambda _: None)

        ok, message = node._wait_for_waypoint(waypoint, 1, 1)

        assert ok is True
        assert '关节反馈' in message
        assert '当前实际位姿' in message
        assert published
        assert statuses[-1]['timeout_continue'] is True
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_stop_auto_calibration_sets_stop_and_settle_can_stop():
    rclpy.init()
    node = HandEyeCalibNode()
    statuses = []
    try:
        node.on_auto_status = statuses.append
        record_default_auto_waypoint(node)

        ok, message = node.stop_auto_calibration()
        settle_ok, settle_message = node._settle_waypoint(node.auto_waypoints[0], 1, 1)

        assert ok is True
        assert '停止' in message
        assert node._auto_stop.is_set()
        assert statuses[-1]['state'] == 'stopped'
        assert settle_ok is False
        assert settle_message == '用户停止'
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_start_auto_calibration_rejects_second_start_while_thread_alive(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.min_num = 1
        record_default_auto_waypoint(node)
        started = []

        class FakeThread:
            def __init__(self, target, daemon):
                self.target = target
                self.daemon = daemon

            def start(self):
                started.append(self.target)

            def is_alive(self):
                return True

        monkeypatch.setattr(handeye_node.threading, 'Thread', FakeThread)

        ok, message = node.start_auto_calibration()
        second_ok, second_message = node.start_auto_calibration()

        assert ok is True
        assert '启动' in message
        assert second_ok is False
        assert '正在运行' in second_message
        assert len(started) == 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_destroy_node_clears_finished_auto_worker():
    rclpy.init()
    node = HandEyeCalibNode()
    destroyed = False

    class FakeThread:
        def is_alive(self):
            return False

    try:
        node._auto_thread = FakeThread()

        result = node.destroy_node()
        destroyed = True

        assert result is not False
        assert node._auto_stop.is_set()
        assert node._auto_thread is None
    finally:
        if not destroyed:
            node.destroy_node()
        rclpy.shutdown()


def test_destroy_node_does_not_destroy_when_auto_worker_will_not_stop():
    rclpy.init()
    node = HandEyeCalibNode()
    joined = []
    cleaned = False

    class StuckThread:
        def is_alive(self):
            return True

        def join(self, timeout=None):
            joined.append(timeout)

    try:
        node._auto_thread = StuckThread()

        result = node.destroy_node()

        assert result is False
        assert node._auto_stop.is_set()
        assert joined == []
    finally:
        node._auto_thread = None
        node.destroy_node()
        cleaned = True
        rclpy.shutdown()
        assert cleaned


def test_stop_auto_calibration_returns_while_result_callback_is_blocked():
    rclpy.init()
    node = HandEyeCalibNode()
    callback_started = threading.Event()
    release_callback = threading.Event()
    stop_finished = []
    emit_thread = None
    stop_thread = None
    try:
        def blocked_callback(_result):
            callback_started.set()
            release_callback.wait(timeout=2.0)

        result = PoseData(translation=[0.0, 0.0, 0.0],
                          rotation_matrix=np.eye(3))
        emit_thread = threading.Thread(
            target=lambda: node._emit_result_if_running(blocked_callback, result),
        )
        emit_thread.start()
        node._auto_thread = emit_thread
        assert callback_started.wait(timeout=1.0)

        stop_thread = threading.Thread(target=lambda: stop_finished.append(node.stop_auto_calibration()))
        stop_thread.start()
        stop_thread.join(timeout=0.1)

        assert stop_finished == [(True, '正在停止自动标定')]
        assert node._auto_stop.is_set()
    finally:
        release_callback.set()
        if stop_thread is not None:
            stop_thread.join(timeout=1.0)
        if emit_thread is not None:
            emit_thread.join(timeout=1.0)
        node._auto_thread = None
        node.destroy_node()
        rclpy.shutdown()


def test_destroy_node_returns_false_while_result_callback_is_blocked():
    rclpy.init()
    node = HandEyeCalibNode()
    callback_started = threading.Event()
    release_callback = threading.Event()
    destroy_results = []
    emit_thread = None
    destroy_thread = None
    try:
        def blocked_callback(_result):
            callback_started.set()
            release_callback.wait(timeout=2.0)

        result = PoseData(translation=[0.0, 0.0, 0.0],
                          rotation_matrix=np.eye(3))
        emit_thread = threading.Thread(
            target=lambda: node._emit_result_if_running(blocked_callback, result),
        )
        emit_thread.start()
        node._auto_thread = emit_thread
        assert callback_started.wait(timeout=1.0)

        destroy_thread = threading.Thread(target=lambda: destroy_results.append(node.destroy_node()))
        destroy_thread.start()
        destroy_thread.join(timeout=0.1)

        assert destroy_results == [False]
        assert node._auto_stop.is_set()
    finally:
        release_callback.set()
        if destroy_thread is not None:
            destroy_thread.join(timeout=1.0)
        if emit_thread is not None:
            emit_thread.join(timeout=1.0)
        node._auto_thread = None
        node.destroy_node()
        rclpy.shutdown()


def test_auto_loop_stop_after_compute_skips_base_result_and_done(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    statuses = []
    base_results = []
    try:
        node.min_num = 1
        node.on_auto_status = statuses.append
        node.on_base_result = base_results.append
        record_default_auto_waypoint(node)

        monkeypatch.setattr(node, '_wait_for_waypoint', lambda waypoint, index, total: (True, '到位'))
        monkeypatch.setattr(node, '_settle_waypoint', lambda waypoint, index, total: (True, '静止'))
        monkeypatch.setattr(node, '_wait_for_fresh_sample_inputs',
                            lambda min_sample_stamp, waypoint, index, total: (True, '采样输入已刷新'))

        def collect_sample(min_board_stamp=None, min_piper_stamp=None):
            append_collected_sample(node)
            return True, '采样'

        monkeypatch.setattr(node, 'collect_sample', collect_sample)

        def fake_compute(emit=True):
            assert emit is False
            node._auto_stop.set()
            node.result = PoseData(translation=[0.1, 0.0, 0.0],
                                   rotation_matrix=np.eye(3))
            return True, node.result

        monkeypatch.setattr(node, 'compute', fake_compute)
        monkeypatch.setattr(node, 'camera_pose_in_base',
                            lambda: (True, PoseData(translation=[0.2, 0.0, 0.0],
                                                    rotation_matrix=np.eye(3))))

        ok, message = node._run_auto_calibration_loop()

        assert ok is False
        assert message == '用户停止'
        assert statuses[-1]['state'] == 'stopped'
        assert base_results == []
        assert all(status['state'] != 'done' for status in statuses)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_auto_loop_stop_during_base_pose_skips_base_result_and_done(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    statuses = []
    base_results = []
    try:
        node.min_num = 1
        node.on_auto_status = statuses.append
        node.on_base_result = base_results.append
        record_default_auto_waypoint(node)

        monkeypatch.setattr(node, '_wait_for_waypoint', lambda waypoint, index, total: (True, '到位'))
        monkeypatch.setattr(node, '_settle_waypoint', lambda waypoint, index, total: (True, '静止'))
        monkeypatch.setattr(node, '_wait_for_fresh_sample_inputs',
                            lambda min_sample_stamp, waypoint, index, total: (True, '采样输入已刷新'))

        def collect_sample(min_board_stamp=None, min_piper_stamp=None):
            append_collected_sample(node)
            return True, '采样'

        monkeypatch.setattr(node, 'collect_sample', collect_sample)
        monkeypatch.setattr(node, 'compute',
                            lambda emit=True: (True, PoseData(translation=[0.1, 0.0, 0.0],
                                                              rotation_matrix=np.eye(3))))

        def stop_during_base():
            node._auto_stop.set()
            return True, PoseData(translation=[0.2, 0.0, 0.0],
                                  rotation_matrix=np.eye(3))

        monkeypatch.setattr(node, 'camera_pose_in_base', stop_during_base)

        ok, message = node._run_auto_calibration_loop()

        assert ok is False
        assert message == '用户停止'
        assert statuses[-1]['state'] == 'stopped'
        assert base_results == []
        assert all(status['state'] != 'done' for status in statuses)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_auto_loop_waits_for_fresh_sample_inputs_before_collecting(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    slept = []
    collected = []
    try:
        node.min_num = 1
        node.sample_wait_timeout_sec = 0.2
        record_default_auto_waypoint(node)
        node._last_live_pose = PoseData(translation=[0.0, 0.0, 0.5],
                                        rotation_matrix=np.eye(3))
        node._last_live_pose_stamp = 9.9
        node.latest_piper_pose = make_pose_msg(position=(0.2, 0.0, 0.3))
        node.latest_piper_stamp = 9.9
        current_time = [1.0]

        def fake_settle(waypoint, index, total):
            current_time[0] = 10.0
            return True, '静止'

        def fake_sleep(seconds):
            slept.append(seconds)
            current_time[0] += max(float(seconds), 0.01)
            node._last_live_pose_stamp = current_time[0]
            node.latest_piper_stamp = current_time[0]

        def fake_collect_sample(min_board_stamp=None, min_piper_stamp=None):
            assert slept
            assert node._last_live_pose_stamp >= min_board_stamp
            assert node.latest_piper_stamp >= min_piper_stamp
            collected.append((min_board_stamp, min_piper_stamp))
            append_collected_sample(node)
            return True, '采样'

        monkeypatch.setattr(node, '_wait_for_waypoint', lambda waypoint, index, total: (True, '到位'))
        monkeypatch.setattr(node, '_settle_waypoint', fake_settle)
        monkeypatch.setattr(handeye_node.time, 'monotonic', lambda: current_time[0])
        monkeypatch.setattr(handeye_node.time, 'sleep', fake_sleep)
        monkeypatch.setattr(node, 'collect_sample', fake_collect_sample)
        monkeypatch.setattr(node, 'compute',
                            lambda emit=True: (True, PoseData(translation=[0.0, 0.0, 0.0],
                                                              rotation_matrix=np.eye(3))))
        monkeypatch.setattr(node, 'camera_pose_in_base', lambda: (False, 'skip'))

        ok, message = node._run_auto_calibration_loop()

        assert ok is True
        assert message == '自动标定完成'
        assert collected
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_auto_loop_requires_fresh_board_pose_after_settle(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.min_num = 1
        node.sample_wait_timeout_sec = 0.0
        record_default_auto_waypoint(node)
        stale_pose = PoseData(translation=[0.0, 0.0, 0.5],
                              rotation_matrix=np.eye(3))
        node._last_live_pose = stale_pose
        node._last_live_pose_stamp = 1.0
        times = iter([10.0])

        monkeypatch.setattr(node, '_wait_for_waypoint', lambda waypoint, index, total: (True, '到位'))
        monkeypatch.setattr(node, '_settle_waypoint', lambda waypoint, index, total: (True, '静止'))
        monkeypatch.setattr(handeye_node.time, 'monotonic', lambda: next(times, 10.0))

        ok, message = node._run_auto_calibration_loop()

        assert ok is False
        assert '新的标定板图像' in message
        assert node._auto_status['state'] == 'error'
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_auto_loop_requires_fresh_piper_pose_after_settle(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.min_num = 1
        node.sample_wait_timeout_sec = 0.0
        record_default_auto_waypoint(node)
        node._last_live_pose = PoseData(translation=[0.0, 0.0, 0.5],
                                        rotation_matrix=np.eye(3))
        node._last_live_pose_stamp = 11.0
        node.latest_piper_stamp = 9.5
        current_time = [1.0]

        def fake_settle(waypoint, index, total):
            current_time[0] = 10.0
            return True, '静止'

        monkeypatch.setattr(node, '_wait_for_waypoint', lambda waypoint, index, total: (True, '到位'))
        monkeypatch.setattr(node, '_settle_waypoint', fake_settle)
        monkeypatch.setattr(handeye_node.time, 'monotonic', lambda: current_time[0])

        ok, message = node._run_auto_calibration_loop()

        assert ok is False
        assert '新的 piper 位姿' in message
        assert node._auto_status['state'] == 'error'
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_auto_loop_rejects_board_pose_from_during_settle(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.min_num = 1
        node.sample_wait_timeout_sec = 0.0
        record_default_auto_waypoint(node)
        node._last_live_pose = PoseData(translation=[0.0, 0.0, 0.5],
                                        rotation_matrix=np.eye(3))
        node._last_live_pose_stamp = 5.0
        current_time = [1.0]

        def fake_settle(waypoint, index, total):
            current_time[0] = 10.0
            return True, '静止'

        monkeypatch.setattr(node, '_wait_for_waypoint', lambda waypoint, index, total: (True, '到位'))
        monkeypatch.setattr(node, '_settle_waypoint', fake_settle)
        monkeypatch.setattr(handeye_node.time, 'monotonic', lambda: current_time[0])

        ok, message = node._run_auto_calibration_loop()

        assert ok is False
        assert '新的标定板图像' in message
        assert node._auto_status['state'] == 'error'
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_collect_sample_uses_single_board_pose_snapshot(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node._piper_cb(make_pose_msg(position=(0.2, 0.3, 0.4)))
        board_pose = PoseData(translation=[0.0, 0.0, 0.5],
                              rotation_matrix=np.eye(3))
        board_stamp = time.monotonic()
        node._last_live_pose = None
        node._last_live_pose_stamp = 0.0

        def snapshot():
            node._last_live_pose = None
            node._last_live_pose_stamp = 0.0
            return board_pose, board_stamp, make_charuco_observation()

        monkeypatch.setattr(node, '_board_sample_snapshot', snapshot, raising=False)

        ok, message = node.collect_sample(min_board_stamp=board_stamp - 0.1)

        assert ok is True
        assert '已采集 1/' in message
        assert node.marker_poses == [board_pose]
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_collect_sample_requires_stamps_strictly_after_minimum():
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        min_stamp = time.monotonic()
        node.latest_piper_pose = make_pose_msg(position=(0.2, 0.3, 0.4))
        node.latest_piper_stamp = min_stamp
        node._last_live_pose = PoseData(translation=[0.0, 0.0, 0.5],
                                        rotation_matrix=np.eye(3))
        node._last_live_pose_stamp = min_stamp

        ok, message = node.collect_sample(min_board_stamp=min_stamp,
                                          min_piper_stamp=min_stamp - 0.1)
        assert ok is False
        assert '新的标定板图像' in message

        node._last_live_pose_stamp = min_stamp + 0.1
        ok, message = node.collect_sample(min_board_stamp=min_stamp - 0.1,
                                          min_piper_stamp=min_stamp)
        assert ok is False
        assert '新的 piper 位姿' in message
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_auto_loop_preserves_existing_samples_when_stopped_before_sampling(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.min_num = 1
        record_default_auto_waypoint(node)
        old_pose = PoseData(translation=[9.0, 0.0, 0.0],
                            rotation_matrix=np.eye(3))
        old_marker = PoseData(translation=[0.0, 9.0, 0.0],
                              rotation_matrix=np.eye(3))
        old_initial = PoseData(translation=[8.0, 0.0, 0.0],
                               rotation_matrix=np.eye(3))
        old_refinement = {
            'available': True,
            'accepted': True,
            'refined_pose': old_pose,
        }
        node.piper_poses = [old_pose]
        node.marker_poses = [old_marker]
        node.result = old_pose
        node.initial_result = old_initial
        node.refinement_report = old_refinement

        def stop_before_sampling(waypoint, index, total):
            node._auto_stop.set()
            return False, '用户停止'

        monkeypatch.setattr(node, '_wait_for_waypoint', stop_before_sampling)

        ok, message = node._run_auto_calibration_loop()

        assert ok is False
        assert message == '用户停止'
        assert node.piper_poses == [old_pose]
        assert node.marker_poses == [old_marker]
        assert node.result is old_pose
        assert node.initial_result is old_initial
        assert node.refinement_report is old_refinement
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_auto_loop_restores_existing_samples_when_stopped_after_partial_sampling(monkeypatch):
    rclpy.init()
    node = HandEyeCalibNode()
    try:
        node.min_num = 2
        record_auto_waypoints(node, node.min_num)
        old_pose = PoseData(translation=[9.0, 0.0, 0.0],
                            rotation_matrix=np.eye(3))
        old_marker = PoseData(translation=[0.0, 9.0, 0.0],
                              rotation_matrix=np.eye(3))
        new_pose = PoseData(translation=[1.0, 0.0, 0.0],
                            rotation_matrix=np.eye(3))
        new_marker = PoseData(translation=[0.0, 1.0, 0.0],
                              rotation_matrix=np.eye(3))
        node.piper_poses = [old_pose]
        node.marker_poses = [old_marker]
        node.result = old_pose
        sampled = []

        def wait_for_waypoint(waypoint, index, total):
            if index == 2:
                node._auto_stop.set()
                return False, '用户停止'
            return True, '到位'

        def collect_sample(min_board_stamp=None, min_piper_stamp=None):
            sampled.append(1)
            node.piper_poses.append(new_pose)
            node.marker_poses.append(new_marker)
            return True, '采样'

        monkeypatch.setattr(node, '_wait_for_waypoint', wait_for_waypoint)
        monkeypatch.setattr(node, '_settle_waypoint', lambda waypoint, index, total: (True, '静止'))
        monkeypatch.setattr(node, '_wait_for_fresh_sample_inputs',
                            lambda min_sample_stamp, waypoint, index, total: (True, '采样输入已刷新'))
        monkeypatch.setattr(node, 'collect_sample', collect_sample)

        ok, message = node._run_auto_calibration_loop()

        assert ok is False
        assert message == '用户停止'
        assert sampled == [1]
        assert len(node.piper_poses) == 1
        assert len(node.marker_poses) == 1
        assert node.piper_poses[0] is old_pose
        assert node.marker_poses[0] is old_marker
        assert node.result is old_pose
    finally:
        node.destroy_node()
        rclpy.shutdown()
