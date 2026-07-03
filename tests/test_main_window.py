import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt5 import QtWidgets
from handeye_calibration_ros.main_window import MainWindow


class StubNode:
    mode = 'eye_in_hand'
    min_num = 10
    image_topic = '/cam_onarm/camera/color/image_raw'
    camera_info_topic = '/cam_onarm/camera/color/camera_info'
    piper_topic = '/end_pose'
    squares_x = 14
    squares_y = 9
    square_length = 0.020
    marker_length = 0.015
    aruco_dict_name = 'DICT_5X5_100'
    result_save_path = './result'
    camera_serial = ''
    auto_waypoints = []
    joint_feedback_topic = '/joint_states_single'
    joint_command_topic = '/joint_states'
    joint_tolerance_rad = 0.020
    move_timeout_sec = 20.0
    settle_sec = 1.0
    joint_command_speed = 30.0
    min_charuco_corners = 30
    min_charuco_coverage = 0.08

    @staticmethod
    def enumerate_cameras():
        return []

    # class-level hooks so the test can assert MainWindow replaces them via
    # `node.on_frame != StubNode.on_frame`. MainWindow.__init__ reassigns the
    # instance attributes to the SignalBridge emitters.
    on_frame = staticmethod(lambda *a: None)
    on_status = staticmethod(lambda *a: None)
    on_result = staticmethod(lambda *a: None)
    on_auto_status = staticmethod(lambda *a: None)
    on_base_result = staticmethod(lambda *a: None)

    def __init__(self):
        self.calls = []
        self.applied_params = None

    def apply_params(self, **kw):
        self.applied_params = kw

    def collect_sample(self):
        return True, 'ok'

    def remove_last_sample(self):
        return True, 'ok'

    def reset_samples(self):
        pass

    def compute(self):
        return True, 'ok'

    def record_auto_waypoint(self):
        self.calls.append('record')
        return True, '已记录 P01'

    def remove_last_auto_waypoint(self):
        self.calls.append('delete')
        return True, '已删除 P01'

    def save_auto_waypoints(self, path):
        return True, path

    def load_auto_waypoints(self, path):
        return True, path

    def start_auto_calibration(self):
        self.calls.append('run')
        return True, '自动标定已启动'

    def stop_auto_calibration(self):
        self.calls.append('stop')
        return True, '正在停止自动标定'

    def publish_zero_joint_command(self):
        self.calls.append('zero')
        return True, '已发布 joints=0 验证姿态'

    def refresh_base_result(self):
        return True, '已刷新相机 @ base'

    def build_calibration_report(self):
        return {
            'version': 2,
            'mode': self.mode,
            'quality': {
                'pixel_reprojection': {
                    'available': True,
                    'rms_px': 0.42,
                    'mean_px': 0.30,
                    'max_px': 0.90,
                    'p95_px': 0.75,
                    'sample_count': 10,
                    'point_count': 200,
                },
            },
            'refinement': {
                'available': True,
                'accepted': True,
                'initial_quality': {
                    'pixel_reprojection': {
                        'available': True,
                        'rms_px': 2.5,
                    },
                },
                'refined_quality': {
                    'pixel_reprojection': {
                        'available': True,
                        'rms_px': 0.42,
                    },
                },
                'delta': {
                    'translation_norm_m': 0.0016,
                    'rotation_angle_rad': 0.00314159,
                },
            },
            'sample_filter': {
                'available': True,
                'drop_count': 4,
                'total_samples': 10,
                'drop_fraction': 0.4,
                'dropped_sample_indices': [9, 8, 7, 6],
                'per_sample': [
                    {
                        'sample_index': index,
                        'display_index': index + 1,
                        'rms_px': float(index + 1),
                        'point_count': 30 + index,
                        'used_in_final': index < 6,
                    }
                    for index in range(10)
                ],
            },
        }


def test_window_constructs_and_signals_routed():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)
    # node hooks must have been replaced by the bridge emitters
    assert node.on_frame != StubNode.on_frame
    assert w.collect_btn.text() == '采集样本'
    # status + result slots run without error
    w._update_status({'image_ok': True, 'cam_info_ok': False, 'piper_ok': True,
                      'board_ok': False, 'collected': 3, 'min_num': 10,
                      'live_pose': None})
    assert '3 / 10' in w.count_label.text()
    w.deleteLater()
    app.processEvents()


def test_piper_chip_requires_fresh_feedback():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    w._update_status({'image_ok': True, 'cam_info_ok': True,
                      'piper_ok': True, 'piper_fresh': False,
                      'board_ok': True, 'collected': 0, 'min_num': 10,
                      'live_pose': None})
    assert w.chip_piper.objectName() == 'chipOff'

    w._update_status({'image_ok': True, 'cam_info_ok': True,
                      'piper_ok': True, 'piper_fresh': True,
                      'board_ok': True, 'collected': 0, 'min_num': 10,
                      'live_pose': None})
    assert w.chip_piper.objectName() == 'chipOn'

    w.deleteLater()
    app.processEvents()


def test_on_frame_two_args_renders_without_crash():
    """Regression: node calls on_frame(frame, live_pose) with TWO args, but
    frame_signal carries one. The wiring must adapt (was a TypeError live)."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)
    frame = (np.zeros((12, 12, 3), dtype=np.uint8) + 40)
    node.on_frame(frame, None)            # two args — must not raise
    app.processEvents()                   # deliver the queued signal
    assert w.video_label.pixmap() is not None   # _update_frame rendered it
    w.deleteLater()
    app.processEvents()


def test_auto_calibration_controls_exist():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    assert w.auto_record_btn.text() == '记录当前点'
    assert w.auto_run_btn.text() == '一键标定'
    assert w.auto_stop_btn.text() == '停止'
    assert w.zero_refresh_btn.text() == '移动到 joints=0 并刷新'

    w.deleteLater()
    app.processEvents()


def test_auto_status_updates_label():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    w._update_auto_status({
        'state': 'moving',
        'message': 'P01 移动中',
        'waypoint_count': 3,
        'min_num': 10,
        'max_joint_error': 0.0123,
    })

    assert 'P01 移动中' in w.auto_status_label.text()
    assert '3 / 10' in w.auto_count_label.text()

    w.deleteLater()
    app.processEvents()


def test_auto_buttons_call_node_methods():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    w.auto_record_btn.click()
    w.auto_delete_btn.click()
    w.auto_run_btn.click()
    w.auto_stop_btn.click()
    w.zero_refresh_btn.click()

    assert node.calls == ['record', 'delete', 'run', 'stop', 'zero']

    w.deleteLater()
    app.processEvents()


def test_apply_params_includes_sample_quality_gate_values():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    assert w.min_charuco_corners_spin.value() == 30
    assert abs(w.min_charuco_coverage_spin.value() - 0.08) < 1e-12

    w.min_charuco_corners_spin.setValue(45)
    w.min_charuco_coverage_spin.setValue(0.12)
    w.apply_btn.click()

    assert node.applied_params['min_charuco_corners'] == 45
    assert node.applied_params['min_charuco_coverage'] == 0.12

    w.deleteLater()
    app.processEvents()


def test_base_result_appends_to_result_console():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    class Pose:
        translation = np.asarray([1.0, 2.0, 3.0])
        rpy = np.asarray([0.1, 0.2, 0.3])

    w.result_edit.setPlainText('existing')
    w._update_base_result(Pose())

    text = w.result_edit.toPlainText()
    assert 'existing' in text
    assert '相机 @ base' in text
    assert '+1.00000' in text

    w.deleteLater()
    app.processEvents()


def test_window_minimum_height_stays_compact_with_auto_controls():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    assert w.minimumSizeHint().height() <= 760

    w.deleteLater()
    app.processEvents()


def test_base_result_replaces_previous_base_section():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    class FirstPose:
        translation = np.asarray([1.0, 2.0, 3.0])
        rpy = np.asarray([0.1, 0.2, 0.3])

    class SecondPose:
        translation = np.asarray([4.0, 5.0, 6.0])
        rpy = np.asarray([0.4, 0.5, 0.6])

    w.result_edit.setPlainText('existing')
    w._update_base_result(FirstPose())
    w._update_base_result(SecondPose())

    text = w.result_edit.toPlainText()
    assert text.count('相机 @ base') == 1
    assert '+4.00000' in text
    assert '+1.00000' not in text

    w.deleteLater()
    app.processEvents()


def test_result_dict_uses_full_node_calibration_report():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    class Pose:
        translation = np.asarray([1.0, 2.0, 3.0])
        quaternion = [0.0, 0.0, 0.0, 1.0]
        rpy = [0.0, 0.0, 0.0]
        matrix4 = np.eye(4)

        @property
        def position(self):
            return self.translation.tolist()

    w._update_result(Pose())
    result = w._result_dict()

    assert result['version'] == 2
    assert result['quality']['pixel_reprojection']['rms_px'] == 0.42
    assert 'position' not in result

    w.deleteLater()
    app.processEvents()


def test_result_console_shows_refinement_summary():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    node = StubNode()
    w = MainWindow(node)

    class Pose:
        translation = np.asarray([1.0, 2.0, 3.0])
        quaternion = [0.0, 0.0, 0.0, 1.0]
        rpy = [0.0, 0.0, 0.0]
        matrix4 = np.eye(4)

    w._update_result(Pose())

    text = w.result_edit.toPlainText()
    assert '质量评估 · 像素级重投影' in text
    assert '重投影优化' in text
    assert '2.500 -> 0.420 px' in text
    assert '1.60 mm' in text
    assert '0.180 deg' in text
    assert '自动剔除样本: 4/10' in text
    assert '逐样本 RMS (px/角点):' in text
    assert 'P01: 1.000 / 30' in text
    assert 'P07: 7.000 / 36 剔除' in text
    assert 'P10: 10.000 / 39 剔除' in text

    w.deleteLater()
    app.processEvents()
