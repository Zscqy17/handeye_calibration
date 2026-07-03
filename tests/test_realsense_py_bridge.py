import importlib

from builtin_interfaces.msg import Time

from handeye_calibration_ros.realsense_py_bridge import camera_info_from_intrinsics


class Intrinsics:
    width = 640
    height = 480
    fx = 501.0
    fy = 502.0
    ppx = 319.5
    ppy = 239.5
    coeffs = [0.1, -0.2, 0.0, 0.0, 0.05]


def test_module_imports_without_importing_pyrealsense2_at_top_level():
    module = importlib.import_module('handeye_calibration_ros.realsense_py_bridge')

    assert hasattr(module, 'RealSensePyBridge')


def test_camera_info_from_intrinsics_maps_k_p_and_distortion():
    stamp = Time(sec=1, nanosec=2)

    msg = camera_info_from_intrinsics(Intrinsics(), stamp=stamp, frame_id='camera_color_optical_frame')

    assert msg.header.stamp == stamp
    assert msg.header.frame_id == 'camera_color_optical_frame'
    assert msg.width == 640
    assert msg.height == 480
    assert list(msg.k) == [501.0, 0.0, 319.5, 0.0, 502.0, 239.5, 0.0, 0.0, 1.0]
    assert list(msg.p) == [501.0, 0.0, 319.5, 0.0, 0.0, 502.0, 239.5, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert list(msg.d) == [0.1, -0.2, 0.0, 0.0, 0.05]
