import numpy as np
import cv2
import cv2.aruco as aruco
from handeye_calibration_ros.charuco_detector import CharucoDetector, DetectionResult


def _make_detector():
    return CharucoDetector(squares_x=7, squares_y=5, square_length=0.04,
                           marker_length=0.02, dict_id=aruco.DICT_5X5_100)


def test_detects_drawn_board():
    det = _make_detector()
    board_img = det.draw_board((700, 500))
    bgr = cv2.cvtColor(board_img, cv2.COLOR_GRAY2BGR)
    result = det.detect(bgr, np.eye(3), np.zeros(5))
    assert result.board_detected
    assert result.num_corners >= 4
    assert result.annotated_image.shape == bgr.shape
    pose = det.board_pose(result)
    assert pose is not None
    assert pose.translation.shape == (3,)
    assert pose.rotation_matrix.shape == (3, 3)


def test_no_board_in_blank_image():
    blank = np.full((500, 700, 3), 255, dtype=np.uint8)
    det = _make_detector()
    result = det.detect(blank, np.eye(3), np.zeros(5))
    assert not result.board_detected
    assert det.board_pose(result) is None


def test_observation_maps_charuco_ids_to_image_and_object_points():
    det = _make_detector()
    corners = np.asarray([[[12.0, 34.0]], [[56.0, 78.0]]], dtype=np.float32)
    ids = np.asarray([[0], [3]], dtype=np.int32)
    result = DetectionResult(
        board_detected=True,
        charuco_corners=corners,
        charuco_ids=ids,
        rvec=np.zeros((3, 1)),
        tvec=np.zeros((3, 1)),
        annotated_image=np.zeros((10, 10, 3), dtype=np.uint8),
        num_corners=2,
    )

    observation = det.observation(result)

    assert observation.ids.tolist() == [0, 3]
    assert np.allclose(observation.image_points, [[12.0, 34.0], [56.0, 78.0]])
    assert np.allclose(observation.object_points, det.board.chessboardCorners[[0, 3]])


def test_observation_includes_image_size_from_frame_shape():
    det = _make_detector()
    corners = np.asarray(
        [[[10.0, 20.0]], [[30.0, 20.0]], [[10.0, 60.0]], [[30.0, 60.0]]],
        dtype=np.float32,
    )
    ids = np.asarray([[0], [1], [2], [3]], dtype=np.int32)
    result = DetectionResult(
        board_detected=True,
        charuco_corners=corners,
        charuco_ids=ids,
        rvec=np.zeros((3, 1)),
        tvec=np.zeros((3, 1)),
        annotated_image=np.zeros((100, 100, 3), dtype=np.uint8),
        num_corners=4,
    )

    observation = det.observation(result, image_shape=(100, 100, 3))

    assert observation.image_size == (100, 100)
    assert observation.coverage_ratio == 0.08
