#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ChArUco board detection + pose estimation (OpenCV 4.5.4 API)."""
from dataclasses import dataclass
import numpy as np
import cv2
import cv2.aruco as aruco

from handeye_calibration_ros.pose_math import PoseData
from handeye_calibration_ros.calibration_report import CharucoObservation


@dataclass
class DetectionResult:
    board_detected: bool
    charuco_corners: object   # np.ndarray (N,1,2) or None
    charuco_ids: object       # np.ndarray (N,1) or None
    rvec: object              # np.ndarray (3,1) or None
    tvec: object              # np.ndarray (3,1) or None
    annotated_image: np.ndarray
    num_corners: int


class CharucoDetector:
    def __init__(self, squares_x=14, squares_y=9, square_length=0.020,
                 marker_length=0.015, dict_id=aruco.DICT_5X5_100):
        self.squares_x = int(squares_x)
        self.squares_y = int(squares_y)
        self.square_length = float(square_length)
        self.marker_length = float(marker_length)
        self.dictionary = self._get_dictionary(dict_id)
        self.parameters = self._create_detector_parameters()
        self.board = self._create_charuco_board()
        self._charuco_detector = None
        if hasattr(aruco, 'CharucoDetector'):
            self._charuco_detector = aruco.CharucoDetector(self.board)

    def _get_dictionary(self, dict_id):
        if hasattr(aruco, 'Dictionary_get'):
            return aruco.Dictionary_get(dict_id)
        return aruco.getPredefinedDictionary(dict_id)

    def _create_detector_parameters(self):
        if hasattr(aruco, 'DetectorParameters_create'):
            return aruco.DetectorParameters_create()
        return aruco.DetectorParameters()

    def _create_charuco_board(self):
        if hasattr(aruco, 'CharucoBoard_create'):
            return aruco.CharucoBoard_create(
                self.squares_x, self.squares_y,
                self.square_length, self.marker_length, self.dictionary)
        return aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            self.square_length,
            self.marker_length,
            self.dictionary)

    def draw_board(self, out_size):
        if hasattr(self.board, 'draw'):
            return self.board.draw(out_size)
        return self.board.generateImage(out_size)

    def detect(self, image_bgr, camera_matrix, dist_coeffs):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        annotated = image_bgr.copy()
        result = DetectionResult(board_detected=False, charuco_corners=None,
                                 charuco_ids=None, rvec=None, tvec=None,
                                 annotated_image=annotated, num_corners=0)
        if self._charuco_detector is not None and not hasattr(aruco, 'detectMarkers'):
            return self._detect_modern(gray, annotated, camera_matrix, dist_coeffs, result)

        marker_corners, marker_ids, _ = aruco.detectMarkers(
            gray, self.dictionary, parameters=self.parameters)
        if marker_ids is None or len(marker_ids) == 0:
            return result
        aruco.drawDetectedMarkers(annotated, marker_corners, marker_ids)
        retval, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, gray, self.board)
        if retval < 4 or charuco_corners is None or len(charuco_corners) < 4:
            return result
        aruco.drawDetectedCornersCharuco(annotated, charuco_corners, charuco_ids)
        rvec = np.empty((3, 1))
        tvec = np.empty((3, 1))
        valid, rvec, tvec = aruco.estimatePoseCharucoBoard(
            charuco_corners, charuco_ids, self.board,
            camera_matrix, dist_coeffs, rvec, tvec)
        if not valid:
            return result
        self._draw_axes(annotated, camera_matrix, dist_coeffs, rvec, tvec)
        result.board_detected = True
        result.charuco_corners = charuco_corners
        result.charuco_ids = charuco_ids
        result.rvec = rvec
        result.tvec = tvec
        result.num_corners = int(len(charuco_corners))
        return result

    def _detect_modern(self, gray, annotated, camera_matrix, dist_coeffs, result):
        charuco_corners, charuco_ids, marker_corners, marker_ids = self._charuco_detector.detectBoard(gray)
        if marker_ids is None or len(marker_ids) == 0:
            return result
        aruco.drawDetectedMarkers(annotated, marker_corners, marker_ids)
        if charuco_ids is None or charuco_corners is None or len(charuco_corners) < 4:
            return result
        aruco.drawDetectedCornersCharuco(annotated, charuco_corners, charuco_ids)
        obj_points, img_points = self.board.matchImagePoints(charuco_corners, charuco_ids)
        valid, rvec, tvec = cv2.solvePnP(obj_points, img_points, camera_matrix, dist_coeffs)
        if not valid:
            return result
        self._draw_axes(annotated, camera_matrix, dist_coeffs, rvec, tvec)
        result.board_detected = True
        result.charuco_corners = charuco_corners
        result.charuco_ids = charuco_ids
        result.rvec = rvec
        result.tvec = tvec
        result.num_corners = int(len(charuco_corners))
        return result

    def _draw_axes(self, annotated, camera_matrix, dist_coeffs, rvec, tvec):
        axis_length = self.square_length * 0.5
        if hasattr(aruco, 'drawAxis'):
            aruco.drawAxis(annotated, camera_matrix, dist_coeffs, rvec, tvec,
                           axis_length)
        else:
            cv2.drawFrameAxes(annotated, camera_matrix, dist_coeffs, rvec, tvec,
                              axis_length)

    def board_pose(self, result):
        """Return PoseData (target->camera) for the board, or None."""
        if not result.board_detected:
            return None
        R, _ = cv2.Rodrigues(result.rvec)
        return PoseData(translation=result.tvec.flatten(), rotation_matrix=R)

    def observation(self, result, image_shape=None):
        """Return image/object ChArUco corner correspondences, or None."""
        if (not result.board_detected
                or result.charuco_corners is None
                or result.charuco_ids is None):
            return None
        ids = np.asarray(result.charuco_ids, dtype=np.int32).reshape(-1)
        image_points = np.asarray(result.charuco_corners, dtype=float).reshape(-1, 2)
        object_points = self.charuco_object_points(ids)
        image_size = None
        if image_shape is not None:
            shape = np.asarray(image_shape, dtype=int).reshape(-1)
            if len(shape) >= 2:
                image_size = (int(shape[1]), int(shape[0]))
        return CharucoObservation(
            ids=ids,
            image_points=image_points,
            object_points=object_points,
            image_size=image_size,
        )

    def charuco_object_points(self, ids):
        """Map ChArUco corner ids to board-frame 3D coordinates in meters."""
        ids = np.asarray(ids, dtype=np.int32).reshape(-1)
        if hasattr(self.board, 'chessboardCorners'):
            corners = np.asarray(self.board.chessboardCorners, dtype=float)
        elif hasattr(self.board, 'getChessboardCorners'):
            corners = np.asarray(self.board.getChessboardCorners(), dtype=float)
        else:
            raise ValueError('OpenCV CharucoBoard does not expose chessboard corners')
        if np.any(ids < 0) or np.any(ids >= len(corners)):
            raise ValueError('ChArUco corner id outside board range')
        return corners[ids].reshape(-1, 3)
