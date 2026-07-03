#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure math for hand-eye calibration: pose conversions and solve.

Uses scipy for all rotation conversions (avoids tf_transformations, which
is broken against modern numpy in this environment).
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
import cv2


@dataclass
class PoseData:
    """A 6-DoF pose: translation (3,) + rotation matrix (3,3)."""
    translation: np.ndarray
    rotation_matrix: np.ndarray

    def __post_init__(self):
        self.translation = np.asarray(self.translation, dtype=float).reshape(3)
        self.rotation_matrix = np.asarray(self.rotation_matrix, dtype=float).reshape(3, 3)

    @classmethod
    def from_position_orientation(cls, position, orientation_xyzw, mode='eye_in_hand'):
        """Build a PoseData from position + quaternion (x, y, z, w).

        For eye_to_hand, the gripper->base transform is inverted to base->gripper
        (required by cv2.calibrateHandEye for the static-camera case).
        """
        R = Rotation.from_quat(orientation_xyzw).as_matrix()
        t = np.asarray(position, dtype=float).reshape(3)
        if mode == 'eye_to_hand':
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = t
            Tinv = np.linalg.inv(T)
            R = Tinv[:3, :3]
            t = Tinv[:3, 3]
        return cls(translation=t, rotation_matrix=R)

    @property
    def position(self):
        return self.translation.tolist()

    @property
    def quaternion(self):
        # scipy returns [x, y, z, w]
        return Rotation.from_matrix(self.rotation_matrix).as_quat().tolist()

    @property
    def rpy(self):
        # extrinsic xyz (matches tf_transformations default 'sxyz'), radians
        return Rotation.from_matrix(self.rotation_matrix).as_euler('XYZ').tolist()

    @property
    def matrix4(self):
        T = np.eye(4)
        T[:3, :3] = self.rotation_matrix
        T[:3, 3] = self.translation
        return T


def pose_from_position_rpy(position, rpy, degrees=False):
    """Build a PoseData using SciPy Rotation.from_euler('XYZ', ...)."""
    rotation = Rotation.from_euler('XYZ', rpy, degrees=degrees).as_matrix()
    return PoseData(translation=position, rotation_matrix=rotation)


def pose_from_matrix4(matrix):
    """Build a PoseData from a 4x4 homogeneous transform."""
    matrix = np.asarray(matrix, dtype=float).reshape(4, 4)
    return PoseData(translation=matrix[:3, 3], rotation_matrix=matrix[:3, :3])


def compose_poses(left, right):
    """Return left * right for two PoseData transforms."""
    return pose_from_matrix4(left.matrix4 @ right.matrix4)


def compute_handeye(piper_poses, marker_poses, mode='eye_in_hand'):
    """Solve hand-eye calibration.

    piper_poses: list[PoseData] built with from_position_orientation(..., mode=mode)
                 (eye_to_hand already inverted there).
    marker_poses: list[PoseData] of target->camera transforms (never inverted).
    Returns PoseData result. Raises ValueError on bad sample counts.
    """
    if len(piper_poses) != len(marker_poses):
        raise ValueError("piper and marker sample counts differ")
    if len(piper_poses) < 5:
        raise ValueError("calibration requires at least 5 sample pairs")
    R_gripper2base = [p.rotation_matrix for p in piper_poses]
    t_gripper2base = [p.translation for p in piper_poses]
    R_target2cam = [m.rotation_matrix for m in marker_poses]
    t_target2cam = [m.translation for m in marker_poses]
    ret_R, ret_t = cv2.calibrateHandEye(R_gripper2base, t_gripper2base,
                                        R_target2cam, t_target2cam)
    return PoseData(translation=ret_t.flatten(), rotation_matrix=ret_R)
