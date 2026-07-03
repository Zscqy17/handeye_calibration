#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calibration reporting and pixel reprojection quality metrics."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from handeye_calibration_ros.pose_math import PoseData, compose_poses, pose_from_matrix4


@dataclass
class CharucoObservation:
    """Image-space ChArUco corners and matching board object points."""
    ids: object
    image_points: object
    object_points: object
    image_size: object = None
    coverage_ratio: object = None

    def __post_init__(self):
        self.ids = np.asarray(self.ids, dtype=np.int32).reshape(-1)
        self.image_points = np.asarray(self.image_points, dtype=float).reshape(-1, 2)
        self.object_points = np.asarray(self.object_points, dtype=float).reshape(-1, 3)
        if not (len(self.ids) == len(self.image_points) == len(self.object_points)):
            raise ValueError('charuco observation lengths differ')
        self.image_size = self._normalize_image_size(self.image_size)
        if self.coverage_ratio is None:
            self.coverage_ratio = self._compute_coverage_ratio()
        else:
            self.coverage_ratio = float(self.coverage_ratio)

    @staticmethod
    def _normalize_image_size(image_size):
        if image_size is None:
            return None
        values = np.asarray(image_size, dtype=float).reshape(-1)
        if len(values) < 2:
            raise ValueError('image_size must contain width and height')
        width = int(values[0])
        height = int(values[1])
        if width <= 0 or height <= 0:
            raise ValueError('image_size must be positive')
        return width, height

    def _compute_coverage_ratio(self):
        if self.image_size is None:
            return None
        if len(self.image_points) == 0:
            return 0.0
        width, height = self.image_size
        min_xy = np.min(self.image_points, axis=0)
        max_xy = np.max(self.image_points, axis=0)
        bbox = np.maximum(max_xy - min_xy, 0.0)
        image_area = float(width * height)
        if image_area <= 0.0:
            return None
        coverage = float((bbox[0] * bbox[1]) / image_area)
        if not np.isfinite(coverage):
            return None
        return max(0.0, min(1.0, coverage))

    @property
    def point_count(self):
        return int(len(self.ids))

    def to_dict(self):
        return {
            'ids': self.ids.astype(int).tolist(),
            'image_points_px': self.image_points.tolist(),
            'object_points_m': self.object_points.tolist(),
            'point_count': self.point_count,
            'image_size_px': list(self.image_size) if self.image_size is not None else None,
            'coverage_ratio': self.coverage_ratio,
        }


def pose_to_dict(pose):
    if pose is None:
        return None
    return {
        'position': pose.position,
        'orientation_xyzw': pose.quaternion,
        'rpy_rad': pose.rpy,
        'matrix4': pose.matrix4.tolist(),
    }


def invert_pose(pose):
    return pose_from_matrix4(np.linalg.inv(pose.matrix4))


def _average_poses(poses):
    translations = np.asarray([pose.translation for pose in poses], dtype=float)
    rotations = Rotation.from_matrix([pose.rotation_matrix for pose in poses])
    try:
        mean_rotation = rotations.mean().as_matrix()
    except Exception:
        mean_rotation = poses[0].rotation_matrix
    return PoseData(
        translation=np.mean(translations, axis=0),
        rotation_matrix=mean_rotation,
    )


def _pose_consistency(poses):
    if not poses:
        return {
            'available': False,
            'reason': 'no poses',
        }
    mean_pose = _average_poses(poses)
    translation_errors = np.asarray([
        np.linalg.norm(pose.translation - mean_pose.translation)
        for pose in poses
    ], dtype=float)
    mean_rotation = Rotation.from_matrix(mean_pose.rotation_matrix)
    rotation_errors = np.asarray([
        np.linalg.norm((mean_rotation.inv() * Rotation.from_matrix(pose.rotation_matrix)).as_rotvec())
        for pose in poses
    ], dtype=float)
    return {
        'available': True,
        'sample_count': int(len(poses)),
        'mean_pose': pose_to_dict(mean_pose),
        'translation_rms_m': float(math.sqrt(np.mean(np.square(translation_errors)))),
        'translation_max_m': float(np.max(translation_errors)),
        'rotation_rms_rad': float(math.sqrt(np.mean(np.square(rotation_errors)))),
        'rotation_max_rad': float(np.max(rotation_errors)),
    }


def _percentile(values, percentile):
    if len(values) == 0:
        return None
    return float(np.percentile(values, percentile))


def _error_stats(errors):
    errors = np.asarray(errors, dtype=float)
    if len(errors) == 0:
        return {
            'point_count': 0,
            'rms_px': None,
            'mean_px': None,
            'median_px': None,
            'p95_px': None,
            'max_px': None,
        }
    return {
        'point_count': int(len(errors)),
        'rms_px': float(math.sqrt(np.mean(np.square(errors)))),
        'mean_px': float(np.mean(errors)),
        'median_px': _percentile(errors, 50),
        'p95_px': _percentile(errors, 95),
        'max_px': float(np.max(errors)),
    }


def select_samples_after_dropping_worst(
        quality,
        total_samples,
        drop_fraction=0.4,
        min_remaining=5):
    """Rank samples by RMS and mark the worst fraction for removal."""
    reproj = (quality or {}).get('pixel_reprojection', {})
    if not reproj.get('available'):
        return {
            'available': False,
            'reason': reproj.get('reason', 'pixel reprojection unavailable'),
            'drop_fraction': float(drop_fraction),
            'total_samples': int(total_samples),
        }
    raw_samples = reproj.get('per_sample') or []
    per_sample_by_index = {}
    for item in raw_samples:
        try:
            sample_index = int(item['sample_index'])
            rms_px = float(item['rms_px'])
            point_count = int(item.get('point_count', 0))
        except Exception:
            continue
        if not np.isfinite(rms_px):
            continue
        per_sample_by_index[sample_index] = {
            'sample_index': sample_index,
            'display_index': sample_index + 1,
            'rms_px': rms_px,
            'point_count': point_count,
            'used_in_final': True,
        }
    if not per_sample_by_index:
        return {
            'available': False,
            'reason': 'no valid per-sample RMS values',
            'drop_fraction': float(drop_fraction),
            'total_samples': int(total_samples),
        }

    ranked = sorted(
        per_sample_by_index.values(),
        key=lambda item: (-item['rms_px'], item['sample_index']),
    )
    max_drop = max(0, len(ranked) - int(min_remaining))
    requested_drop = int(math.ceil(len(ranked) * float(drop_fraction)))
    drop_count = min(max_drop, requested_drop)
    dropped_indices = [item['sample_index'] for item in ranked[:drop_count]]
    dropped_set = set(dropped_indices)
    kept_indices = [
        index for index in range(int(total_samples))
        if index not in dropped_set
    ]
    per_sample = []
    for index in range(int(total_samples)):
        item = per_sample_by_index.get(index)
        if item is None:
            item = {
                'sample_index': index,
                'display_index': index + 1,
                'rms_px': None,
                'point_count': 0,
            }
        item = dict(item)
        item['used_in_final'] = index not in dropped_set
        per_sample.append(item)

    return {
        'available': True,
        'drop_fraction': float(drop_fraction),
        'total_samples': int(total_samples),
        'valid_sample_count': int(len(ranked)),
        'drop_count': int(drop_count),
        'kept_sample_indices': kept_indices,
        'dropped_sample_indices': dropped_indices,
        'per_sample': per_sample,
        'ranking_worst_first': [
            dict(item, used_in_final=item['sample_index'] not in dropped_set)
            for item in ranked
        ],
    }


def _project_observation(camera_matrix, dist_coeffs, camera_to_target, observation):
    rvec, _ = cv2.Rodrigues(camera_to_target.rotation_matrix)
    projected, _ = cv2.projectPoints(
        observation.object_points,
        rvec,
        camera_to_target.translation,
        camera_matrix,
        dist_coeffs,
    )
    return projected.reshape(-1, 2)


def _pose_to_params(pose):
    return np.concatenate([
        pose.translation,
        Rotation.from_matrix(pose.rotation_matrix).as_rotvec(),
    ])


def _pose_from_params(params):
    params = np.asarray(params, dtype=float).reshape(6)
    return PoseData(
        translation=params[:3],
        rotation_matrix=Rotation.from_rotvec(params[3:]).as_matrix(),
    )


def _camera_to_target_from_stationary_pose(mode, piper_pose, handeye_pose, stationary_pose):
    if mode == 'eye_to_hand':
        base_to_camera = handeye_pose
        end_to_base = piper_pose
        camera_to_base = invert_pose(base_to_camera)
        base_to_end = invert_pose(end_to_base)
        return compose_poses(camera_to_base, compose_poses(base_to_end, stationary_pose))

    base_to_end = piper_pose
    end_to_camera = handeye_pose
    base_to_camera = compose_poses(base_to_end, end_to_camera)
    camera_to_base = invert_pose(base_to_camera)
    return compose_poses(camera_to_base, stationary_pose)


def _pixel_quality_for_stationary_pose(
        valid_indices,
        piper_poses,
        observations,
        handeye_pose,
        stationary_pose,
        camera_matrix,
        dist_coeffs,
        mode):
    all_errors = []
    per_sample = []
    for source_index, piper_pose, observation in zip(valid_indices, piper_poses, observations):
        camera_to_target = _camera_to_target_from_stationary_pose(
            mode,
            piper_pose,
            handeye_pose,
            stationary_pose,
        )
        projected = _project_observation(
            camera_matrix,
            dist_coeffs,
            camera_to_target,
            observation,
        )
        errors = np.linalg.norm(projected - observation.image_points, axis=1)
        all_errors.extend(errors.tolist())
        stats = _error_stats(errors)
        stats['sample_index'] = int(source_index)
        stats['ids'] = observation.ids.astype(int).tolist()
        per_sample.append(stats)

    pixel_stats = _error_stats(all_errors)
    pixel_stats.update({
        'available': True,
        'sample_count': int(len(valid_indices)),
        'valid_sample_indices': [int(index) for index in valid_indices],
        'per_sample': per_sample,
        'method': 'handeye_stationary_target_reprojection_refine',
    })
    return {
        'pixel_reprojection': pixel_stats,
        'stationary_pose': pose_to_dict(stationary_pose),
    }


def _predicted_target_poses(piper_poses, marker_poses, handeye_result, mode):
    if mode == 'eye_to_hand':
        base_to_camera = handeye_result
        end_to_targets = [
            compose_poses(piper_pose, compose_poses(base_to_camera, marker_pose))
            for piper_pose, marker_pose in zip(piper_poses, marker_poses)
        ]
        mean_end_to_target = _average_poses(end_to_targets)
        predicted_camera_to_targets = []
        for piper_pose in piper_poses:
            base_to_end = invert_pose(piper_pose)
            camera_to_base = invert_pose(base_to_camera)
            predicted_camera_to_targets.append(
                compose_poses(camera_to_base, compose_poses(base_to_end, mean_end_to_target))
            )
        return end_to_targets, predicted_camera_to_targets, 'end_to_target'

    base_to_targets = [
        compose_poses(compose_poses(piper_pose, handeye_result), marker_pose)
        for piper_pose, marker_pose in zip(piper_poses, marker_poses)
    ]
    mean_base_to_target = _average_poses(base_to_targets)
    predicted_camera_to_targets = []
    for piper_pose in piper_poses:
        base_to_camera = compose_poses(piper_pose, handeye_result)
        camera_to_base = invert_pose(base_to_camera)
        predicted_camera_to_targets.append(compose_poses(camera_to_base, mean_base_to_target))
    return base_to_targets, predicted_camera_to_targets, 'base_to_target'


def evaluate_reprojection_quality(
        piper_poses,
        marker_poses,
        observations,
        handeye_result,
        camera_matrix,
        dist_coeffs,
        mode='eye_in_hand'):
    """Evaluate hand-eye consistency as per-corner pixel reprojection error."""
    if handeye_result is None:
        return {
            'pixel_reprojection': {
                'available': False,
                'reason': 'no handeye result',
            }
        }
    if camera_matrix is None:
        return {
            'pixel_reprojection': {
                'available': False,
                'reason': 'no camera intrinsics',
            }
        }
    if observations is None:
        observations = []
    count = min(len(piper_poses), len(marker_poses), len(observations))
    valid_indices = [
        index for index in range(count)
        if observations[index] is not None and observations[index].point_count > 0
    ]
    if not valid_indices:
        return {
            'pixel_reprojection': {
                'available': False,
                'reason': 'no charuco corner observations',
                'sample_count': 0,
                'point_count': 0,
            }
        }

    valid_piper = [piper_poses[index] for index in valid_indices]
    valid_marker = [marker_poses[index] for index in valid_indices]
    valid_observations = [observations[index] for index in valid_indices]
    observed_stationary_poses, predicted_camera_to_targets, pose_frame = _predicted_target_poses(
        valid_piper,
        valid_marker,
        handeye_result,
        mode,
    )

    all_errors = []
    per_sample = []
    camera_matrix = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    dist_coeffs = np.asarray([] if dist_coeffs is None else dist_coeffs, dtype=float)
    for source_index, camera_to_target, observation in zip(
            valid_indices,
            predicted_camera_to_targets,
            valid_observations):
        projected = _project_observation(
            camera_matrix,
            dist_coeffs,
            camera_to_target,
            observation,
        )
        errors = np.linalg.norm(projected - observation.image_points, axis=1)
        all_errors.extend(errors.tolist())
        stats = _error_stats(errors)
        stats['sample_index'] = int(source_index)
        stats['ids'] = observation.ids.astype(int).tolist()
        per_sample.append(stats)

    pixel_stats = _error_stats(all_errors)
    pixel_stats.update({
        'available': True,
        'sample_count': int(len(valid_indices)),
        'valid_sample_indices': [int(index) for index in valid_indices],
        'per_sample': per_sample,
        'method': 'handeye_stationary_target_reprojection',
    })
    return {
        'pixel_reprojection': pixel_stats,
        'stationary_pose_consistency': {
            'frame': pose_frame,
            **_pose_consistency(observed_stationary_poses),
        },
    }


def refine_handeye_by_reprojection(
        piper_poses,
        marker_poses,
        observations,
        initial_handeye,
        camera_matrix,
        dist_coeffs,
        mode='eye_in_hand',
        max_nfev=200,
        loss='soft_l1',
        f_scale=1.0):
    """Refine hand-eye transform by minimizing all ChArUco pixel residuals."""
    if initial_handeye is None:
        return {
            'available': False,
            'accepted': False,
            'reason': 'no initial handeye result',
        }
    if camera_matrix is None:
        return {
            'available': False,
            'accepted': False,
            'reason': 'no camera intrinsics',
        }
    if observations is None:
        observations = []

    count = min(len(piper_poses), len(marker_poses), len(observations))
    valid_indices = [
        index for index in range(count)
        if observations[index] is not None and observations[index].point_count > 0
    ]
    if len(valid_indices) < 2:
        return {
            'available': False,
            'accepted': False,
            'reason': 'not enough charuco observations',
            'sample_count': int(len(valid_indices)),
        }

    valid_piper = [piper_poses[index] for index in valid_indices]
    valid_marker = [marker_poses[index] for index in valid_indices]
    valid_observations = [observations[index] for index in valid_indices]
    stationary_poses, _, stationary_frame = _predicted_target_poses(
        valid_piper,
        valid_marker,
        initial_handeye,
        mode,
    )
    initial_stationary = _average_poses(stationary_poses)
    camera_matrix = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    dist_coeffs = np.asarray([] if dist_coeffs is None else dist_coeffs, dtype=float)

    initial_quality = _pixel_quality_for_stationary_pose(
        valid_indices,
        valid_piper,
        valid_observations,
        initial_handeye,
        initial_stationary,
        camera_matrix,
        dist_coeffs,
        mode,
    )

    def residuals(params):
        handeye_pose = _pose_from_params(params[:6])
        stationary_pose = _pose_from_params(params[6:])
        residual_values = []
        for piper_pose, observation in zip(valid_piper, valid_observations):
            camera_to_target = _camera_to_target_from_stationary_pose(
                mode,
                piper_pose,
                handeye_pose,
                stationary_pose,
            )
            projected = _project_observation(
                camera_matrix,
                dist_coeffs,
                camera_to_target,
                observation,
            )
            residual_values.extend((projected - observation.image_points).reshape(-1).tolist())
        return np.asarray(residual_values, dtype=float)

    initial_params = np.concatenate([
        _pose_to_params(initial_handeye),
        _pose_to_params(initial_stationary),
    ])
    try:
        opt = least_squares(
            residuals,
            initial_params,
            loss=loss,
            f_scale=f_scale,
            max_nfev=max_nfev,
        )
    except Exception as e:
        return {
            'available': False,
            'accepted': False,
            'reason': f'optimization failed: {e}',
            'initial_quality': initial_quality,
        }

    refined_pose = _pose_from_params(opt.x[:6])
    refined_stationary = _pose_from_params(opt.x[6:])
    refined_quality = _pixel_quality_for_stationary_pose(
        valid_indices,
        valid_piper,
        valid_observations,
        refined_pose,
        refined_stationary,
        camera_matrix,
        dist_coeffs,
        mode,
    )

    initial_rms = initial_quality['pixel_reprojection']['rms_px']
    refined_rms = refined_quality['pixel_reprojection']['rms_px']
    accepted = (
        bool(opt.success)
        and initial_rms is not None
        and refined_rms is not None
        and np.isfinite(refined_rms)
        and refined_rms <= initial_rms
    )
    delta_rotation = (
        Rotation.from_matrix(initial_handeye.rotation_matrix).inv()
        * Rotation.from_matrix(refined_pose.rotation_matrix)
    )
    return {
        'available': True,
        'accepted': bool(accepted),
        'mode': mode,
        'stationary_frame': stationary_frame,
        'optimizer': {
            'success': bool(opt.success),
            'status': int(opt.status),
            'message': str(opt.message),
            'cost': float(opt.cost),
            'nfev': int(opt.nfev),
            'loss': loss,
            'f_scale': float(f_scale),
            'max_nfev': int(max_nfev),
        },
        'initial_pose': initial_handeye,
        'refined_pose': refined_pose,
        'initial_stationary_pose': initial_stationary,
        'refined_stationary_pose': refined_stationary,
        'initial_quality': initial_quality,
        'refined_quality': refined_quality,
        'delta': {
            'translation_m': (refined_pose.translation - initial_handeye.translation).tolist(),
            'translation_norm_m': float(np.linalg.norm(refined_pose.translation - initial_handeye.translation)),
            'rotation_angle_rad': float(np.linalg.norm(delta_rotation.as_rotvec())),
        },
    }
