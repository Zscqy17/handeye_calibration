import numpy as np
import cv2
from scipy.spatial.transform import Rotation

from handeye_calibration_ros.calibration_report import (
    CharucoObservation,
    evaluate_reprojection_quality,
    refine_handeye_by_reprojection,
    select_samples_after_dropping_worst,
)
from handeye_calibration_ros.pose_math import PoseData, compose_poses, pose_from_matrix4


def invert_pose(pose):
    return pose_from_matrix4(np.linalg.inv(pose.matrix4))


def project_points(camera_matrix, dist_coeffs, pose, object_points):
    rvec, _ = cv2.Rodrigues(pose.rotation_matrix)
    image_points, _ = cv2.projectPoints(
        np.asarray(object_points, dtype=float),
        rvec,
        pose.translation,
        camera_matrix,
        dist_coeffs,
    )
    return image_points.reshape(-1, 2)


def test_charuco_observation_records_image_size_and_coverage_ratio():
    observation = CharucoObservation(
        ids=[0, 1, 2, 3],
        image_points=[
            [10.0, 20.0],
            [30.0, 20.0],
            [10.0, 60.0],
            [30.0, 60.0],
        ],
        object_points=[
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.1, 0.1, 0.0],
        ],
        image_size=(100, 100),
    )

    assert observation.coverage_ratio == 0.08
    data = observation.to_dict()
    assert data['image_size_px'] == [100, 100]
    assert data['coverage_ratio'] == 0.08


def make_consistent_eye_in_hand_dataset():
    camera_matrix = np.asarray(
        [[500.0, 0.0, 320.0],
         [0.0, 500.0, 240.0],
         [0.0, 0.0, 1.0]],
        dtype=float,
    )
    dist_coeffs = np.zeros(5, dtype=float)
    object_points = np.asarray(
        [[0.00, 0.00, 0.0],
         [0.04, 0.00, 0.0],
         [0.00, 0.04, 0.0],
         [0.04, 0.04, 0.0]],
        dtype=float,
    )
    ids = np.arange(len(object_points), dtype=np.int32)
    end_to_camera = PoseData([0.0, 0.0, 0.0], np.eye(3))
    base_to_target = PoseData([0.0, 0.0, 1.0], np.eye(3))
    piper_poses = [
        PoseData([0.00, 0.00, 0.0], Rotation.from_euler('XYZ', [0.00, 0.00, 0.00]).as_matrix()),
        PoseData([0.04, 0.00, 0.0], Rotation.from_euler('XYZ', [0.06, -0.02, 0.08]).as_matrix()),
        PoseData([0.00, 0.03, 0.0], Rotation.from_euler('XYZ', [-0.05, 0.04, -0.06]).as_matrix()),
        PoseData([-0.03, 0.02, 0.0], Rotation.from_euler('XYZ', [0.04, 0.05, 0.12]).as_matrix()),
        PoseData([0.02, -0.04, 0.0], Rotation.from_euler('XYZ', [-0.06, -0.03, -0.10]).as_matrix()),
    ]
    marker_poses = []
    observations = []
    for base_to_end in piper_poses:
        camera_to_base = invert_pose(compose_poses(base_to_end, end_to_camera))
        camera_to_target = compose_poses(camera_to_base, base_to_target)
        marker_poses.append(camera_to_target)
        observations.append(CharucoObservation(
            ids=ids,
            image_points=project_points(
                camera_matrix,
                dist_coeffs,
                camera_to_target,
                object_points,
            ),
            object_points=object_points,
        ))
    return camera_matrix, dist_coeffs, piper_poses, marker_poses, observations, end_to_camera


def test_evaluate_reprojection_quality_reports_pixel_errors_for_consistent_eye_in_hand_samples():
    (camera_matrix, dist_coeffs, piper_poses, marker_poses,
     observations, end_to_camera) = make_consistent_eye_in_hand_dataset()

    quality = evaluate_reprojection_quality(
        piper_poses=piper_poses,
        marker_poses=marker_poses,
        observations=observations,
        handeye_result=end_to_camera,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        mode='eye_in_hand',
    )

    reproj = quality['pixel_reprojection']
    assert reproj['available'] is True
    assert reproj['sample_count'] == 5
    assert reproj['point_count'] == 20
    assert reproj['rms_px'] < 1e-9
    assert reproj['max_px'] < 1e-9
    assert len(reproj['per_sample']) == 5
    assert reproj['per_sample'][0]['point_count'] == 4


def test_evaluate_reprojection_quality_increases_when_handeye_result_is_wrong():
    (camera_matrix, dist_coeffs, piper_poses, marker_poses,
     observations, end_to_camera) = make_consistent_eye_in_hand_dataset()
    wrong_result = PoseData([0.05, 0.0, 0.0], end_to_camera.rotation_matrix)

    quality = evaluate_reprojection_quality(
        piper_poses=piper_poses,
        marker_poses=marker_poses,
        observations=observations,
        handeye_result=wrong_result,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        mode='eye_in_hand',
    )

    assert quality['pixel_reprojection']['rms_px'] > 1.0


def test_refine_handeye_by_reprojection_reduces_pixel_error_from_wrong_initial_guess():
    (camera_matrix, dist_coeffs, piper_poses, marker_poses,
     observations, end_to_camera) = make_consistent_eye_in_hand_dataset()
    initial = PoseData([0.05, -0.02, 0.0], end_to_camera.rotation_matrix)
    initial_quality = evaluate_reprojection_quality(
        piper_poses=piper_poses,
        marker_poses=marker_poses,
        observations=observations,
        handeye_result=initial,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        mode='eye_in_hand',
    )

    report = refine_handeye_by_reprojection(
        piper_poses=piper_poses,
        marker_poses=marker_poses,
        observations=observations,
        initial_handeye=initial,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        mode='eye_in_hand',
        max_nfev=100,
    )

    assert report['available'] is True
    assert report['accepted'] is True
    assert report['initial_quality']['pixel_reprojection']['rms_px'] > 1.0
    assert report['refined_quality']['pixel_reprojection']['rms_px'] < (
        initial_quality['pixel_reprojection']['rms_px'] * 0.1
    )
    assert np.linalg.norm(report['refined_pose'].translation - end_to_camera.translation) < 1e-4


def test_select_samples_after_dropping_worst_lists_each_sample_and_drops_top_20_percent():
    quality = {
        'pixel_reprojection': {
            'available': True,
            'per_sample': [
                {'sample_index': 0, 'rms_px': 1.0, 'point_count': 40},
                {'sample_index': 1, 'rms_px': 9.0, 'point_count': 41},
                {'sample_index': 2, 'rms_px': 3.0, 'point_count': 42},
                {'sample_index': 3, 'rms_px': 8.0, 'point_count': 43},
                {'sample_index': 4, 'rms_px': 2.0, 'point_count': 44},
                {'sample_index': 5, 'rms_px': 7.0, 'point_count': 45},
                {'sample_index': 6, 'rms_px': 4.0, 'point_count': 46},
                {'sample_index': 7, 'rms_px': 6.0, 'point_count': 47},
                {'sample_index': 8, 'rms_px': 5.0, 'point_count': 48},
                {'sample_index': 9, 'rms_px': 10.0, 'point_count': 49},
            ],
        },
    }

    report = select_samples_after_dropping_worst(
        quality,
        total_samples=10,
        drop_fraction=0.2,
        min_remaining=5,
    )

    assert report['available'] is True
    assert report['drop_count'] == 2
    assert report['dropped_sample_indices'] == [9, 1]
    assert report['kept_sample_indices'] == [0, 2, 3, 4, 5, 6, 7, 8]
    assert report['per_sample'][0] == {
        'sample_index': 0,
        'display_index': 1,
        'rms_px': 1.0,
        'point_count': 40,
        'used_in_final': True,
    }
    assert report['per_sample'][1]['used_in_final'] is False
    assert report['ranking_worst_first'][0]['display_index'] == 10
