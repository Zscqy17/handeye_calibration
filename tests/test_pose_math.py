import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from handeye_calibration_ros.pose_math import (
    PoseData,
    compute_handeye,
    compose_poses,
    pose_from_matrix4,
    pose_from_position_rpy,
)


def test_identity_pose():
    p = PoseData.from_position_orientation([0, 0, 0], [0, 0, 0, 1])
    assert np.allclose(p.position, [0, 0, 0])
    assert np.allclose(p.quaternion, [0, 0, 0, 1])
    assert np.allclose(p.rpy, [0, 0, 0])
    assert np.allclose(p.matrix4, np.eye(4))


def test_quarter_turn_about_z():
    q = Rotation.from_euler('Z', 90, degrees=True).as_quat().tolist()
    p = PoseData.from_position_orientation([1, 2, 3], q)
    assert np.allclose(p.position, [1, 2, 3])
    rpy = p.rpy  # extrinsic xyz -> only yaw nonzero
    assert np.isclose(rpy[2], np.pi / 2, atol=1e-6)
    assert np.isclose(rpy[0], 0.0, atol=1e-6)
    assert np.isclose(rpy[1], 0.0, atol=1e-6)


def test_eye_to_hand_inverts_transform():
    orient = Rotation.from_euler('XYZ', [10, 20, 30], degrees=True).as_quat().tolist()
    a = PoseData.from_position_orientation([0.1, -0.2, 0.3], orient, mode='eye_in_hand')
    b = PoseData.from_position_orientation([0.1, -0.2, 0.3], orient, mode='eye_to_hand')
    assert np.allclose(b.matrix4, np.linalg.inv(a.matrix4))


def test_compute_handeye_identity():
    # camera coincident with gripper (cam2gripper == identity) and target fixed in
    # base => target->cam == inverse(gripper->base) for every sample => hand-eye == identity
    eulers = [[10, 0, 0], [0, 15, 0], [0, 0, 20], [5, 10, 15],
              [25, 5, 0], [0, 30, 10], [12, 18, 6]]
    piper, marker = [], []
    for e in eulers:
        q = Rotation.from_euler('XYZ', e, degrees=True).as_quat().tolist()
        pos = [0.1, 0.2, 0.05]
        gp = PoseData.from_position_orientation(pos, q, mode='eye_in_hand')
        piper.append(gp)
        T = np.linalg.inv(gp.matrix4)  # target->cam = inv(gripper->base)
        marker.append(PoseData(translation=T[:3, 3], rotation_matrix=T[:3, :3]))
    result = compute_handeye(piper, marker, mode='eye_in_hand')
    assert np.allclose(result.rotation_matrix, np.eye(3), atol=1e-3)
    assert np.allclose(result.translation, [0, 0, 0], atol=1e-3)


def test_compute_handeye_too_few_samples_raises():
    piper = [PoseData.from_position_orientation([0, 0, 0], [0, 0, 0, 1])] * 3
    marker = [PoseData.from_position_orientation([0, 0, 0], [0, 0, 0, 1])] * 3
    with pytest.raises(ValueError):
        compute_handeye(piper, marker)


def test_compose_poses_left_to_right():
    base_to_end = PoseData(
        translation=[1.0, 2.0, 3.0],
        rotation_matrix=Rotation.from_euler('Z', 90, degrees=True).as_matrix(),
    )
    end_to_camera = PoseData(
        translation=[0.1, 0.0, 0.0],
        rotation_matrix=np.eye(3),
    )

    base_to_camera = compose_poses(base_to_end, end_to_camera)

    assert np.allclose(base_to_camera.translation, [1.0, 2.1, 3.0], atol=1e-9)
    assert np.allclose(base_to_camera.rotation_matrix, base_to_end.rotation_matrix)


def test_pose_from_position_rpy_degrees():
    angles = [10.0, 84.999, -15.0]
    pose = pose_from_position_rpy([0.056127, 0.0, 0.213266],
                                  angles,
                                  degrees=True)
    expected_rotation = Rotation.from_euler('XYZ', angles, degrees=True).as_matrix()

    assert np.allclose(pose.translation, [0.056127, 0.0, 0.213266])
    assert np.allclose(pose.rotation_matrix, expected_rotation)


def test_pose_from_matrix4():
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('XYZ', [10, 20, 30],
                                         degrees=True).as_matrix()
    matrix[:3, 3] = [0.4, -0.2, 0.7]

    pose = pose_from_matrix4(matrix)

    assert np.allclose(pose.translation, matrix[:3, 3])
    assert np.allclose(pose.rotation_matrix, matrix[:3, :3])
