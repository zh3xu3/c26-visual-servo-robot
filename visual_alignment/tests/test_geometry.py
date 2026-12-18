import cv2
import numpy as np
import pytest

from visual_alignment.geometry import CuboidPoseSolver


def test_pose_solver_rejects_two_distinct_plausible_solutions(monkeypatch):
    solver = CuboidPoseSolver(
        dimensions_mm=(60.0, 35.0, 25.0),
        camera_matrix=((260.0, 0.0, 160.0), (0.0, 260.0, 120.0), (0.0, 0.0, 1.0)),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0), max_reprojection_px=3.0)
    image_points = np.asarray([(40.0 + i * 5.0, 60.0 + i * 2.0) for i in range(8)])
    first_rvec = np.asarray([[0.0], [0.0], [0.0]])
    first_tvec = np.asarray([[0.0], [0.0], [420.0]])
    second_rvec = np.asarray([[0.15], [-0.1], [0.03]])
    second_tvec = np.asarray([[5.0], [2.0], [415.0]])

    def ransac(*args, **kwargs):
        return True, first_rvec.copy(), first_tvec.copy(), np.arange(8).reshape(-1, 1)

    def all_solutions(*args, **kwargs):
        return (2, [first_rvec.copy(), second_rvec.copy()],
                [first_tvec.copy(), second_tvec.copy()], np.asarray([[0.1], [0.2]]))

    def refine(object_points, points, camera, distortion, rvec, tvec,
               use_guess, flags):
        return True, rvec.copy(), tvec.copy()

    def project(object_points, rvec, tvec, camera, distortion):
        return image_points.reshape(-1, 1, 2).copy(), None

    monkeypatch.setattr(cv2, 'solvePnPRansac', ransac)
    monkeypatch.setattr(cv2, 'solvePnPGeneric', all_solutions, raising=False)
    monkeypatch.setattr(cv2, 'solvePnP', refine)
    monkeypatch.setattr(cv2, 'projectPoints', project)

    result = solver.solve(image_points, [True] * 8)
    assert not result.valid
    assert result.reason == 'ambiguous_pose'


def test_solver_copies_calibration_arrays_instead_of_aliasing_caller():
    camera = np.asarray(((260.0, 0.0, 160.0), (0.0, 260.0, 120.0),
                         (0.0, 0.0, 1.0)))
    distortion = np.zeros(5, dtype=np.float64)
    dimensions = np.asarray((60.0, 35.0, 25.0))
    solver = CuboidPoseSolver(dimensions_mm=dimensions, camera_matrix=camera,
                              distortion=distortion, max_reprojection_px=3.0)
    camera[0, 0] = 1.0
    distortion[0] = 9.0
    dimensions[0] = 1.0
    assert solver.camera_matrix[0, 0] == 260.0
    assert solver.distortion[0] == 0.0
    assert solver.object_points[:, 0].max() == 30.0


def test_solver_calibration_arrays_are_read_only():
    solver = CuboidPoseSolver(
        dimensions_mm=(60.0, 35.0, 25.0),
        camera_matrix=((260.0, 0.0, 160.0), (0.0, 260.0, 120.0), (0.0, 0.0, 1.0)),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0), max_reprojection_px=3.0)
    for array in (solver.camera_matrix, solver.distortion, solver.object_points):
        assert not array.flags.writeable
        try:
            array.flat[0] = array.flat[0]
        except ValueError:
            pass
        else:
            raise AssertionError('solver calibration arrays must be immutable')


def test_valid_pose_estimate_rejects_nonfinite_and_malformed_geometry():
    from visual_alignment.geometry import PoseEstimate

    valid_rotation = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    invalid_poses = (
        ((float('nan'), 0.0, 0.4), valid_rotation, 0.2, 8),
        ((0.0, 0.0, 0.4), ((1.0, 0.0),) * 3, 0.2, 8),
        ((0.0, 0.0, 0.4), valid_rotation, float('inf'), 8),
        ((0.0, 0.0, -0.4), valid_rotation, 0.2, 8),
        ((0.0, 0.0, 0.4), valid_rotation, 0.2, 5),
    )

    for translation, rotation, rms, visible_count in invalid_poses:
        with pytest.raises(ValueError):
            PoseEstimate(True, 'ok', translation, rotation, rms, visible_count)
