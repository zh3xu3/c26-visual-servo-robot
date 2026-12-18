"""Explicit-configuration cuboid pose estimation for offline verification.

This module does not include a learned corner detector. Corner order and camera
calibration must come from a separately checked detector/calibration session.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


def _freeze(array):
    return np.frombuffer(array.tobytes(order='C'), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class PoseEstimate:
    valid: bool
    reason: str
    translation_m: tuple | None = None
    rotation_matrix: tuple | None = None
    reprojection_rms_px: float | None = None
    visible_count: int = 0

    def __post_init__(self):
        if type(self.valid) is not bool:
            raise ValueError('explicit pose validity required')
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError('explicit pose reason required')
        if type(self.visible_count) is not int or not 0 <= self.visible_count <= 8:
            raise ValueError('visible corner count must be an integer in [0, 8]')
        if not self.valid:
            if self.reason == 'ok':
                raise ValueError('invalid pose cannot use the ok reason')
            return
        if self.reason != 'ok' or self.visible_count < 6:
            raise ValueError('valid pose requires reason ok and at least six visible corners')
        try:
            translation = np.asarray(self.translation_m, dtype=np.float64)
            rotation = np.asarray(self.rotation_matrix, dtype=np.float64)
            reprojection_rms = float(self.reprojection_rms_px)
        except (TypeError, ValueError):
            raise ValueError('valid pose requires finite translation, rotation, and error') from None
        if (translation.shape != (3,) or rotation.shape != (3, 3)
                or not np.isfinite(translation).all() or not np.isfinite(rotation).all()
                or translation[2] <= 0 or not math.isfinite(reprojection_rms)
                or reprojection_rms < 0):
            raise ValueError('valid pose requires finite positive-depth geometry')
        if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-3)
                or not math.isclose(float(np.linalg.det(rotation)), 1.0,
                                    rel_tol=0.0, abs_tol=1e-3)):
            raise ValueError('valid pose requires a proper rotation matrix')
        object.__setattr__(self, 'translation_m', tuple(float(v) for v in translation))
        object.__setattr__(self, 'rotation_matrix', tuple(
            tuple(float(v) for v in row) for row in rotation))
        object.__setattr__(self, 'reprojection_rms_px', reprojection_rms)


class CuboidPoseSolver:
    def __init__(self, *, dimensions_mm, camera_matrix, distortion,
                 max_reprojection_px, min_visible=6):
        dims = np.asarray(dimensions_mm, dtype=np.float64)
        camera = np.asarray(camera_matrix, dtype=np.float64)
        dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
        if (dims.shape != (3,) or not np.isfinite(dims).all() or (dims <= 0).any()
                or camera.shape != (3, 3) or not np.isfinite(camera).all()
                or camera[0, 0] <= 0 or camera[1, 1] <= 0
                or dist.size not in (4, 5, 8, 12, 14) or not np.isfinite(dist).all()
                or not math.isfinite(max_reprojection_px) or max_reprojection_px <= 0
                or type(min_visible) is not int or not 6 <= min_visible <= 8):
            raise ValueError('explicit finite cuboid/camera configuration required')
        x, y, z = dims / 2.0
        object_points = np.asarray([
            (-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z),
            (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z),
        ], dtype=np.float64)
        self.object_points = _freeze(object_points)
        self.camera_matrix = _freeze(camera)
        self.distortion = _freeze(dist)
        self.max_reprojection_px = float(max_reprojection_px)
        self.min_visible = min_visible

    @staticmethod
    def _unknown(reason, visible_count):
        return PoseEstimate(False, reason, visible_count=visible_count)

    @staticmethod
    def _same_pose(first_rvec, first_tvec, second_rvec, second_tvec):
        first_rotation = cv2.Rodrigues(first_rvec)[0]
        second_rotation = cv2.Rodrigues(second_rvec)[0]
        return (np.allclose(first_rotation, second_rotation, rtol=0.0, atol=1e-7)
                and np.allclose(first_tvec, second_tvec, rtol=0.0, atol=1e-6))

    def solve(self, image_points, visible):
        try:
            points = np.asarray(image_points, dtype=np.float64)
            vis = np.asarray(visible)
        except (TypeError, ValueError):
            return self._unknown('invalid_keypoints', 0)
        if points.shape != (8, 2) or vis.shape != (8,) or vis.dtype.kind != 'b':
            return self._unknown('invalid_keypoints', 0)
        selected = vis & np.isfinite(points).all(axis=1)
        count = int(selected.sum())
        if count < self.min_visible:
            return self._unknown('insufficient_visible_points', count)
        obj = self.object_points[selected]
        img = points[selected]
        try:
            ok, _, _, inliers = cv2.solvePnPRansac(
                obj, img, self.camera_matrix, self.distortion,
                iterationsCount=100, reprojectionError=self.max_reprojection_px,
                confidence=0.99, flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers) < self.min_visible:
                return self._unknown('pnp_failed', count)
            inlier_obj = obj[inliers.reshape(-1)]
            inlier_img = img[inliers.reshape(-1)]
            solution_count, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                inlier_obj, inlier_img, self.camera_matrix, self.distortion,
                flags=cv2.SOLVEPNP_SQPNP)
            if not solution_count or not rvecs or len(rvecs) != len(tvecs):
                return self._unknown('pnp_failed', count)
            plausible = []
            nonpositive_depth = False
            for candidate_rvec, candidate_tvec in zip(rvecs, tvecs):
                refined, candidate_rvec, candidate_tvec = cv2.solvePnP(
                    inlier_obj, inlier_img, self.camera_matrix, self.distortion,
                    np.asarray(candidate_rvec).copy(), np.asarray(candidate_tvec).copy(),
                    True, flags=cv2.SOLVEPNP_ITERATIVE)
                if (not refined or not np.isfinite(candidate_rvec).all()
                        or not np.isfinite(candidate_tvec).all()):
                    continue
                rotation = cv2.Rodrigues(candidate_rvec)[0]
                camera_points = rotation @ obj.T + candidate_tvec
                if not np.isfinite(camera_points).all():
                    continue
                if (camera_points[2] <= 0).any():
                    nonpositive_depth = True
                    continue
                projected, _ = cv2.projectPoints(
                    obj, candidate_rvec, candidate_tvec,
                    self.camera_matrix, self.distortion)
                errors = np.linalg.norm(projected.reshape(-1, 2) - img, axis=1)
                rms = float(np.sqrt(np.mean(errors ** 2)))
                if math.isfinite(rms) and rms <= self.max_reprojection_px:
                    if not any(self._same_pose(candidate_rvec, candidate_tvec,
                                               old_rvec, old_tvec)
                               for old_rvec, old_tvec, _ in plausible):
                        plausible.append((candidate_rvec, candidate_tvec, rms))
            if not plausible:
                if nonpositive_depth:
                    return self._unknown('nonpositive_depth', count)
                return self._unknown('reprojection_error', count)
            if len(plausible) > 1:
                return self._unknown('ambiguous_pose', count)
            rvec, tvec, rms = plausible[0]
            rotation = cv2.Rodrigues(rvec)[0]
            return PoseEstimate(
                True, 'ok', tuple(float(v / 1000.0) for v in tvec.reshape(3)),
                tuple(tuple(float(v) for v in row) for row in rotation), rms, count)
        except cv2.error:
            return self._unknown('pnp_failed', count)
