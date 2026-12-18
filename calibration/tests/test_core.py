import importlib.util
import unittest
import cv2
import numpy as np


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('calibration.core'), 'Calibration core is not implemented')
        from calibration import core
        self.c = core

    def test_board_units_and_center(self):
        points = self.c.board_points(30)
        np.testing.assert_equal(points.shape, (25, 2))
        np.testing.assert_equal(points[[0, 12, 24]], [[-60, -60], [0, 0], [60, 60]])
        for bad in [0, -1, float('nan')]:
            with self.assertRaises(ValueError):
                self.c.board_points(bad)

    def test_detect_circle_grid_and_reject_blank(self):
        im = np.full((480, 640, 3), 255, np.uint8)
        with self.assertRaises(ValueError):
            self.c.detect_grid(im)
        for y in range(80, 401, 80):
            for x in range(120, 441, 80):
                cv2.circle(im, (x, y), 8, (0, 0, 0), -1)
        self.assertEqual(self.c.detect_grid(im).shape, (25, 2))

    def views(self):
        obj = np.column_stack([self.c.board_points(30), np.zeros(25)]).astype(np.float32)
        k = np.array([[800., 0, 320], [0, 810, 240], [0, 0, 1]])
        rng = np.random.default_rng(26)
        views = []
        for _ in range(18):
            rv = rng.uniform(-.4, .4, 3)
            tv = np.array([rng.uniform(-35, 35), rng.uniform(-25, 25), rng.uniform(420, 650)])
            p = cv2.projectPoints(obj, rv, tv, k, np.array([-.12, .02, 0, 0, 0]))[0].reshape(25, 2)
            views.append(p)
        return views, k

    def test_intrinsics_known_camera_and_holdout(self):
        views, k = self.views()
        fit = self.c.fit_intrinsics(views, (640, 480), 30)
        self.assertTrue(fit['accepted'])
        self.assertGreaterEqual(fit['holdout_views'], 3)
        np.testing.assert_allclose(np.array(fit['K'])[:2, :], k[:2, :], atol=2)
        self.assertLess(fit['holdout_rms_px'], .1)

    def test_intrinsics_rejects_insufficient_or_duplicate_views(self):
        views, _ = self.views()
        for v in [views[:3], [views[0]] * 18]:
            with self.assertRaises(ValueError):
                self.c.fit_intrinsics(v, (640, 480), 30)

    def test_intrinsics_rejects_front_parallel_translation_only(self):
        obj = np.column_stack([self.c.board_points(30), np.zeros(25)]).astype(np.float32)
        k = np.array([[800., 0, 320], [0, 810, 240], [0, 0, 1]])
        rng = np.random.default_rng(26)
        views = [cv2.projectPoints(obj, np.zeros(3),
            np.array([rng.uniform(-50, 50), rng.uniform(-40, 40), rng.uniform(420, 650)]),
            k, np.zeros(5))[0].reshape(25, 2) for _ in range(18)]
        with self.assertRaises(ValueError):
            self.c.fit_intrinsics(views, (640, 480), 30)

    def plane(self):
        views, _ = self.views()
        camera = self.c.fit_intrinsics(views, (640, 480), 30)
        return views[0], camera, self.c.fit_plane(views[0], camera, 30, True)

    def test_plane_requires_orientation_confirmation(self):
        views, _ = self.views()
        camera = self.c.fit_intrinsics(views, (640, 480), 30)
        with self.assertRaises(ValueError):
            self.c.fit_plane(views[0], camera, 30, False)

    def test_plane_millimeters_and_no_extrapolation(self):
        pixels, camera, plane = self.plane()
        self.assertLess(plane['holdout_max_mm'], .1)
        xy = self.c.pixel_to_board(pixels[12], plane, camera, (640, 480))
        np.testing.assert_allclose(xy, [0, 0], atol=.1)
        with self.assertRaises(ValueError):
            self.c.pixel_to_board([-100, -100], plane, camera, (640, 480))
        with self.assertRaises(ValueError):
            self.c.pixel_to_board(pixels[12], plane, camera, (320, 240))

    def test_preview_interpolation_and_outside_rejection(self):
        points = [dict(xy_mm=[0, 0], pwm=[1000]*6), dict(xy_mm=[30, 0], pwm=[1300]*6), dict(xy_mm=[0, 30], pwm=[1600]*6)]
        result = self.c.preview_pwm([10, 10], points)
        self.assertEqual(result['pwm'], [1300]*6)
        self.assertFalse(result['motion_enabled'])
        with self.assertRaises(ValueError):
            self.c.preview_pwm([50, 50], points)

    def test_pwm_format_not_mechanical_safety(self):
        self.assertEqual(self.c.validate_pwm([1500]*6), [1500]*6)
        for p in [[1500]*5, [1500]*7, [float('nan')]*6, [2501]*6, [1500.5]*6]:
            with self.assertRaises(ValueError):
                self.c.validate_pwm(p)

    def test_preview_rejects_ambiguous_multi_triangle_data(self):
        points = [dict(xy_mm=[0, 0], pwm=[1000]*6), dict(xy_mm=[30, 0], pwm=[1300]*6),
                  dict(xy_mm=[0, 30], pwm=[1600]*6), dict(xy_mm=[10, 10], pwm=[1800]*6)]
        with self.assertRaises(ValueError):
            self.c.preview_pwm([10, 10], points)

    def test_measured_error(self):
        self.assertEqual(self.c.measured_error([0, 0], [3, 4])['error_mm'], 5.)
        with self.assertRaises(ValueError):
            self.c.measured_error([0, 0], [float('inf'), 1])


if __name__ == '__main__':
    unittest.main()
