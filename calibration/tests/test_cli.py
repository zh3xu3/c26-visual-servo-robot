import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np


class CliTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('calibration.cli'), 'CLI not implemented')
        from calibration.cli import main
        self.main = main
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_init_requires_measured_spacing_and_preserves_existing(self):
        out = self.root / 'session.json'
        self.assertEqual(self.main(['init', str(out), '--spacing-mm', '30']), 2)
        self.assertFalse(out.exists())
        args = ['init', str(out), '--spacing-mm', '30', '--measured']
        self.assertEqual(self.main(args), 0)
        self.assertFalse(json.loads(out.read_text())['motion_enabled'])
        original = out.read_bytes()
        self.assertEqual(self.main(args), 2)
        self.assertEqual(out.read_bytes(), original)

    def test_detect_writes_numbered_image_and_rejects_blank(self):
        src, out = self.root/'grid.png', self.root/'detected.json'
        im = np.full((480, 640, 3), 255, np.uint8)
        cv2.imwrite(str(src), im)
        self.assertEqual(self.main(['detect', str(src), str(out)]), 2)
        for y in range(80, 401, 80):
            for x in range(120, 441, 80):
                cv2.circle(im, (x, y), 8, (0, 0, 0), -1)
        cv2.imwrite(str(src), im)
        self.assertEqual(self.main(['detect', str(src), str(out)]), 0)
        self.assertEqual(len(json.loads(out.read_text())['points']), 25)
        self.assertTrue(out.with_suffix('.numbered.png').is_file())

    def test_teach_and_validate_create_new_revision_only(self):
        src, dst, result = [self.root/p for p in ['s.json', 't.json', 'v.json']]
        self.main(['init', str(src), '--spacing-mm', '30', '--measured'])
        self.assertEqual(self.main(['teach', str(src), str(dst), '--xy', '0', '0',
            '--pwm', *(['1500']*6), '--fixed-setup']), 0)
        self.assertEqual(len(json.loads(src.read_text())['teaching']), 0)
        self.assertEqual(len(json.loads(dst.read_text())['teaching']), 1)
        self.assertEqual(self.main(['validate', str(dst), str(result), '--target', '0', '0',
            '--measured', '3', '4']), 0)
        self.assertEqual(json.loads(result.read_text())['validation'][0]['error_mm'], 5)

    def test_no_motion_command(self):
        with self.assertRaises(SystemExit) as ctx:
            self.main(['move'])
        self.assertEqual(ctx.exception.code, 2)

    def test_camera_plane_and_mapping_pipeline(self):
        from test_core import CoreTests
        core = CoreTests()
        core.setUp()
        views, _ = core.views()
        paths = []
        for i, points in enumerate(views):
            path = self.root / f'view{i}.json'
            path.write_text(json.dumps(dict(points=points.tolist(), image_size=[640, 480])))
            paths.append(str(path))
        src, camera, plane, mapped = [self.root/p for p in ['s.json', 'c.json', 'p.json', 'm.json']]
        self.main(['init', str(src), '--spacing-mm', '30', '--measured'])
        self.assertEqual(self.main(['camera', str(src), str(camera), *paths]), 0)
        self.assertEqual(self.main(['plane', str(camera), str(plane), paths[0]]), 2)
        self.assertEqual(self.main(['plane', str(camera), str(plane), paths[0],
            '--orientation-confirmed', '--fixed-setup']), 0)
        self.assertEqual(self.main(['map', str(plane), str(mapped), '--pixel',
            *map(str, views[0][12]), '--size', '640', '480', '--fixed-setup']), 0)
        np.testing.assert_allclose(json.loads(mapped.read_text())['xy_mm'], [0, 0], atol=.1)


if __name__ == '__main__':
    unittest.main()
