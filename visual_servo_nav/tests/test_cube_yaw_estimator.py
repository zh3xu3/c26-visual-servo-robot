
"""Plan-3 cube yaw estimator: plane geometry, sign convention, orbit planning, fail-closed.

The synthetic images are rendered through the REAL verified Eye-in-Hand transform and
the REAL 640x480 intrinsics, at the field-verified ALIGN_POSE which looks at the desk
from a 24.7 deg tilted axis. That tilt is exactly why a 2D pixel angle is unusable and
why the estimator must fit the rectangle after back-projecting onto the base plane.
"""
import json
import math

import cv2
import numpy as np
import pytest

from calibration.arm_hand_eye_tool import EyeInHandKinematics
import visual_servo_nav.cube_yaw_estimator as est

EDGE_MM = 30.0
HEIGHT_MM = 30.0
ALIGN = dict(est.ALIGN_POSE_PWMS)
SEARCH = dict(est.SEARCH_POSE_PWMS)


@pytest.fixture(scope='module')
def kin():
    return EyeInHandKinematics()


def _project(kin, pose, pts_base):
    T_c2b = kin.camera_to_base_mm(pose)
    T_b2c = np.linalg.inv(T_c2b)
    pts = np.asarray(pts_base, dtype=np.float64)
    hom = np.hstack([pts, np.ones((len(pts), 1))]).T
    cam = (T_b2c @ hom)[:3].T
    uv, _ = cv2.projectPoints(cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                              kin.intrinsics['K'], kin.intrinsics['D'])
    return uv.reshape(-1, 2), cam


def _cube_base(theta_deg, cx, cy):
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]])
    half = EDGE_MM / 2.0
    out = []
    for z in (kin_desk(), kin_desk() + HEIGHT_MM):
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = rot @ np.array([sx * half, sy * half]) + np.array([cx, cy])
            out.append([p[0], p[1], z])
    return np.asarray(out, dtype=np.float64)


_DESK = {}


def kin_desk():
    if 'z' not in _DESK:
        _DESK['z'] = float(EyeInHandKinematics().desk_z_mm)
    return _DESK['z']


def render_cube(kin, pose, theta_deg, cx, cy, color='red'):
    """Render a shaded 30 mm cube with the real camera model (occlusion-correct)."""
    img = np.full((480, 640, 3), 40, dtype=np.uint8)
    base = _cube_base(theta_deg, cx, cy)
    uv, _cam = _project(kin, pose, base)
    base_colour = {'red': (30, 30, 225), 'blue': (225, 60, 30)}[color]
    cam_origin = np.asarray(kin.camera_to_base_mm(pose), dtype=np.float64)[:3, 3]
    faces = [(4, 5, 6, 7), (0, 1, 2, 3)]
    for i in range(4):
        j = (i + 1) % 4
        faces.append((i, j, j + 4, i + 4))
    draw = []
    for face in faces:
        pts3 = base[list(face)]
        centre3 = pts3.mean(axis=0)
        normal = np.cross(pts3[1] - pts3[0], pts3[2] - pts3[0])
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal = normal / norm
        view = cam_origin - centre3
        facing = float(np.dot(normal, view)) / (np.linalg.norm(view) + 1e-9)
        shade = 1.0 if face == (4, 5, 6, 7) else (0.62 if facing > 0 else 0.5)
        colour = tuple(int(min(255, v * shade)) for v in base_colour)
        poly = np.asarray([uv[i] for i in face], dtype=np.int32)
        dist = float(np.linalg.norm(centre3 - cam_origin))
        draw.append((dist, poly, colour))
    for _dist, poly, colour in sorted(draw, key=lambda item: -item[0]):
        cv2.fillPoly(img, [poly], colour)
    return img, uv


def detection_for(uv, color='red'):
    x, y, w, h = cv2.boundingRect(np.asarray(uv, dtype=np.float32))
    return {'color': color, 'score': 0.9, 'box_xywh': [float(x), float(y), float(w), float(h)],
            'cx': float(x) + w / 2.0, 'cy': float(y) + h / 2.0}


def theta_error(estimated, truth):
    diff = (float(estimated) - float(truth) + 90.0) % 90.0
    if diff > 45.0:
        diff -= 90.0
    return abs(diff)


# --- theta / centre accuracy at the field ALIGN_POSE --------------------------------
@pytest.mark.parametrize('theta_deg,color,cx,cy', [
    (0.0, 'red', 175.0, 0.0),
    (30.0, 'red', 175.0, 0.0),
    (-35.0, 'red', 175.0, 0.0),
    (45.0, 'blue', 175.0, 0.0),
    (12.0, 'blue', 200.0, 20.0),
])
def test_align_pose_theta_and_centre_accuracy(kin, theta_deg, color, cx, cy):
    img, uv = render_cube(kin, ALIGN, theta_deg, cx, cy, color)
    det = detection_for(uv, color)
    result = est.estimate_cube_yaw(img, det, ALIGN, kin, color=color)
    assert result['ok'] is True, result['reason']
    assert result['yaw_confident'] is True
    assert theta_error(result['theta_deg'], theta_deg) <= 2.5, result['theta_deg']
    dx = result['center_xy_mm'][0] - cx
    dy = result['center_xy_mm'][1] - cy
    assert math.hypot(dx, dy) <= 2.0, (dx, dy)
    assert result['aspect_ratio'] <= 1.9
    assert result['plane_z_mm'] == pytest.approx(_DESK['z'] + HEIGHT_MM, abs=0.01)
    assert len(result['rect_points_px']) == 4


def test_centre_height_can_be_the_cube_middle(kin):
    img, uv = render_cube(kin, ALIGN, 0.0, 175.0, 0.0, 'red')
    det = detection_for(uv, 'red')
    result = est.estimate_cube_yaw(img, det, ALIGN, kin, color='red',
                                   plane_z_mm=_DESK['z'] + 15.0, object_height_mm=15.0)
    assert result['yaw_confident'] is True
    assert result['center_xyz_mm'][2] == pytest.approx(_DESK['z'] + 15.0, abs=0.01)


# --- sign convention ---------------------------------------------------------------
def test_positive_theta_is_counter_clockwise_seen_from_plus_z(kin):
    img, uv = render_cube(kin, ALIGN, 28.0, 175.0, 0.0, 'red')
    result = est.estimate_cube_yaw(img, detection_for(uv), ALIGN, kin, color='red')
    assert result['theta_deg'] > 20.0

    img2, uv2 = render_cube(kin, ALIGN, -28.0, 175.0, 0.0, 'red')
    result2 = est.estimate_cube_yaw(img2, detection_for(uv2), ALIGN, kin, color='red')
    assert result2['theta_deg'] < -20.0
    assert result['theta_deg'] * result2['theta_deg'] < 0


def test_corner_pose_reduces_to_plus_or_minus_45():
    assert est.normalize_theta_deg(45.0) == pytest.approx(45.0)
    assert est.normalize_theta_deg(-45.0) == pytest.approx(45.0)
    assert est.normalize_theta_deg(46.0) == pytest.approx(-44.0)
    assert est.normalize_theta_deg(0.0) == pytest.approx(0.0)
    assert est.normalize_theta_deg(90.0) == pytest.approx(0.0)
    assert est.normalize_theta_deg(-90.0) == pytest.approx(0.0)


def test_corner_facing_cube_is_estimated_near_forty_five(kin):
    img, uv = render_cube(kin, ALIGN, 44.0, 175.0, 0.0, 'red')
    result = est.estimate_cube_yaw(img, detection_for(uv), ALIGN, kin, color='red')
    assert result['yaw_confident'] is True
    assert abs(abs(result['theta_deg']) - 45.0) <= 2.5


# --- Plan-3 orbit decision ---------------------------------------------------------
@pytest.mark.parametrize('theta', [0.0, 15.0, -15.0, 20.0])
def test_small_yaw_never_orbits(theta):
    plan = est.plan_cube_orbit([175.0, 0.0], theta, True)
    assert plan['needs_orbit'] is False
    assert plan['orbit_angle_deg'] == 0.0
    assert plan['orbit_direction'] == 'none'
    assert '可直接垂直抓取' in plan['summary_text']


@pytest.mark.parametrize('theta,direction', [(35.0, 'ccw'), (-35.0, 'cw'), (45.0, 'ccw'),
                                             (-45.0, 'cw')])
def test_large_yaw_orbits_the_shortest_way(theta, direction):
    plan = est.plan_cube_orbit([175.0, 0.0], theta, True)
    assert plan['needs_orbit'] is True
    assert plan['orbit_direction'] == direction
    assert plan['orbit_angle_deg'] == pytest.approx(abs(theta), abs=1e-6)
    assert plan['orbit_angle_deg'] <= 45.0
    turn = '逆时针' if direction == 'ccw' else '顺时针'
    assert turn in plan['summary_text']
    assert '对正边面' in plan['summary_text']


def test_orbit_never_fires_without_a_confident_yaw():
    plan = est.plan_cube_orbit([175.0, 0.0], 40.0, False)
    assert plan['needs_orbit'] is False
    assert plan['orbit_direction'] == 'none'
    assert '置信度' in plan['summary_text']


def test_orbit_reports_radius_and_the_x_stop_target():
    plan = est.plan_cube_orbit([175.0, 0.0], 30.0, True)
    assert plan['orbit_radius_mm'] == pytest.approx(175.0, abs=1e-6)
    assert plan['suggested_final_base_xy_mm'] == [170.0, 0.0]
    plan2 = est.plan_cube_orbit([0.0, -120.0], 30.0, True)
    assert plan2['orbit_radius_mm'] == pytest.approx(120.0, abs=1e-6)


def test_orbit_threshold_and_target_are_configurable():
    plan = est.plan_cube_orbit([175.0, 0.0], 12.0, True, orbit_trigger_deg=10.0,
                               target_grasp_x_mm=200.0)
    assert plan['needs_orbit'] is True
    assert plan['suggested_final_base_xy_mm'] == [200.0, 0.0]


@pytest.mark.parametrize('trigger', [0.0, -5.0, 46.0, float('nan')])
def test_orbit_rejects_an_invalid_trigger(trigger):
    with pytest.raises(ValueError):
        est.plan_cube_orbit([175.0, 0.0], 30.0, True, orbit_trigger_deg=trigger)


# --- fail-closed paths -------------------------------------------------------------
def test_empty_image_fails_closed(kin):
    blank = np.full((480, 640, 3), 40, dtype=np.uint8)
    det = {'color': 'red', 'box_xywh': [300.0, 300.0, 60.0, 60.0]}
    result = est.estimate_cube_yaw(blank, det, ALIGN, kin, color='red')
    assert result['ok'] is False
    assert result['yaw_confident'] is False
    assert result['theta_deg'] is None
    assert result['reason'].startswith('contour_too_small')


@pytest.mark.parametrize('detection,reason', [
    ({'color': 'red'}, 'missing_detection_box'),
    ({'color': 'red', 'box_xywh': [1.0, 2.0, 0.0, 10.0]}, 'invalid_detection_box'),
])
def test_bad_detection_box_fails_closed(kin, detection, reason):
    img = np.full((480, 640, 3), 40, dtype=np.uint8)
    result = est.estimate_cube_yaw(img, detection, ALIGN, kin, color='red')
    assert result['yaw_confident'] is False
    assert result['reason'] == reason


def test_unsupported_colour_fails_closed(kin):
    img = np.full((480, 640, 3), 40, dtype=np.uint8)
    result = est.estimate_cube_yaw(img, {'color': 'green', 'box_xywh': [1, 1, 10, 10]},
                                   ALIGN, kin, color='green')
    assert result['yaw_confident'] is False
    assert result['reason'].startswith('unsupported_color')


def test_projection_failure_is_caught_not_raised(kin):
    class BrokenKin:
        desk_z_mm = -79.4
        intrinsics = kin.intrinsics

        def pixel_to_base_on_plane_mm(self, *args, **kwargs):
            raise ValueError('ray nearly parallel to the plane')

        def camera_to_base_mm(self, pose):
            raise ValueError('no pose')

    img, uv = render_cube(kin, ALIGN, 0.0, 175.0, 0.0, 'red')
    result = est.estimate_cube_yaw(img, detection_for(uv), ALIGN, BrokenKin(), color='red')
    assert result['yaw_confident'] is False
    assert result['reason'].startswith('projection_failed')


# --- 8098 client ------------------------------------------------------------------
def _detector_payload(detections, frame_id=7):
    return {'module': 'detector', 'model': 'grasp320', 'frame_id': frame_id,
            'frame_age_s': 0.02, 'frame_repeated': False,
            'detections': detections, 'rejected': [],
            'motion_enabled': False, 'hardware_io': False}


def _cube_payload(color='red'):
    return {'color': color, 'confidence': 0.91, 'box_xywh': [300.0, 300.0, 60.0, 60.0]}


def test_detector_timeout_is_reported_not_raised():
    def boom():
        raise TimeoutError('8098 timed out')

    report = est.fetch_cube_detections(fetch=boom, color='red')
    assert report['ok'] is False
    assert report['available'] is False
    assert '8098 unavailable' in report['reason']
    assert report['detections'] == []


def test_detector_empty_detection_list_is_reported():
    report = est.fetch_cube_detections(
        fetch=lambda: _detector_payload([]), color='any', clock=lambda: 1.0)
    assert report['ok'] is True
    assert report['detections'] == []
    assert report['frame_id'] == 7
    assert 'no matching cube' in report['reason']


def test_detector_filters_by_colour_and_keeps_frame_identity():
    payload = _detector_payload([_cube_payload('red'), _cube_payload('blue')])
    red = est.fetch_cube_detections(fetch=lambda: payload, color='red', clock=lambda: 1.0)
    assert red['ok'] is True
    assert {d['color'] for d in red['detections']} == {'red'}
    assert red['detections'][0]['score'] == pytest.approx(0.91)
    both = est.fetch_cube_detections(fetch=lambda: payload, color='any', clock=lambda: 1.0)
    assert len(both['detections']) == 2
    assert both['source'] == '8098'
    assert both['model'] == 'grasp320'


def test_hsv_fallback_is_explicitly_flagged_as_demo(kin):
    img, _uv = render_cube(kin, ALIGN, 0.0, 175.0, 0.0, 'red')

    def boom():
        raise OSError('connection refused')

    report = est.fetch_cube_detections(fetch=boom, color='red', allow_hsv_fallback=True,
                                       bgr_image=img)
    assert report['ok'] is True
    assert report['source'] == 'hsv_fallback'
    assert 'DEMO' in report['reason']
    assert report['detections'] and report['detections'][0]['hsv_fallback'] is True


def test_fetch_cube_detections_rejects_bad_arguments():
    with pytest.raises(ValueError):
        est.fetch_cube_detections(fetch=lambda: {}, color='green')
    with pytest.raises(ValueError):
        est.fetch_cube_detections(fetch=lambda: {}, model='frozen320')


# --- full read-only scene ----------------------------------------------------------
def test_analyze_scene_estimates_and_plans_with_the_injected_detector(kin):
    img, uv = render_cube(kin, ALIGN, 36.0, 175.0, 0.0, 'red')
    det = detection_for(uv, 'red')
    payload = _detector_payload([{'color': det['color'], 'confidence': 0.9,
                                  'box_xywh': det['box_xywh']}])
    scene = est.analyze_cube_scene(img, ALIGN, kin, fetch=lambda: payload, color='red')
    assert scene['detector']['ok'] is True
    assert len(scene['cubes']) == 1
    cube = scene['cubes'][0]
    assert cube['yaw_confident'] is True
    assert cube['plan']['needs_orbit'] is True
    assert cube['plan']['orbit_direction'] == 'ccw'
    assert len(cube['plan']['summary_text']) > 0
    assert scene['best']['theta_deg'] == pytest.approx(cube['theta_deg'])
    overlay = scene['overlay_bgr']
    assert overlay.shape == img.shape and overlay.dtype == np.uint8
    assert not np.array_equal(overlay, img)


def test_overlay_does_not_mutate_the_input_frame(kin):
    img, uv = render_cube(kin, ALIGN, 0.0, 175.0, 0.0, 'red')
    original = img.copy()
    cube = est.estimate_cube_yaw(img, detection_for(uv), ALIGN, kin, color='red')
    cube['plan'] = est.plan_cube_orbit(cube['center_xy_mm'], cube['theta_deg'], True)
    cube['_kin'] = kin
    cube['_pose'] = ALIGN
    cube['_image_size'] = (640, 480)
    out = est.draw_cube_pose_overlay(img, [cube])
    assert np.array_equal(img, original)
    assert out is not img


def test_estimate_cubes_attaches_a_plan_to_every_detection(kin):
    img, uv = render_cube(kin, ALIGN, 0.0, 175.0, 0.0, 'red')
    detections = [detection_for(uv, 'red'),
                  {'color': 'blue', 'box_xywh': [5.0, 5.0, 20.0, 20.0]}]
    cubes = est.estimate_cubes(img, detections, ALIGN, kin, color='any')
    assert len(cubes) == 2
    assert all('plan' in cube for cube in cubes)
    assert cubes[1]['plan']['needs_orbit'] is False


def test_exported_pose_constants_match_the_field_contract():
    assert est.ALIGN_POSE_PWMS == {0: 1500, 1: 1589, 2: 2100, 3: 900}
    assert est.SEARCH_POSE_PWMS == {0: 1500, 1: 1856, 2: 2100, 3: 900}
    assert 4 not in est.ALIGN_POSE_PWMS and 4 not in est.SEARCH_POSE_PWMS


def test_canonical_320x240_boxes_are_scaled_to_640x480_image(kin):
    img, uv = render_cube(kin, ALIGN, 30.0, 175.0, 0.0, 'red')
    det640 = detection_for(uv, 'red')
    x, y, w, h = det640['box_xywh']
    # Real Pi 8098 returns box_xywh in canonical_resolution=[320, 240] on 640x480 source.
    payload = {
        'model': 'frozen320',
        'frame_id': 99,
        'frame_age_s': 0.02,
        'source_resolution': [640, 480],
        'canonical_resolution': [320, 240],
        'detections': [{
            'color': 'red',
            'confidence': 0.94,
            'box_xywh': [x / 2.0, y / 2.0, w / 2.0, h / 2.0],
        }],
    }
    scene = est.analyze_cube_scene(img, ALIGN, kin, fetch=lambda: payload, color='red')
    assert scene['detector']['canonical_resolution'] == [320, 240]
    assert scene['best'] is not None
    assert scene['best']['yaw_confident'] is True
    assert abs(scene['best']['theta_deg'] - 30.0) <= 2.5
    assert scene['best']['plan']['needs_orbit'] is True
    assert scene['best']['plan']['orbit_direction'] == 'ccw'
