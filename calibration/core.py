"""Offline calibration mathematics. No hardware transport or motion commands."""
import cv2
import numpy as np


def finite(value, shape):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError('Invalid dimensions or non-finite numbers')
    return a


def board_points(spacing):
    if not np.isfinite(spacing) or not 0 < spacing <= 100:
        raise ValueError('Measure circle spacing in mm (0 < spacing <= 100)')
    return np.array([(x, y) for y in range(-2, 3) for x in range(-2, 3)], dtype=float) * spacing


def detect_grid(image):
    if image is None or image.dtype != np.uint8:
        raise ValueError('Unreadable image')
    params = cv2.SimpleBlobDetector_Params()
    params.filterByColor = True
    params.blobColor = 0
    params.filterByArea = True
    params.minArea, params.maxArea = 8, 100000
    params.filterByCircularity = False
    params.filterByConvexity = False
    params.filterByInertia = False
    ok, centers = cv2.findCirclesGrid(image, (5, 5),
        flags=cv2.CALIB_CB_SYMMETRIC_GRID,
        blobDetector=cv2.SimpleBlobDetector_create(params))
    if not ok:
        raise ValueError('Cannot detect all 25 circles; improve lighting and framing')
    return centers.reshape(25, 2)


def fit_intrinsics(views, image_size, spacing):
    size = finite(image_size, (2,))
    if (size <= 0).any() or (size != size.astype(int)).any():
        raise ValueError('Invalid image size')
    points = [finite(v, (25, 2)).astype(np.float32) for v in views]
    if len(points) < 15:
        raise ValueError('Need at least 15 varied views')
    unique = []
    for p in points:
        if not any(np.sqrt(np.mean((p - q)**2)) < 2 for q in unique):
            unique.append(p)
    if len(unique) < 15:
        raise ValueError('Views too similar; vary tilt, distance and position')
    obj = np.column_stack((board_points(spacing), np.zeros(25))).astype(np.float32)
    train = [p for i, p in enumerate(unique) if i % 5 != 0]
    holdout = [p for i, p in enumerate(unique) if i % 5 == 0]
    rms, k, dist, rotations, _ = cv2.calibrateCamera([obj]*len(train), train,
        tuple(size.astype(int)), None, None)
    # Low residuals alone cannot resolve the focal/depth ambiguity of parallel views.
    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
    spread = np.max(np.linalg.norm(normals[:, None] - normals[None, :], axis=2))
    focal = np.array([k[0, 0], k[1, 1]])
    if (not np.isfinite(k).all() or not .08 < spread
            or (focal < .2 * max(size)).any() or (focal > 5 * max(size)).any()):
        raise ValueError('Unreliable intrinsics: vary board tilt; focal length or pose diversity implausible')
    errors = []
    for p in holdout:
        ok, rv, tv = cv2.solvePnP(obj, p, k, dist)
        if not ok:
            raise ValueError('Held-out pose estimation failed')
        prediction = cv2.projectPoints(obj, rv, tv, k, dist)[0].reshape(-1, 2)
        errors.extend(np.sum((prediction-p)**2, axis=1).tolist())
    held = float(np.sqrt(np.mean(errors)))
    accepted = bool(np.isfinite(k).all() and np.isfinite(dist).all()
                    and k[0, 0] > 0 and k[1, 1] > 0 and rms < 1 and held < 1.5)
    return dict(K=k.tolist(), distortion=dist.ravel().tolist(), image_size=list(map(int, size)),
                spacing_mm=float(spacing), train_rms_px=float(rms), holdout_rms_px=held,
                holdout_views=len(holdout), accepted=accepted)


def undistort(points, camera):
    if not camera.get('accepted'):
        raise ValueError('Camera calibration not accepted')
    k = finite(camera['K'], (3, 3))
    return cv2.undistortPoints(np.asarray(points, dtype=float).reshape(-1, 1, 2),
        k, np.asarray(camera['distortion'], dtype=float), P=k).reshape(-1, 2)


def fit_plane(pixels, camera, spacing, orientation_confirmed):
    if orientation_confirmed is not True:
        raise ValueError('Confirm numbered grid orientation first')
    if spacing != camera['spacing_mm']:
        raise ValueError('Board spacing changed')
    pixels = finite(pixels, (25, 2))
    source = undistort(pixels, camera)
    target = board_points(spacing)
    mask = np.ones(25, dtype=bool)
    mask[[6, 8, 12, 16, 18]] = False
    h, _ = cv2.findHomography(source[mask], target[mask], 0)
    if h is None or not np.isfinite(h).all():
        raise ValueError('Degenerate plane')
    predicted = cv2.perspectiveTransform(source[~mask].reshape(-1, 1, 2), h).reshape(-1, 2)
    error = float(np.linalg.norm(predicted-target[~mask], axis=1).max())
    if not np.isfinite(error) or error > 2:
        raise ValueError('Plane held-out error exceeds 2 mm')
    return dict(H=h.tolist(), hull=cv2.convexHull(source.astype(np.float32)).reshape(-1, 2).tolist(),
                image_size=camera['image_size'], holdout_max_mm=error,
                valid_only_at_fixed_camera_pose=True)


def pixel_to_board(pixel, plane, camera, image_size):
    if list(image_size) != plane['image_size'] or list(image_size) != camera['image_size']:
        raise ValueError('Image resolution changed')
    p = undistort(finite(pixel, (2,)), camera)[0]
    if cv2.pointPolygonTest(np.array(plane['hull'], np.float32), tuple(p), False) < 0:
        raise ValueError('Point outside calibrated area')
    return cv2.perspectiveTransform(p.reshape(1, 1, 2), np.array(plane['H']))[0, 0].tolist()


def validate_pwm(pwm):
    p = finite(pwm, (6,))
    if (p < 500).any() or (p > 2500).any() or (p != np.round(p)).any():
        raise ValueError('Need 6 integer PWM values in 500..2500; NOT a mechanical safety limit')
    return p.astype(int).tolist()


def preview_pwm(xy, points):
    if len(points) != 3:
        raise ValueError('Preview supports exactly one triangle (3 points), not a multi-point policy')
    xy = finite(xy, (2,))
    records = [(finite(p['xy_mm'], (2,)), validate_pwm(p['pwm'])) for p in points]
    matrix = np.vstack((np.array([p[0] for p in records]).T, np.ones(3)))
    if abs(np.linalg.det(matrix)) >= 1e-6:
        weights = np.linalg.solve(matrix, np.r_[xy, 1])
        if (weights >= -1e-9).all():
            pwm = np.rint(weights @ np.array([p[1] for p in records])).astype(int).tolist()
            return dict(pwm=validate_pwm(pwm), motion_enabled=False,
                        warning='Numerical preview only; not a safe trajectory or a motion command')
    raise ValueError('Outside teaching triangles or insufficient non-collinear points')


def measured_error(target, measured):
    delta = finite(measured, (2,)) - finite(target, (2,))
    return dict(delta_mm=delta.tolist(), error_mm=float(np.linalg.norm(delta)))
