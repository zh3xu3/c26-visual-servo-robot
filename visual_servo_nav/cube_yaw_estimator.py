"""Plan-3 vision core: 8098 cube detection -> base-plane 3D yaw theta -> mecanum orbit.

Why this module exists: the C26 arm lost `ID 4 (wrist_roll)`, so a 30 mm cube whose
EDGE faces the robot can be grasped vertically, but a cube whose CORNER faces the
robot (42.4 mm diagonal) gets thrown. Plan 3 fixes that by orbiting the chassis
around the cube centre until an edge is perpendicular to the robot +X axis.

The hard geometric point: never read the angle from the 2D pixels. At the verified
ALIGN_POSE the camera looks at the desk from a tilted axis, so a 2D minAreaRect picks
up 10-15 deg of perspective error. Instead every contour point is back-projected
through the verified Eye-in-Hand transform onto the robot-base horizontal plane, and
the rectangle is fitted in real millimetres.

Safety boundary: strictly read-only. This module never opens a serial port, never
emits $C26ARM! / $Car: / a servo frame, and never addresses the broken ID 4.
The two observation postures below are the field-verified zero-blind-spot poses.
"""
from __future__ import annotations

import json
import math
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import numpy as np

from visual_servo_nav.detection_stream import (
    DEFAULT_DETECTOR_URL,
    normalize_detect_payload,
)

TASK_ID = "C26-PLAN3-CUBE-YAW-20261209"

# --- field-verified zero-blind-spot observation postures (ID 4 always excluded) ---
# ID 0 = 1500 (0 deg, locked dead ahead), ID 2 = 2100 (+81 deg), ID 3 = 900 (+81 deg);
# only the shoulder ID 1 changes between search and align.
SEARCH_POSE_PWMS = {0: 1500, 1: 1856, 2: 2100, 3: 900}
ALIGN_POSE_PWMS = {0: 1500, 1: 1589, 2: 2100, 3: 900}

DEFAULT_CUBE_EDGE_MM = 30.0
DEFAULT_CUBE_HEIGHT_MM = 30.0
DEFAULT_CENTER_HEIGHT_MM = 15.0
ORBIT_TRIGGER_DEG = 20.0
TARGET_GRASP_X_MM = 170.0
THETA_LIMIT_DEG = 45.0

DEFAULT_MAX_ASPECT_RATIO = 1.9
DEFAULT_MIN_SIDE_MM = 8.0
DEFAULT_MIN_MASK_AREA_PX = 120
DEFAULT_MIN_SATURATION = 70
DEFAULT_MIN_VALUE = 45
DEFAULT_ROI_EXPAND = 0.25
DEFAULT_MAX_PROJECTION_POINTS = 240
DEFAULT_TIMEOUT_S = 2.0

# OpenCV hue is 0..179. Red wraps around 0, so it needs both bands merged.
_HSV_RANGES = {
    "red": ((0, 12), (168, 180)),
    "blue": ((100, 130),),
}
_BGR = {"red": (0, 0, 255), "blue": (255, 0, 0)}


def _finite(value):
    return type(value) in (int, float) and not isinstance(value, bool) and math.isfinite(float(value))


def normalize_theta_deg(alpha_deg):
    """Reduce a square edge angle modulo the 90 deg symmetry into (-45, +45].

    0 deg means one cube edge is exactly perpendicular to the robot +X axis (the
    directly graspable "edge facing the robot" pose); +45/-45 means a corner points
    at the robot. Positive is counter-clockwise seen from +Z (right-hand rule).
    """
    if not _finite(alpha_deg):
        raise ValueError("alpha_deg must be a finite number")
    theta = (float(alpha_deg) + THETA_LIMIT_DEG) % (2.0 * THETA_LIMIT_DEG) - THETA_LIMIT_DEG
    if theta <= -THETA_LIMIT_DEG:
        theta += 2.0 * THETA_LIMIT_DEG
    return theta


def cube_color_mask(bgr_image, color, *, roi=None, min_saturation=DEFAULT_MIN_SATURATION,
                    min_value=DEFAULT_MIN_VALUE, ksize=3):
    """Return the HSV colour mask for `color` ("red" or "blue") clipped to `roi`."""
    if color not in _HSV_RANGES:
        raise ValueError(f"unsupported colour {color!r}; expected red or blue")
    if bgr_image is None or getattr(bgr_image, "ndim", 0) != 3:
        raise ValueError("a BGR image is required")
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for hue_lo, hue_hi in _HSV_RANGES[color]:
        mask |= cv2.inRange(hsv, (hue_lo, int(min_saturation), int(min_value)),
                            (hue_hi, 255, 255))
    if roi is not None:
        clipped = np.zeros_like(mask)
        x0, y0, x1, y1 = roi
        clipped[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        mask = clipped
    if ksize:
        kernel = np.ones((int(ksize), int(ksize)), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _largest_contour(mask):
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if not contours:
        return None, 0.0
    best = max(contours, key=cv2.contourArea)
    return best, float(cv2.contourArea(best))


def _roi_from_box(box_xywh, image_size, expand=DEFAULT_ROI_EXPAND):
    w_img, h_img = int(image_size[0]), int(image_size[1])
    x, y, w, h = [float(v) for v in box_xywh[:4]]
    pad = float(expand) * max(w, h)
    x0 = int(max(0, math.floor(x - pad)))
    y0 = int(max(0, math.floor(y - pad)))
    x1 = int(min(w_img, math.ceil(x + w + pad)))
    y1 = int(min(h_img, math.ceil(y + h + pad)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        raise ValueError("detection box is degenerate")
    return x0, y0, x1, y1


def _subsample(points, limit):
    """Keep at most `limit` evenly spaced points so projection cost stays bounded."""
    if len(points) <= limit:
        return points
    step = int(math.ceil(len(points) / float(limit)))
    return points[::step]


def _project_uv(kin, arm_pose_pwms, uv_points, *, plane_z_mm, image_size):
    """Back-project pixel points onto the robot-base plane z = plane_z_mm (mm)."""
    out = []
    for u_px, v_px in uv_points:
        hit = kin.pixel_to_base_on_plane_mm(
            float(u_px), float(v_px), arm_pose_pwms,
            plane_z_mm=float(plane_z_mm), image_size=image_size)
        out.append((float(hit["base_xyz_mm"][0]), float(hit["base_xyz_mm"][1])))
    return np.asarray(out, dtype=np.float64)


def base_plane_to_pixel(kin, arm_pose_pwms, xy_mm, *, plane_z_mm, image_size=(640, 480)):
    """Inverse of the plane projection: base-plane (X, Y) mm -> pixel (u, v)."""
    pts = np.asarray([[float(xy_mm[0]), float(xy_mm[1])]], dtype=np.float64)
    T_c2b = np.asarray(kin.camera_to_base_mm(arm_pose_pwms), dtype=np.float64)
    T_b2c = np.linalg.inv(T_c2b)
    hom = np.array([[pts[0, 0]], [pts[0, 1]], [float(plane_z_mm)], [1.0]])
    cam = (T_b2c @ hom)[:3, 0]
    if float(cam[2]) <= 1e-6:
        return None
    K = np.asarray(kin.intrinsics["K"], dtype=np.float64)
    D = np.asarray(kin.intrinsics["D"], dtype=np.float64)
    uv, _ = cv2.projectPoints(cam.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    u, v = float(uv[0, 0, 0]), float(uv[0, 0, 1])
    w, h = int(image_size[0]), int(image_size[1])
    return (u * w / 640.0, v * h / 480.0)


def _rotate(points, theta_rad):
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.column_stack((c * points[:, 0] + s * points[:, 1],
                            -s * points[:, 0] + c * points[:, 1]))


def _unrotate(points, theta_rad):
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.column_stack((c * points[:, 0] - s * points[:, 1],
                            s * points[:, 0] + c * points[:, 1]))


def _top_face_center_mm(projected_mm, theta_deg, edge_mm, camera_xy_mm):
    """Recover the 30 mm top-face footprint centre from the projected point cloud.

    A cube seen from a tilted camera shows its top face PLUS a foreshortened skirt of
    the near side faces. Back-projecting that skirt onto the top-face plane drags the
    points *towards the camera*, never away from it, so the silhouette boundary on the
    far side of each edge axis is exactly a top-face edge. Anchoring the known 30 mm
    square at that far edge therefore recovers the true centre and rejects the skirt,
    which a naive minAreaRect centre cannot do (it is biased several millimetres).

    Returns (centre_xy_mm, coverage) or None.
    """
    if projected_mm is None or len(projected_mm) < 8:
        return None
    if camera_xy_mm is None:
        return None
    theta_rad = math.radians(float(theta_deg))
    local = _rotate(projected_mm, theta_rad)
    cam_local = _rotate(np.asarray([camera_xy_mm], dtype=np.float64), theta_rad)[0]
    edge = float(edge_mm)
    tol = 1.12

    def _span(values, cam_value):
        lo, hi = float(values.min()), float(values.max())
        if hi - lo <= edge * tol:
            # No skirt along this axis: the cloud already spans the top face.
            return lo, hi
        if cam_value >= 0.5 * (lo + hi):
            # Camera sits on the + side, so the far (un-skirted) edge is at lo.
            return lo, lo + edge
        return hi - edge, hi

    u0, u1 = _span(local[:, 0], float(cam_local[0]))
    v0, v1 = _span(local[:, 1], float(cam_local[1]))
    centre = _unrotate(np.asarray([[(u0 + u1) / 2.0, (v0 + v1) / 2.0]], dtype=np.float64),
                       theta_rad)[0]
    inside = ((local[:, 0] >= u0) & (local[:, 0] <= u1)
              & (local[:, 1] >= v0) & (local[:, 1] <= v1))
    coverage = float(np.count_nonzero(inside)) / float(len(local))
    return (centre, coverage)


def estimate_cube_yaw(bgr_image, detection, arm_pose_pwms, kin, *,
                      color=None, plane_z_mm=None,
                      object_height_mm=DEFAULT_CUBE_HEIGHT_MM,
                      edge_mm=DEFAULT_CUBE_EDGE_MM,
                      image_size=(640, 480), roi_expand=DEFAULT_ROI_EXPAND,
                      min_mask_area_px=DEFAULT_MIN_MASK_AREA_PX,
                      max_aspect_ratio=DEFAULT_MAX_ASPECT_RATIO,
                      min_side_mm=DEFAULT_MIN_SIDE_MM,
                      min_saturation=DEFAULT_MIN_SATURATION,
                      min_value=DEFAULT_MIN_VALUE,
                      max_projection_points=DEFAULT_MAX_PROJECTION_POINTS):
    """Estimate one cube yaw theta on the robot-base horizontal plane (read-only).

    Returns a dict that is always safe to serialise; `yaw_confident=False` with a
    `reason` means the caller must NOT act on theta (fail-closed).
    """
    result = {
        "ok": False,
        "yaw_confident": False,
        "reason": "not_run",
        "theta_deg": None,
        "center_xy_mm": None,
        "center_xyz_mm": None,
        "rect_center_xy_mm": None,
        "box_size_mm": None,
        "aspect_ratio": None,
        "projected_area_mm2": None,
        "mask_area_px": 0,
        "contour_points": [],
        "polygon_px": [],
        "polygon_vertex_count": 0,
        "rect_points_mm": [],
        "rect_points_px": [],
        "plane_z_mm": None,
        "color": color,
        "detection": detection if isinstance(detection, dict) else None,
        "top_face_coverage": None,
    }
    try:
        return _estimate_cube_yaw_impl(
            result, bgr_image, detection, arm_pose_pwms, kin,
            color=color, plane_z_mm=plane_z_mm, object_height_mm=object_height_mm,
            edge_mm=edge_mm, image_size=image_size, roi_expand=roi_expand,
            min_mask_area_px=min_mask_area_px, max_aspect_ratio=max_aspect_ratio,
            min_side_mm=min_side_mm, min_saturation=min_saturation,
            min_value=min_value, max_projection_points=max_projection_points)
    except Exception as exc:  # noqa: BLE001 - a bad frame must never crash the caller
        result["reason"] = f"estimate_failed: {exc}"
        return result


def _fail(result, reason):
    result["ok"] = False
    result["yaw_confident"] = False
    result["reason"] = reason
    return result


def _estimate_cube_yaw_impl(result, bgr_image, detection, arm_pose_pwms, kin, *,
                           color, plane_z_mm, object_height_mm, edge_mm, image_size,
                           roi_expand, min_mask_area_px, max_aspect_ratio,
                           min_side_mm, min_saturation, min_value,
                           max_projection_points):
    if bgr_image is None or getattr(bgr_image, "ndim", 0) != 3:
        return _fail(result, "no_image")
    if not isinstance(detection, dict) or not isinstance(detection.get("box_xywh"), (list, tuple)):
        return _fail(result, "missing_detection_box")
    box = [float(v) for v in detection["box_xywh"][:4]]
    if len(box) != 4 or not all(math.isfinite(v) for v in box) or box[2] <= 1 or box[3] <= 1:
        return _fail(result, "invalid_detection_box")
    label = color or detection.get("color")
    if label not in _HSV_RANGES:
        return _fail(result, f"unsupported_color:{label}")
    result["color"] = label
    desk_z = float(getattr(kin, "desk_z_mm", -79.4))
    z_plane = desk_z + float(object_height_mm) if plane_z_mm is None else float(plane_z_mm)
    if not math.isfinite(z_plane):
        return _fail(result, "invalid_plane")
    result["plane_z_mm"] = round(z_plane, 2)
    try:
        roi = _roi_from_box(box, image_size, expand=roi_expand)
    except ValueError as exc:
        return _fail(result, str(exc))
    mask = cube_color_mask(bgr_image, label, roi=roi, min_saturation=min_saturation,
                           min_value=min_value)
    contour, area_px = _largest_contour(mask)
    result["mask_area_px"] = int(area_px)
    if contour is None or area_px < float(min_mask_area_px):
        return _fail(result, f"contour_too_small:{int(area_px)}")
    # Polygon approximation is kept as a diagnostic/overlay hint: the actual fit runs
    # on the dense boundary because the fixed-size top-face anchor needs many points.
    perimeter = float(cv2.arcLength(contour, True))
    approx = cv2.approxPolyDP(contour, 0.02 * max(perimeter, 1.0), True).reshape(-1, 2)
    result["polygon_px"] = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in approx]
    result["polygon_vertex_count"] = int(len(approx))
    dense = contour.reshape(-1, 2).astype(np.float64)
    dense = _subsample(dense, int(max_projection_points))
    try:
        projected = _project_uv(kin, arm_pose_pwms, dense, plane_z_mm=z_plane,
                               image_size=image_size)
    except (ValueError, ZeroDivisionError) as exc:
        return _fail(result, f"projection_failed: {exc}")
    if projected is None or len(projected) < 4 or not np.isfinite(projected).all():
        return _fail(result, "projection_failed")
    rect = cv2.minAreaRect(projected.astype(np.float32))
    (_, _), (rect_w, rect_h), raw_angle = rect
    box_pts = cv2.boxPoints(rect)
    edge_vec = box_pts[1] - box_pts[0]
    theta = normalize_theta_deg(math.degrees(math.atan2(float(edge_vec[1]),
                                                float(edge_vec[0]))))
    short_side, long_side = sorted((float(rect_w), float(rect_h)))
    aspect = long_side / short_side if short_side > 1e-6 else float("inf")
    result["theta_deg"] = round(theta, 3)
    result["box_size_mm"] = [round(short_side, 2), round(long_side, 2)]
    result["aspect_ratio"] = None if not math.isfinite(aspect) else round(aspect, 3)
    result["projected_area_mm2"] = round(float(rect_w) * float(rect_h), 2)
    result["rect_center_xy_mm"] = [round(float(rect[0][0]), 2), round(float(rect[0][1]), 2)]
    result["rect_points_mm"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in box_pts]
    result["contour_points"] = [[round(float(p[0]), 2), round(float(p[1]), 2)]
                               for p in projected[:200]]
    if short_side < float(min_side_mm):
        return _fail(result, f"side_too_small:{short_side:.1f}mm")
    if not math.isfinite(aspect) or aspect > float(max_aspect_ratio):
        return _fail(result, f"aspect_out_of_range:{aspect:.2f}")
    cam_xy = np.asarray(kin.camera_to_base_mm(arm_pose_pwms), dtype=np.float64)[:3, 3][:2]
    fit = _top_face_center_mm(projected, theta, float(edge_mm), cam_xy)
    if fit is None:
        return _fail(result, "top_face_fit_failed")
    centre_local, coverage = fit
    result["top_face_coverage"] = round(float(coverage), 3)
    if coverage is not None and coverage < 0.15:
        return _fail(result, f"top_face_fit_failed:{coverage:.2f}")
    cx, cy = float(centre_local[0]), float(centre_local[1])
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return _fail(result, "non_finite_centre")
    result["center_xy_mm"] = [round(cx, 2), round(cy, 2)]
    result["center_xyz_mm"] = [round(cx, 2), round(cy, 2), round(z_plane, 2)]
    rect_px = []
    for px, py in box_pts:
        uv = base_plane_to_pixel(kin, arm_pose_pwms, (px, py),
                                 plane_z_mm=z_plane, image_size=image_size)
        rect_px.append(None if uv is None else [round(uv[0], 1), round(uv[1], 1)])
    result["rect_points_px"] = rect_px
    result["ok"] = True
    result["yaw_confident"] = True
    result["reason"] = "ok"
    return result

def plan_cube_orbit(center_xy_mm, theta_deg, yaw_confident, *,
                    orbit_trigger_deg=ORBIT_TRIGGER_DEG,
                    target_grasp_x_mm=TARGET_GRASP_X_MM):
    """Plan-3 mecanum decision: orbit the cube until an edge faces the robot.

    Read-only advice. orbit_direction is the shortest chassis yaw that turns the
    nearest cube edge perpendicular to the robot +X axis: the face normal currently
    points at theta from +X, so a CCW (positive) tilt needs a CCW orbit and a CW
    (negative) tilt needs a CW orbit, with magnitude |theta| <= 45 deg.
    """
    if not _finite(orbit_trigger_deg) or not 0.0 < float(orbit_trigger_deg) <= THETA_LIMIT_DEG:
        raise ValueError("orbit_trigger_deg must be in (0, 45] degrees")
    if not _finite(target_grasp_x_mm) or float(target_grasp_x_mm) <= 0:
        raise ValueError("target_grasp_x_mm must be a positive distance")
    trigger = float(orbit_trigger_deg)
    target_x = float(target_grasp_x_mm)
    radius = 0.0
    centre = None
    if isinstance(center_xy_mm, (list, tuple)) and len(center_xy_mm) >= 2 \
            and _finite(center_xy_mm[0]) and _finite(center_xy_mm[1]):
        centre = (float(center_xy_mm[0]), float(center_xy_mm[1]))
        radius = math.hypot(centre[0], centre[1])
    theta_ok = _finite(theta_deg)
    theta = float(theta_deg) if theta_ok else None
    confident = bool(yaw_confident) and theta_ok and centre is not None
    needs_orbit = bool(confident and abs(theta) > trigger)
    orbit_angle = abs(theta) if needs_orbit else 0.0
    if not needs_orbit:
        direction = "none"
    else:
        direction = "ccw" if theta > 0 else "cw"
    if not confident:
        if centre is None:
            summary = "未获得方块基座坐标，无法给出绕角建议（请先识别方块）"
        elif not theta_ok:
            summary = "偏角 theta 不可用，无法给出绕角建议（请先识别方块）"
        else:
            summary = "偏角置信度不足（必要时请改换 ALIGN_POSE 或重新识别），切勿据此绕角"
    elif needs_orbit:
        turn = "逆时针" if direction == "ccw" else "顺时针"
        summary = (f"角偏转 {theta:+.1f}°，建议麦轮绕方块{turn}转 {orbit_angle:.1f}° 对正边面，"
                   f"再停至 X={target_x:.0f} mm 垂直 90° 下抓")
    else:
        summary = f"边已正对（偏角 {theta:+.1f}° ≤ {trigger:.0f}°），可直接垂直抓取"
    return {
        "needs_orbit": bool(needs_orbit),
        "orbit_angle_deg": round(float(orbit_angle), 3),
        "orbit_direction": direction,
        "orbit_radius_mm": round(float(radius), 2),
        "suggested_final_base_xy_mm": [round(target_x, 2), 0.0],
        "summary_text": summary,
        "theta_deg": None if theta is None else round(theta, 3),
        "yaw_confident": bool(confident),
        "orbit_trigger_deg": round(trigger, 3),
        "cube_center_xy_mm": None if centre is None else [round(centre[0], 2), round(centre[1], 2)],
    }


def _status_of(cube):
    plan = cube.get("plan") or {}
    if not cube.get("yaw_confident"):
        return "low_conf", (0, 0, 200)
    if plan.get("needs_orbit"):
        return "orbit", (0, 140, 255)
    return "direct", (0, 180, 0)


def _draw_arrow(img, p0, p1, color, thickness=2):
    if p0 is None or p1 is None:
        return
    cv2.arrowedLine(img, (int(round(p0[0])), int(round(p0[1]))),
                    (int(round(p1[0])), int(round(p1[1]))), color, thickness,
                    tipLength=0.18)


def draw_cube_pose_overlay(bgr_image, results):
    """Draw the read-only Plan-3 overlay: detection box, projected square, theta, orbit.

    Text is ASCII on purpose: OpenCV Hershey fonts cannot render CJK glyphs, so the
    Chinese explanation stays in the 8095 card while the image keeps ASCII labels.
    """
    if bgr_image is None:
        raise ValueError("a BGR image is required")
    canvas = bgr_image.copy()
    items = results if isinstance(results, (list, tuple)) else [results]
    for cube in items:
        if not isinstance(cube, dict):
            continue
        detection = cube.get("detection") or {}
        box = detection.get("box_xywh")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            x, y, w, h = [int(round(float(v))) for v in box]
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 255, 0), 1)
        status, colour = _status_of(cube)
        pts = [p for p in (cube.get("rect_points_px") or []) if p]
        if len(pts) == 4:
            poly = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [poly], True, colour, 2)
        centre = cube.get("center_xy_mm")
        theta = cube.get("theta_deg")
        if centre and _finite(theta):
            dx = 25.0 * math.cos(math.radians(float(theta)))
            dy = 25.0 * math.sin(math.radians(float(theta)))
            try:
                kin = cube["_kin"]
                pose = cube["_pose"]
                plane_z = float(cube["plane_z_mm"])
                size = tuple(cube.get("_image_size") or (640, 480))
                p0 = base_plane_to_pixel(kin, pose, centre, plane_z_mm=plane_z, image_size=size)
                p1 = base_plane_to_pixel(kin, pose, (centre[0] + dx, centre[1] + dy),
                                         plane_z_mm=plane_z, image_size=size)
                _draw_arrow(canvas, p0, p1, colour, 2)
                if p0 is not None:
                    cv2.drawMarker(canvas, (int(round(p0[0])), int(round(p0[1]))),
                                   colour, cv2.MARKER_CROSS, 12, 2)
            except (KeyError, ValueError, TypeError):
                pass
        label_box = box if isinstance(box, (list, tuple)) and len(box) == 4 else (10, 10, 1, 1)
        tx = int(max(4, min(600, float(label_box[0]))))
        ty = int(max(30, float(label_box[1]) - 8))
        lines = []
        if centre and _finite(theta):
            lines.append(f"theta={float(theta):+.1f}deg  X={centre[0]:.1f} Y={centre[1]:.1f}mm")
        else:
            lines.append("theta=n/a (" + str(cube.get("reason")) + ")")
        plan = cube.get("plan") or {}
        if status == "direct":
            lines.append("DIRECT GRASP (edge faces robot)")
        elif status == "orbit":
            direction = str(plan.get("orbit_direction") or "").upper()
            angle = float(plan.get("orbit_angle_deg") or 0.0)
            lines.append(f"ORBIT {direction} {angle:.1f}deg")
        else:
            lines.append("LOW CONFIDENCE - do not orbit")
        for row, text in enumerate(lines):
            y_row = ty + row * 15
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(canvas, (tx - 2, y_row - th - 2), (tx + tw + 2, y_row + 3),
                          (0, 0, 0), -1)
            cv2.putText(canvas, text, (tx, y_row), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        colour, 1, cv2.LINE_AA)
    return canvas


def _default_opener():
    return build_opener(ProxyHandler({})).open


def _http_detect(url, model, opener, timeout_s):
    body = json.dumps({"model": model}).encode("utf-8")
    request = Request(url, data=body, method="POST",
                      headers={"Content-Type": "application/json"})
    with opener(request, timeout=float(timeout_s)) as response:
        raw = response.read()
    return json.loads(raw.decode("utf-8"))


def _fallback_detections(bgr_image, colors, *, min_area_px=200):
    """Demo-only HSV blob detections used when 8098 cannot be reached."""
    out = []
    for name in colors:
        mask = cube_color_mask(bgr_image, name)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < float(min_area_px):
                continue
            x, y, w, h = cv2.boundingRect(contour)
            out.append({
                "color": name,
                "score": None,
                "box_xywh": [float(x), float(y), float(w), float(h)],
                "cx": float(x) + w / 2.0,
                "cy": float(y) + h / 2.0,
                "hsv_fallback": True,
            })
    out.sort(key=lambda item: item["box_xywh"][2] * item["box_xywh"][3], reverse=True)
    return out


def _scale_detections_to_image(detections, payload, bgr_image):
    """Scale detector boxes from payload['canonical_resolution'] to bgr_image size."""
    if bgr_image is None or getattr(bgr_image, "ndim", 0) < 2:
        return detections, None
    canon = payload.get("canonical_resolution") if isinstance(payload, dict) else None
    if not (isinstance(canon, (list, tuple)) and len(canon) >= 2):
        return detections, None
    try:
        det_w, det_h = float(canon[0]), float(canon[1])
    except (TypeError, ValueError):
        return detections, None
    if det_w <= 0 or det_h <= 0:
        return detections, None
    img_h, img_w = float(bgr_image.shape[0]), float(bgr_image.shape[1])
    if abs(det_w - img_w) < 0.5 and abs(det_h - img_h) < 0.5:
        return detections, [int(det_w), int(det_h)]
    sx, sy = img_w / det_w, img_h / det_h
    scaled = []
    for item in detections:
        row = dict(item)
        box = row.get("box_xywh")
        if isinstance(box, (list, tuple)) and len(box) >= 4:
            x, y, w, h = [float(v) for v in box[:4]]
            nx, ny, nw, nh = x * sx, y * sy, w * sx, h * sy
            row["box_xywh"] = [nx, ny, nw, nh]
            row["cx"] = nx + nw / 2.0
            row["cy"] = ny + nh / 2.0
        scaled.append(row)
    return scaled, [int(det_w), int(det_h)]


def fetch_cube_detections(*, fetch=None, url=DEFAULT_DETECTOR_URL, model="grasp320",
                          color="any", timeout_s=DEFAULT_TIMEOUT_S, opener=None,
                          clock=None, allow_hsv_fallback=False, bgr_image=None):
    """Query 8098 (or an injected fetcher) for cube detections; never raises.

    A dead detector is reported as ok=False with a reason so the caller can show the
    cause instead of failing. allow_hsv_fallback only ever produces DEMO detections
    (flagged hsv_fallback=True), never a calibration-grade result.
    """
    if color not in ("red", "blue", "any"):
        raise ValueError("color must be red, blue or any")
    if model not in ("grasp320", "search640"):
        raise ValueError("model must be grasp320 or search640")
    if fetch is not None and not callable(fetch):
        raise ValueError("fetch must be callable")
    import time as _time
    clock = clock or _time.monotonic
    opener = opener or _default_opener()
    report = {
        "ok": False,
        "available": False,
        "reason": None,
        "model": model,
        "color": color,
        "frame_id": None,
        "frame_age_s": None,
        "detections": [],
        "raw_count": 0,
        "source": None,
    }
    payload = None
    try:
        if fetch is not None:
            payload = fetch()
        else:
            payload = _http_detect(url, model, opener, timeout_s)
    except Exception as exc:  # noqa: BLE001 - an unreachable service is a state, not a crash
        report["reason"] = f"8098 unavailable: {exc}"
    if isinstance(payload, dict):
        try:
            frame = normalize_detect_payload(payload, captured_at=float(clock()))
        except ValueError as exc:
            report["reason"] = f"8098 returned an invalid payload: {exc}"
        else:
            accepted, canon_res = _scale_detections_to_image(
                list(frame["detections"]["accepted"]), payload, bgr_image)
            report["frame_id"] = frame.get("frame_id")
            report["frame_age_s"] = frame.get("age_s")
            report["raw_count"] = len(accepted)
            if canon_res is not None:
                report["canonical_resolution"] = canon_res
            wanted = accepted if color == "any" else [d for d in accepted
                                                      if d.get("color") == color]
            report["detections"] = wanted
            report["ok"] = True
            report["available"] = True
            report["source"] = "8098"
            if not wanted:
                report["reason"] = "8098 reachable but reported no matching cube"
            return report
    elif payload is not None:
        report["reason"] = "8098 returned a non-object payload"
    if allow_hsv_fallback and bgr_image is not None:
        colors = ("red", "blue") if color == "any" else (color,)
        demo = _fallback_detections(bgr_image, colors)
        report["detections"] = demo
        report["raw_count"] = len(demo)
        report["ok"] = True
        report["available"] = True
        report["source"] = "hsv_fallback"
        report["reason"] = "8098 unavailable - DEMO HSV fallback only (not a detector result)"
    return report


def estimate_cubes(bgr_image, detections, arm_pose_pwms, kin, *, color="any",
                   orbit_trigger_deg=ORBIT_TRIGGER_DEG,
                   target_grasp_x_mm=TARGET_GRASP_X_MM, **estimate_kwargs):
    """Estimate every detection and attach its Plan-3 orbit advice."""
    out = []
    for detection in detections or []:
        label = detection.get("color")
        if color != "any" and label != color:
            continue
        cube = estimate_cube_yaw(bgr_image, detection, arm_pose_pwms, kin,
                                 color=label, **estimate_kwargs)
        cube["plan"] = plan_cube_orbit(cube.get("center_xy_mm"), cube.get("theta_deg"),
                                       cube.get("yaw_confident"),
                                       orbit_trigger_deg=orbit_trigger_deg,
                                       target_grasp_x_mm=target_grasp_x_mm)
        out.append(cube)
    return out


def analyze_cube_scene(bgr_image, arm_pose_pwms, kin, *, fetch=None,
                       url=DEFAULT_DETECTOR_URL, model="grasp320", color="any",
                       allow_hsv_fallback=False, timeout_s=DEFAULT_TIMEOUT_S,
                       image_size=(640, 480), opener=None,
                       orbit_trigger_deg=ORBIT_TRIGGER_DEG,
                       target_grasp_x_mm=TARGET_GRASP_X_MM, **estimate_kwargs):
    """One read-only pass: 8098 -> per-cube theta -> Plan-3 advice -> alpha overlay."""
    report = fetch_cube_detections(
        fetch=fetch, url=url, model=model, color=color, timeout_s=timeout_s,
        opener=opener, allow_hsv_fallback=allow_hsv_fallback, bgr_image=bgr_image)
    cubes = estimate_cubes(bgr_image, report["detections"], arm_pose_pwms, kin,
                           color=color, orbit_trigger_deg=orbit_trigger_deg,
                           target_grasp_x_mm=target_grasp_x_mm,
                           image_size=image_size, **estimate_kwargs)
    for cube in cubes:
        cube["_kin"] = kin
        cube["_pose"] = arm_pose_pwms
        cube["_image_size"] = tuple(image_size)
    overlay = draw_cube_pose_overlay(bgr_image, cubes)
    best = None
    confident = [c for c in cubes if c.get("yaw_confident")]
    if confident:
        best = max(confident, key=lambda c: float(c.get("mask_area_px") or 0))
    elif cubes:
        best = cubes[0]
    cleaned = [{k: v for k, v in cube.items() if not k.startswith("_")} for cube in cubes]
    best_clean = None if best is None else {k: v for k, v in best.items()
                                            if not k.startswith("_")}
    return {"detector": report, "cubes": cleaned, "best": best_clean,
            "overlay_bgr": overlay}