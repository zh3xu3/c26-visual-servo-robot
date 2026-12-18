"""Exploratory fixed HSV baseline, never infers grasp acceptance or metric pose."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

CONTRACT = {'image_size': [320, 240], 'orientation': 'rotated_180',
            'red_hue': [[0, 12], [170, 179]], 'blue_hue': [[90, 135]],
            'minimum_saturation': 70, 'minimum_value': 30,
            'minimum_contour_area_px': 50, 'minimum_extent_px': 8,
            'foreground_center_min_y_px': 80}


def detect_colors(rgb):
    if not isinstance(rgb, np.ndarray) or rgb.shape != (240, 320, 3) or rgb.dtype != np.uint8:
        raise ValueError('expected 320x240 uint8 RGB image')
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    detections = []
    for color in ('red', 'blue'):
        mask = np.zeros((240, 320), dtype=np.uint8)
        for lo, hi in CONTRACT[color + '_hue']:
            mask |= cv2.inRange(hsv, (lo, 70, 30), (hi, 255, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            x, y, w, h = cv2.boundingRect(contour)
            if area < 50 or min(w, h) < 8:
                continue
            moments = cv2.moments(contour)
            center = [float(moments['m10'] / moments['m00']),
                      float(moments['m01'] / moments['m00'])]
            clipped = x == 0 or y == 0 or x + w == 320 or y + h == 240
            candidates.append({'color': color, 'bbox_xywh': [x, y, w, h],
                'center_xy_px': center, 'colored_area_px': area,
                'touches_image_border': clipped, 'foreground': center[1] >= 80,
                'geometry_status': 'unknown_clipped' if clipped else 'not_estimated'})
        detections.extend(sorted(candidates, key=lambda d: -d['colored_area_px']))
    foreground = [i for i, candidate in enumerate(detections) if candidate['foreground']]
    return {'status': 'color_candidates' if foreground else 'unknown',
            'detections': detections, 'foreground_candidates': foreground,
            'pose_available': False, 'grasp_ready': None, 'hardware_io': False}


def analyze(record_path, output_dir):
    from .profile import strict_json
    source = Path(record_path).resolve(strict=True)
    manifest = strict_json(source.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'c26-exploratory-visual-groups-v1':
        raise ValueError('expected exploratory visual groups manifest')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    expected_present = matched_present = absent = rejected_absent = 0
    for row in manifest['images']:
        path = (source.parent / row['file']).resolve(strict=True)
        if not path.is_relative_to(source.parent) or path.suffix.lower() != '.jpg':
            raise ValueError('unsafe image path')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('image SHA256 mismatch')
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('invalid JPEG')
        result = detect_colors(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        foreground = [result['detections'][i] for i in result['foreground_candidates']]
        expected = row['foreground_color']
        if row['index'] != 1:
            if expected:
                expected_present += 1
                matched_present += int(any(d['color'] == expected for d in foreground))
            else:
                absent += 1
                rejected_absent += int(not foreground)
        annotated = bgr.copy()
        for detection in result['detections']:
            x, y, w, h = detection['bbox_xywh']
            color = (0, 0, 255) if detection['color'] == 'red' else (255, 160, 0)
            cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), color, 1)
            cv2.putText(annotated, detection['color'], (x, max(12, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1)
        cv2.imwrite(str(output / row['file']), annotated)
        records.append(dict(row, baseline=result))
    summaries = []
    for color in ('blue', 'red'):
        for group in ('near_middle', 'image_right', 'image_left', 'farther'):
            values = []
            for record in records:
                if record['foreground_color'] != color or record['visual_group'] != group:
                    continue
                candidates = [record['baseline']['detections'][i]
                    for i in record['baseline']['foreground_candidates']
                    if record['baseline']['detections'][i]['color'] == color]
                if candidates:
                    values.append(max(candidates, key=lambda d: d['colored_area_px']))
            summaries.append({'color': color, 'visual_group': group, 'found_images': len(values),
                'median_center_x_px': float(np.median([d['center_xy_px'][0] for d in values])) if values else None,
                'median_colored_area_px': float(np.median([d['colored_area_px'] for d in values])) if values else None,
                'clipped_images': sum(d['touches_image_border'] for d in values)})
    report = {'contract': CONTRACT, 'source_manifest_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'image_count': len(records), 'matched_foreground_color': [matched_present, expected_present],
        'rejected_no_foreground': [rejected_absent, absent], 'group_summaries': summaries,
        'claim_scope': 'one-session exploratory match to visual groups; no independent precision or control acceptance',
        'pose_available': False, 'hardware_io': False, 'records': records}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    analyze(args.manifest, args.output)


if __name__ == '__main__':
    main()
