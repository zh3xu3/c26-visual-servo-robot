"""Observation-only candidate: retain full view, supplement fixed magnified views."""
import math
import time

import numpy as np
import cv2
from PIL import Image

from .detection_filter import filter_detections, MIN_COMPONENT_PIXELS, MIN_COMPONENT_EXTENT
from .color_baseline import CONTRACT
from .onnx_detection import preprocess

DETECTION_MODE = 'adaptive_color_supported_crops_candidate'


def _possible_missing_colors(rgb, missing):
    if not missing:
        return set()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    possible = set()
    for color in missing:
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for low, high in CONTRACT[color + '_hue']:
            mask |= cv2.inRange(hsv, (low, CONTRACT['minimum_saturation'], CONTRACT['minimum_value']),
                               (high, 255, 255))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if any(row[cv2.CC_STAT_WIDTH] >= MIN_COMPONENT_EXTENT and
               row[cv2.CC_STAT_HEIGHT] >= MIN_COMPONENT_EXTENT and
               row[cv2.CC_STAT_AREA] >= MIN_COMPONENT_PIXELS for row in stats[1:]):
            possible.add(color)
    # Do not apply an image-wide fraction threshold: small distant cubes can
    # satisfy the ROI color filter while occupying very little of the full frame.
    return possible


def map_crop_detection(detection, crop):
    left, top, right, bottom = crop
    if (any(type(v) not in (int, float) or not math.isfinite(v) for v in crop) or
            not 0 <= left < right <= 320 or not 0 <= top < bottom <= 240):
        raise ValueError('crop must be within original frame')
    x, y, w, h = detection['box_xywh']
    if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (x,y,w,h)) or
            not 0 <= x < x + w <= 320 or not 0 <= y < y + h <= 240):
        raise ValueError('crop-view box outside frame')
    sx, sy = (right - left) / 320, (bottom - top) / 240
    return dict(detection, box_xywh=[left + x * sx, top + y * sy, w * sx, h * sy])


def _same_object(a, b):
    if a['color'] != b['color']:
        return False
    x, y, w, h = a['box_xywh']; u, v, p, q = b['box_xywh']
    intersection = max(0, min(x+w, u+p)-max(x,u)) * max(0, min(y+h, v+q)-max(y,v))
    # Cross-view partial boxes can have low IoU despite covering the same cube.
    return intersection / min(w*h, p*q) >= .5


def merge_detections(full, supplemental):
    kept = list(full)
    for item in sorted(supplemental, key=lambda item: -item['confidence']):
        if not any(_same_object(item, previous) for previous in kept):
            kept.append(item)
    return kept


class MultiViewCubeDetector:
    def __init__(self, detector):
        self.detector = detector
        self.sha256 = detector.sha256
        self.crops = ((53, 0, 267, 160), (160, 0, 320, 120))

    def infer(self, rgb):
        preprocess(rgb)  # Retain the strict orientation-independent pixel contract.
        started = time.perf_counter()
        full = self.detector.infer(rgb)
        supplemental = []
        missing = _possible_missing_colors(rgb, {'red','blue'} - {item['color'] for item in full['accepted']})
        view_count = 1
        for crop in self.crops:
            if not missing:
                break
            view = np.asarray(Image.fromarray(rgb).crop(crop).resize((320,240)))
            result = self.detector.infer(view)
            view_count += 1
            supplemental.extend(map_crop_detection(item, crop) for item in result['accepted'])
            supported = filter_detections(rgb, supplemental)
            missing -= {item['color'] for item in supported['accepted']}
        # Filter mapped supplements before merging: unsupported crop boxes cannot
        # suppress a supported candidate from another view.
        supported = filter_detections(rgb, supplemental)
        merged = merge_detections(full['accepted'], supported['accepted'])
        result = filter_detections(rgb, merged)
        result.update(raw_detections=merged, latency_ms=(time.perf_counter()-started)*1000,
                      model_sha256=self.sha256, rotation_degrees=180,
                      detection_mode=DETECTION_MODE, view_count=view_count)
        return result
