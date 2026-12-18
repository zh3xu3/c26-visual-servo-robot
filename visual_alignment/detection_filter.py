"""Recorded/live RGB color evidence for neural cube boxes; never grasp acceptance."""
import math

import cv2
import numpy as np

from .color_baseline import CONTRACT


MIN_COMPONENT_PIXELS = 50
MIN_COMPONENT_FRACTION = .02
MIN_COMPONENT_EXTENT = 8


def filter_detections(rgb, detections):
    if not isinstance(rgb, np.ndarray) or rgb.shape != (240,320,3) or rgb.dtype != np.uint8:
        raise ValueError('expected 320x240 uint8 RGB image')
    if not isinstance(detections, list):
        raise ValueError('detection list required')
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    accepted, rejected = [], []
    for detection in detections:
        if not isinstance(detection, dict) or detection.get('color') not in ('red','blue'):
            raise ValueError('explicit red/blue detection required')
        box = detection.get('box_xywh')
        if (not isinstance(box,list) or len(box)!=4 or
            any(type(v) not in (int,float) or not math.isfinite(v) for v in box)):
            raise ValueError('finite box required')
        x,y,w,h = box
        if not (0<=x<x+w<=320 and 0<=y<y+h<=240):
            raise ValueError('box outside image')
        roi = hsv[math.floor(y):math.ceil(y+h), math.floor(x):math.ceil(x+w)]
        mask = np.zeros(roi.shape[:2],dtype=np.uint8)
        for lo,hi in CONTRACT[detection['color']+'_hue']:
            mask |= cv2.inRange(roi,(lo,CONTRACT['minimum_saturation'],CONTRACT['minimum_value']),
                               (hi,255,255))
        _,_,stats,_ = cv2.connectedComponentsWithStats(mask,8)
        qualifying = [s for s in stats[1:] if s[cv2.CC_STAT_WIDTH]>=MIN_COMPONENT_EXTENT
                      and s[cv2.CC_STAT_HEIGHT]>=MIN_COMPONENT_EXTENT]
        pixels = max((int(s[cv2.CC_STAT_AREA]) for s in qualifying),default=0)
        fraction = pixels / mask.size
        supported = pixels>=MIN_COMPONENT_PIXELS and fraction>=MIN_COMPONENT_FRACTION
        row = dict(detection,color_support={'component_pixels':pixels,'fraction':fraction},
                   reason='color_supported' if supported else 'insufficient_color_support')
        (accepted if supported else rejected).append(row)
    return {'accepted':accepted,'rejected':rejected,
            'status':'color_supported_candidates' if accepted else 'unknown',
            'grasp_ready':None,'pose_available':False,'hardware_io':False}
