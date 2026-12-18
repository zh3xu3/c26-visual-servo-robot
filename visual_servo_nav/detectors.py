"""Dual-resolution cube detectors: 640x480 search detector + mode-aware HSV filter.

Keeps the frozen 320x240 grasp detector (``visual_alignment.onnx_detection``)
completely untouched while adding a dedicated 640x480 far-range search detector
whose outputs are projected onto canonical 320x240 servo coordinates.
"""
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from visual_alignment.color_baseline import CONTRACT
from visual_alignment.onnx_detection import box_iou

SEARCH_SCHEMA = 'c26-cube-onnx-search640-v1'
SEARCH_W, SEARCH_H = 640, 480
SEARCH_PAD_Y = 80  # (640 - 480) // 2

# Search mode relaxes minimum pixel area so small far-range cubes (~6-10 px)
# are not rejected before the chassis approaches them.
SEARCH_HSV_DEFAULTS = {
    'min_component_pixels': 20,
    'min_component_fraction': 0.015,
    'min_component_extent': 5,
}
GRASP_HSV_DEFAULTS = {
    'min_component_pixels': 50,
    'min_component_fraction': 0.02,
    'min_component_extent': 8,
}


def preprocess_640(rgb):
    """Letterbox a 640x480 uint8 RGB frame into a (1, 3, 640, 640) float32 tensor."""
    if not isinstance(rgb, np.ndarray) or rgb.shape != (SEARCH_H, SEARCH_W, 3) or rgb.dtype != np.uint8:
        raise ValueError('expected 640x480 uint8 RGB image')
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[SEARCH_PAD_Y:SEARCH_PAD_Y + SEARCH_H] = rgb
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def decode_640(output, confidence=0.25, nms_iou=0.7):
    """Decode a (1, 6, 8400) YOLO ONNX output back to 640x480 box_xywh coordinates."""
    if not 0 < confidence < 1 or not 0 < nms_iou < 1:
        raise ValueError('valid confidence/NMS thresholds required')
    if (not isinstance(output, np.ndarray) or output.shape != (1, 6, 8400)
            or not np.isfinite(output).all()):
        raise ValueError('finite 1x6x8400 model output required')
    values = output[0].T
    if np.any(values[:, 4:] < 0) or np.any(values[:, 4:] > 1):
        raise ValueError('class probabilities outside [0,1]')
    classes = values[:, 4:].argmax(axis=1)
    scores = values[np.arange(len(values)), classes + 4]
    order = np.argsort(-scores, kind='stable')
    kept = []
    for index in order:
        if scores[index] < confidence:
            break
        cx, cy, w, h = map(float, values[index, :4])
        if w <= 0 or h <= 0:
            continue
        x1 = max(0.0, min(float(SEARCH_W), cx - w / 2.0))
        x2 = max(0.0, min(float(SEARCH_W), cx + w / 2.0))
        y1 = max(0.0, min(float(SEARCH_H), cy - h / 2.0 - SEARCH_PAD_Y))
        y2 = max(0.0, min(float(SEARCH_H), cy + h / 2.0 - SEARCH_PAD_Y))
        if x2 <= x1 or y2 <= y1:
            continue
        color = 'red' if classes[index] == 0 else 'blue'
        box = [x1, y1, x2 - x1, y2 - y1]
        if any(r['color'] == color and box_iou(box, r['box_xywh']) > nms_iou for r in kept):
            continue
        kept.append({'color': color, 'box_xywh': box, 'confidence': float(scores[index])})
        if len(kept) == 300:
            break
    return kept


def filter_color_support(rgb, detections, *, min_component_pixels=20,
                         min_component_fraction=0.015, min_component_extent=5):
    """HSV connected-component color check usable at any image resolution."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError('expected HxWx3 uint8 RGB image')
    if not isinstance(detections, list):
        raise ValueError('detection list required')
    img_h, img_w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    accepted, rejected = [], []
    for detection in detections:
        if not isinstance(detection, dict) or detection.get('color') not in ('red', 'blue'):
            raise ValueError('explicit red/blue detection required')
        box = detection.get('box_xywh')
        if (not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
            raise ValueError('finite box required')
        x, y, w, h = box
        if not (0 <= x < x + w <= img_w and 0 <= y < y + h <= img_h):
            raise ValueError('box outside image')
        roi = hsv[math.floor(y):math.ceil(y + h), math.floor(x):math.ceil(x + w)]
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        for lo, hi in CONTRACT[detection['color'] + '_hue']:
            mask |= cv2.inRange(roi, (lo, CONTRACT['minimum_saturation'], CONTRACT['minimum_value']),
                                (hi, 255, 255))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        qualifying = [s for s in stats[1:]
                      if s[cv2.CC_STAT_WIDTH] >= min_component_extent
                      and s[cv2.CC_STAT_HEIGHT] >= min_component_extent]
        pixels = max((int(s[cv2.CC_STAT_AREA]) for s in qualifying), default=0)
        fraction = pixels / mask.size if mask.size else 0.0
        supported = pixels >= min_component_pixels and fraction >= min_component_fraction
        row = dict(detection,
                   color_support={'component_pixels': pixels, 'fraction': fraction},
                   reason='color_supported' if supported else 'insufficient_color_support')
        (accepted if supported else rejected).append(row)
    return {
        'accepted': accepted,
        'rejected': rejected,
        'status': 'color_supported_candidates' if accepted else 'unknown',
        'grasp_ready': None,
        'pose_available': False,
        'hardware_io': False,
    }


def scale_detections_to_canonical(result, *, src_w, src_h, dst_w=320, dst_h=240):
    """Map boxes into canonical 320x240 servo space while preserving raw_box_xywh."""
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)

    def _convert(items):
        out = []
        for item in items:
            x, y, w, h = item['box_xywh']
            scaled = dict(item)
            scaled['raw_box_xywh'] = [float(x), float(y), float(w), float(h)]
            scaled['box_xywh'] = [x * sx, y * sy, w * sx, h * sy]
            out.append(scaled)
        return out

    mapped = dict(result)
    mapped['accepted'] = _convert(result.get('accepted', []))
    mapped['rejected'] = _convert(result.get('rejected', []))
    return mapped


CANON_W, CANON_H = 320, 240


def resize_vga_to_canonical(rgb):
    """Deterministically area-resample a native 640x480 RGB frame to 320x240.

    ``INTER_AREA`` is the only accepted reduction: it averages real source pixels
    instead of inventing them the way an upscale would. A QVGA input is refused
    rather than silently treated as already canonical, so a wrong producer is
    visible instead of being mislabelled.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.shape != (SEARCH_H, SEARCH_W, 3)
            or rgb.dtype != np.uint8):
        raise ValueError('expected native 640x480 uint8 RGB image')
    return cv2.resize(rgb, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)


class FixedVgaNearDetector:
    """Run the frozen 320x240 model on an area-resampled native VGA frame.

    The frozen model's boxes are already in canonical 320x240 servo coordinates,
    so they are passed through untouched — scaling them again would shrink the
    error by half and make a misaligned grasp look aligned.
    """

    def __init__(self, frozen):
        if frozen is None or not hasattr(frozen, 'infer'):
            raise ValueError('a frozen detector with infer() is required')
        self.frozen = frozen

    def infer(self, rgb):
        canonical = resize_vga_to_canonical(rgb)
        result = self.frozen.infer(canonical)
        if not isinstance(result, dict) or not isinstance(result.get('accepted'), list):
            raise ValueError('frozen detector must return an accepted list')
        for key in ('accepted', 'rejected'):
            for item in result.get(key, []):
                x, y, w, h = item['box_xywh']
                if not (0 <= x and 0 <= y and x + w <= CANON_W and y + h <= CANON_H):
                    raise ValueError('near-stage box escapes canonical 320x240 space')
        out = dict(result)
        out.update(source_resolution=[SEARCH_W, SEARCH_H],
                   canonical_resolution=[CANON_W, CANON_H],
                   resampling='area', box_space='canonical_320x240')
        return out


class OnnxSearchDetector:

    """Dedicated CPU ONNX detector for the 640x480 high-resolution search mode."""

    def __init__(self, model, sha256, *, confidence=0.25, nms_iou=0.7,
                 rotation_degrees=180, hsv_thresholds=None):
        model = Path(model)
        if hashlib.sha256(model.read_bytes()).hexdigest() != sha256:
            raise ValueError('model SHA256 mismatch')
        if not 0 < confidence < 1 or not 0 < nms_iou < 1:
            raise ValueError('invalid detection thresholds')
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        started = time.perf_counter()
        self.session = ort.InferenceSession(str(model), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.load_ms = (time.perf_counter() - started) * 1000.0
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].shape != [1, 3, 640, 640]
                or inputs[0].type != 'tensor(float)'
                or len(outputs) != 1 or outputs[0].shape != [1, 6, 8400]):
            raise ValueError('incompatible 640x640 search ONNX model shapes/types')
        self.input_name = inputs[0].name
        self.confidence = confidence
        self.nms_iou = nms_iou
        self.rotation_degrees = rotation_degrees
        self.sha256 = sha256
        self.hsv_thresholds = dict(SEARCH_HSV_DEFAULTS)
        if hsv_thresholds:
            self.hsv_thresholds.update(hsv_thresholds)

    @classmethod
    def from_config(cls, path):
        path = Path(path).resolve()
        config = json.loads(path.read_text(encoding='utf-8'))
        if (config.get('schema') != SEARCH_SCHEMA
                or config.get('classes') != ['red', 'blue']
                or config.get('rotation_degrees') not in (0, 180)
                or config.get('motion_enabled') is not False):
            raise ValueError('explicit observation-only search640 config required')
        model = (path.parent / config['model']).resolve()
        if not model.is_relative_to(path.parent):
            raise ValueError('model path escapes config directory')
        return cls(
            model,
            config['model_sha256'],
            confidence=config['confidence'],
            nms_iou=config['nms_iou'],
            rotation_degrees=config['rotation_degrees'],
            hsv_thresholds=config.get('hsv_filter'),
        )

    def infer(self, rgb):
        started = time.perf_counter()
        output = self.session.run(None, {self.input_name: preprocess_640(rgb)})[0]
        predictions = decode_640(output, self.confidence, self.nms_iou)
        filtered = filter_color_support(rgb, predictions, **self.hsv_thresholds)
        scaled = scale_detections_to_canonical(filtered, src_w=SEARCH_W, src_h=SEARCH_H)
        scaled.update(
            raw_detections=predictions,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            model_sha256=self.sha256,
            rotation_degrees=self.rotation_degrees,
            source_resolution=[SEARCH_W, SEARCH_H],
        )
        return scaled
