"""Training & holdout evaluation pipeline tests for the 640x480 far-range search detector."""
import csv
import importlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


def api():
    return importlib.import_module('visual_servo_nav.train_search_640')


def _save_img(path, seed, w=640, h=480):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _make_raw_dataset(root, *, dup_across_split=False):
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        ('train_red.jpg', 'red', '200', '120', '30', '30', 'train', 'far red'),
        ('train_empty.jpg', 'none', '', '', '', '', 'train', 'negative'),
        ('val_blue.jpg', 'blue', '320', '140', '24', '24', 'val', 'mid blue'),
        ('holdout_red.jpg', 'red', '100', '100', '20', '20', 'holdout', 'holdout'),
        ('holdout_empty.jpg', 'none', '', '', '', '', 'holdout', 'empty holdout'),
    ]
    for i, row in enumerate(rows):
        seed = 0 if (dup_across_split and row[0] in ('train_red.jpg', 'holdout_red.jpg')) else i + 1
        _save_img(root / row[0], seed)
    with (root / 'labels.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['file', 'color', 'x', 'y', 'w', 'h', 'split', 'note'])
        writer.writerows(rows)


def test_prepare_builds_yolo_splits_with_empty_negatives(tmp_path):
    raw = tmp_path / 'raw'
    out = tmp_path / 'prepared'
    _make_raw_dataset(raw)

    report = api().prepare_dataset(raw, out)
    assert report['counts'] == {'train': 2, 'val': 1, 'holdout': 2}
    assert (out / 'dataset.yaml').exists()
    assert (out / 'labels' / 'train' / 'train_empty.txt').read_text(encoding='utf-8') == ''
    label_line = (out / 'labels' / 'train' / 'train_red.txt').read_text(encoding='utf-8').strip()
    parts = label_line.split()
    assert parts[0] == '0'
    assert float(parts[1]) == pytest.approx((200 + 15) / 640.0)
    assert float(parts[2]) == pytest.approx((120 + 15) / 480.0)


def test_prepare_rejects_duplicate_image_bytes_across_splits(tmp_path):
    raw = tmp_path / 'raw'
    _make_raw_dataset(raw, dup_across_split=True)
    with pytest.raises(ValueError, match='crosses splits'):
        api().prepare_dataset(raw, tmp_path / 'prepared')


def test_evaluate_holdout_computes_precision_recall_and_empty_frame_fp(tmp_path):
    raw = tmp_path / 'raw'
    prepared = tmp_path / 'prepared'
    _make_raw_dataset(raw)
    api().prepare_dataset(raw, prepared)

    class StubDetector:
        def infer(self, rgb):
            # Return one exact red box for every image -> 1 TP on holdout_red, 1 FP on holdout_empty
            return {
                'accepted': [{'color': 'red', 'raw_box_xywh': [100.0, 100.0, 20.0, 20.0], 'box_xywh': [50.0, 50.0, 10.0, 10.0], 'confidence': 0.9}],
                'rejected': [],
            }

    metrics = api().evaluate_holdout(prepared, StubDetector(), iou_thresh=0.5)
    assert metrics['tp'] == 1
    assert metrics['fp'] == 1
    assert metrics['fn'] == 0
    assert metrics['empty_frames'] == 1
    assert metrics['empty_frame_false_positives'] == 1
    assert metrics['recall'] == pytest.approx(1.0)
    assert metrics['precision'] == pytest.approx(0.5)
