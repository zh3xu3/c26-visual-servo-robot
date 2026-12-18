"""Dataset preparation, fine-tuning, ONNX export, and holdout evaluation for search640.

Usage:
  python -B -m visual_servo_nav.train_search_640 prepare --raw <dir> --output <dir>
  python -B -m visual_servo_nav.train_search_640 train --dataset <dir> --base-weights <pt> --output <dir>
  python -B -m visual_servo_nav.train_search_640 evaluate --dataset <dir> --runtime <json> --output <json>
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import cv2
import numpy as np

from visual_alignment.onnx_detection import box_iou
from .detectors import OnnxSearchDetector, SEARCH_H, SEARCH_HSV_DEFAULTS, SEARCH_SCHEMA, SEARCH_W

CLASS_TO_ID = {'red': 0, 'blue': 1}
VALID_SPLITS = ('train', 'val', 'holdout')


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_dataset(raw_dir, output_dir):
    """Convert raw 640x480 images + labels.csv into split-isolated YOLO dataset."""
    raw_root = Path(raw_dir).resolve(strict=True)
    out_root = Path(output_dir).resolve()
    if out_root.exists():
        raise FileExistsError(out_root)

    csv_path = raw_root / 'labels.csv'
    if not csv_path.is_file():
        raise ValueError(f'missing labels.csv under {raw_root}')

    by_file = {}
    with csv_path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'file', 'color', 'x', 'y', 'w', 'h', 'split'}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f'labels.csv must include columns: {sorted(required)}')
        for row in reader:
            fname = (row['file'] or '').strip()
            split = (row['split'] or '').strip()
            color = (row['color'] or '').strip().lower()
            if not fname or split not in VALID_SPLITS:
                raise ValueError(f'invalid file or split in row: {row}')
            if fname in by_file and by_file[fname]['split'] != split:
                raise ValueError(f'file {fname} assigned to multiple splits')
            entry = by_file.setdefault(fname, {'split': split, 'boxes': []})
            if color == 'none':
                if entry['boxes']:
                    raise ValueError(f'{fname} mixes none and box labels')
                continue
            if color not in CLASS_TO_ID:
                raise ValueError(f'unsupported color {color!r} in {fname}')
            vals = [float(row[k]) for k in ('x', 'y', 'w', 'h')]
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f'non-finite box in {fname}')
            x, y, w, h = vals
            if not (0.0 <= x < x + w <= SEARCH_W and 0.0 <= y < y + h <= SEARCH_H):
                raise ValueError(f'box outside 640x480 in {fname}: {vals}')
            entry['boxes'].append({'color': color, 'box_xywh': [x, y, w, h]})

    if not by_file:
        raise ValueError('labels.csv contains no entries')

    hash_to_split = {}
    validated = []
    for fname, info in sorted(by_file.items()):
        img_path = (raw_root / fname).resolve()
        if not img_path.is_relative_to(raw_root) or not img_path.is_file():
            raise ValueError(f'missing or unsafe image path: {fname}')
        digest = _sha256(img_path)
        split = info['split']
        if digest in hash_to_split and hash_to_split[digest] != split:
            raise ValueError(f'identical image bytes crosses splits: {fname}')
        hash_to_split[digest] = split

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (SEARCH_H, SEARCH_W, 3):
            raise ValueError(f'expected 640x480 readable image for {fname}')
        validated.append((fname, img_path, digest, split, info['boxes']))

    counts = {s: sum(1 for v in validated if v[3] == s) for s in VALID_SPLITS}
    if counts['train'] == 0 or counts['val'] == 0:
        raise ValueError('both train and val splits must be non-empty')

    for split in VALID_SPLITS:
        (out_root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (out_root / 'labels' / split).mkdir(parents=True, exist_ok=True)

    records = []
    for fname, img_path, digest, split, boxes in validated:
        stem = Path(fname).stem
        dst_img = out_root / 'images' / split / Path(fname).name
        dst_lbl = out_root / 'labels' / split / f'{stem}.txt'
        shutil.copyfile(img_path, dst_img)
        lines = []
        for item in boxes:
            x, y, w, h = item['box_xywh']
            cid = CLASS_TO_ID[item['color']]
            lines.append(f'{cid} {(x + w / 2.0) / SEARCH_W:.8f} {(y + h / 2.0) / SEARCH_H:.8f} '
                         f'{w / SEARCH_W:.8f} {h / SEARCH_H:.8f}')
        dst_lbl.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
        records.append({
            'file': Path(fname).name,
            'split': split,
            'sha256': digest,
            'boxes': boxes,
        })

    dataset_yaml = (
        f"path: {out_root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: red_cube\n"
        f"  1: blue_cube\n"
    )
    (out_root / 'dataset.yaml').write_text(dataset_yaml, encoding='utf-8')

    provenance = {
        'schema': 'c26-search640-dataset-v1',
        'resolution': [SEARCH_W, SEARCH_H],
        'counts': counts,
        'records': records,
    }
    (out_root / 'provenance.json').write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    return provenance


def evaluate_holdout(prepared_dir, detector, *, iou_thresh=0.5):
    """Evaluate a search detector on the isolated holdout split."""
    root = Path(prepared_dir).resolve(strict=True)
    prov = json.loads((root / 'provenance.json').read_text(encoding='utf-8'))
    holdout_rows = [r for r in prov['records'] if r['split'] == 'holdout']
    if not holdout_rows:
        raise ValueError('prepared dataset contains no holdout records')

    tp = fp = fn = 0
    empty_frames = empty_fp = 0
    center_errors = []

    for row in holdout_rows:
        img_path = root / 'images' / 'holdout' / row['file']
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f'failed to read holdout image: {img_path}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = detector.infer(rgb)
        preds = res.get('accepted', [])
        gts = row['boxes']

        if not gts:
            empty_frames += 1
            if preds:
                empty_fp += len(preds)
                fp += len(preds)
            continue

        matched_gt = set()
        for pred in preds:
            pbox = pred.get('raw_box_xywh', pred['box_xywh'])
            best_i, best_iou = None, 0.0
            for idx, gt in enumerate(gts):
                if idx in matched_gt or gt['color'] != pred['color']:
                    continue
                score = box_iou(pbox, gt['box_xywh'])
                if score >= iou_thresh and score > best_iou:
                    best_i, best_iou = idx, score
            if best_i is not None:
                matched_gt.add(best_i)
                tp += 1
                gx, gy, gw, gh = gts[best_i]['box_xywh']
                px, py, pw, ph = pbox
                center_errors.append(math.hypot((px + pw / 2.0) - (gx + gw / 2.0),
                                                (py + ph / 2.0) - (gy + gh / 2.0)))
            else:
                fp += 1
        fn += len(gts) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        'holdout_images': len(holdout_rows),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'precision': precision,
        'recall': recall,
        'empty_frames': empty_frames,
        'empty_frame_false_positives': empty_fp,
        'median_center_error_px': float(np.median(center_errors)) if center_errors else None,
        'iou_thresh': iou_thresh,
    }


def train_and_export(dataset_dir, base_weights, output_dir, *,
                     epochs=60, batch=16, device='0', rotation_degrees=180,
                     confidence=0.25, nms_iou=0.7, workers=None):
    """Fine-tune YOLO at imgsz=640 and emit verified ONNX + runtime_search_640.json."""
    import os
    from ultralytics import YOLO

    dataset_root = Path(dataset_dir).resolve(strict=True)
    out_root = Path(output_dir).resolve()
    if out_root.exists():
        raise FileExistsError(out_root)
    out_root.mkdir(parents=True, exist_ok=False)

    if workers is None:
        workers = 0 if os.name == 'nt' else 4

    model = YOLO(str(Path(base_weights).resolve(strict=True)))
    model.train(
        data=str(dataset_root / 'dataset.yaml'),
        imgsz=640,
        epochs=epochs,
        batch=batch,
        device=device,
        workers=workers,
        project=str(out_root),
        name='run',
        exist_ok=False,
    )
    best_pt = out_root / 'run' / 'weights' / 'best.pt'
    exported = Path(YOLO(str(best_pt)).export(
        format='onnx', imgsz=640, opset=12, simplify=False, dynamic=False))
    final_onnx = out_root / 'model_search_640.onnx'
    shutil.copyfile(exported, final_onnx)
    digest = _sha256(final_onnx)

    runtime = {
        'schema': SEARCH_SCHEMA,
        'model': final_onnx.name,
        'model_sha256': digest,
        'classes': ['red', 'blue'],
        'rotation_degrees': rotation_degrees,
        'motion_enabled': False,
        'confidence': confidence,
        'nms_iou': nms_iou,
        'hsv_filter': dict(SEARCH_HSV_DEFAULTS),
    }
    runtime_path = out_root / 'runtime_search_640.json'
    runtime_path.write_text(json.dumps(runtime, indent=2), encoding='utf-8')

    # Verify exported ONNX shapes and contract immediately via OnnxSearchDetector.
    detector = OnnxSearchDetector.from_config(runtime_path)
    smoke = detector.infer(np.zeros((SEARCH_H, SEARCH_W, 3), dtype=np.uint8))
    return {
        'onnx': str(final_onnx),
        'model_sha256': digest,
        'runtime_config': str(runtime_path),
        'smoke_latency_ms': smoke['latency_ms'],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_prep = sub.add_parser('prepare')
    p_prep.add_argument('--raw', required=True)
    p_prep.add_argument('--output', required=True)

    p_train = sub.add_parser('train')
    p_train.add_argument('--dataset', required=True)
    p_train.add_argument('--base-weights', required=True)
    p_train.add_argument('--output', required=True)
    p_train.add_argument('--epochs', type=int, default=60)
    p_train.add_argument('--batch', type=int, default=16)
    p_train.add_argument('--device', default='0')
    p_train.add_argument('--rotation-degrees', type=int, choices=(0, 180), default=180)

    p_eval = sub.add_parser('evaluate')
    p_eval.add_argument('--dataset', required=True)
    p_eval.add_argument('--runtime', required=True)
    p_eval.add_argument('--output', required=True)
    p_eval.add_argument('--iou-thresh', type=float, default=0.5)

    args = parser.parse_args(argv)
    if args.cmd == 'prepare':
        res = prepare_dataset(args.raw, args.output)
        print(json.dumps({k: v for k, v in res.items() if k != 'records'}, ensure_ascii=False))
    elif args.cmd == 'train':
        res = train_and_export(
            args.dataset, args.base_weights, args.output,
            epochs=args.epochs, batch=args.batch, device=args.device,
            rotation_degrees=args.rotation_degrees,
        )
        print(json.dumps(res, ensure_ascii=False))
    else:
        detector = OnnxSearchDetector.from_config(args.runtime)
        metrics = evaluate_holdout(args.dataset, detector, iou_thresh=args.iou_thresh)
        Path(args.output).write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        print(json.dumps(metrics, ensure_ascii=False))


if __name__ == '__main__':
    main()
