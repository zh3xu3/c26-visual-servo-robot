"""Session-split keypoint training and bounded synthetic CPU engineering check."""
import argparse
from dataclasses import dataclass
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch

from .annotations import IMAGE_HEIGHT, IMAGE_WIDTH, KeypointAnnotation, load_annotations, split_by_session
from .keypoints import CuboidKeypointNet, build_targets, keypoint_loss, load_checkpoint, save_checkpoint


_MODEL_CONFIG = {
    'name': 'CuboidKeypointNet',
    'format': 'visual-alignment-keypoints-v1',
    'rgb_shape': [3, IMAGE_HEIGHT, IMAGE_WIDTH],
    'keypoint_count': 8,
    'coordinate_space': 'normalized_xy',
    'output_heads': ['xy', 'visibility', 'presence'],
}


@dataclass(frozen=True)
class TrainingCorpus:
    root: Path
    splits: dict
    session_splits: dict
    data_kind: str
    provenance: dict
    source_sha256: str
    split_sha256: str
    provenance_sha256: str
    annotation_count: int


def _sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _model_state_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().to('cpu').contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(value.dtype).encode('ascii'))
        digest.update(json.dumps(list(value.shape)).encode('ascii'))
        digest.update(value.numpy().tobytes(order='C'))
    return digest.hexdigest()


def _parse_provenance(payload, *, session_ids, record_count):
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError('valid explicit data provenance JSON required') from None
    if not isinstance(document, dict):
        raise ValueError('data provenance must be a JSON object')
    data_kind = document.get('data_kind')
    if data_kind == 'synthetic_engineering_fixture':
        required = {'data_kind', 'record_count', 'session_ids', 'generator', 'seed'}
        if set(document) != required:
            raise ValueError('synthetic provenance fields are incomplete')
        if (type(document['record_count']) is not int
                or document['record_count'] != record_count
                or document['session_ids'] != sorted(session_ids)
                or not isinstance(document['generator'], str)
                or not document['generator'].strip()
                or type(document['seed']) is not int):
            raise ValueError('synthetic provenance does not match the source manifest')
    elif data_kind == 'real_target_capture':
        required = {
            'data_kind', 'record_count', 'session_ids', 'capture_date', 'operator_id',
            'camera_config_sha256', 'target_profile_sha256', 'manual_reviewed',
        }
        if set(document) != required:
            raise ValueError('real-capture provenance fields are incomplete')
        try:
            date.fromisoformat(document['capture_date'])
        except (TypeError, ValueError):
            raise ValueError('real-capture provenance needs an ISO capture_date') from None
        hashes = (document['camera_config_sha256'], document['target_profile_sha256'])
        if (type(document['record_count']) is not int
                or document['record_count'] != record_count
                or document['session_ids'] != sorted(session_ids)
                or not isinstance(document['operator_id'], str)
                or not document['operator_id'].strip()
                or not all(isinstance(value, str) and len(value) == 64
                           and all(char in '0123456789abcdef'
                                   for char in value.lower()) for value in hashes)
                or document['manual_reviewed'] is not True):
            raise ValueError('real-capture provenance does not attest the complete reviewed source')
    else:
        raise ValueError('data provenance kind must be explicit and supported')
    return document


def load_training_corpus(manifest_path, session_splits_path, provenance_path):
    """Load checked annotations, whole-session splits, and declared source kind."""
    try:
        split_path = Path(session_splits_path).resolve(strict=True)
        split_payload = split_path.read_bytes()
        split_document = json.loads(split_payload)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        raise ValueError('explicit JSON whole-session split file required') from None
    if not isinstance(split_document, dict) or set(split_document) != {'session_splits'}:
        raise ValueError('split file must contain exactly session_splits')
    session_splits = split_document['session_splits']
    try:
        provenance_file = Path(provenance_path).resolve(strict=True)
        provenance_payload = provenance_file.read_bytes()
    except (OSError, TypeError, ValueError):
        raise ValueError('explicit data provenance file required') from None
    try:
        manifest = Path(manifest_path).resolve(strict=True)
        records = load_annotations(manifest)
        splits = split_by_session(records, session_splits)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f'invalid audited training corpus or session split: {exc}') from None
    if any(not splits[name] for name in ('train', 'validation', 'test')):
        raise ValueError('every whole-session split must contain at least one annotation')
    data_kind = _parse_provenance(
        provenance_payload,
        session_ids={record.session_id for record in records},
        record_count=len(records),
    )['data_kind']
    provenance = json.loads(provenance_payload)

    digest = hashlib.sha256()
    digest.update(manifest.read_bytes())
    digest.update(split_payload)
    digest.update(provenance_payload)
    for record in records:
        digest.update(record.session_id.encode('utf-8'))
        digest.update(str(record.frame_id).encode('ascii'))
        digest.update(record.image.encode('utf-8'))
        image_path = manifest.parent.joinpath(*record.image.split('/'))
        digest.update(image_path.read_bytes())
    return TrainingCorpus(
        manifest.parent, splits, dict(session_splits), data_kind, provenance,
        digest.hexdigest(), _sha256_bytes(split_payload),
        _sha256_bytes(provenance_payload), len(records))


def _image_tensor(root, records):
    images = []
    for record in records:
        path = root.joinpath(*record.image.split('/'))
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
            raise ValueError('training image changed or failed to decode after audit')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        images.append(rgb)
    array = np.stack(images).copy()
    return torch.from_numpy(array).permute(0, 3, 1, 2).to(torch.float32).div_(255.0)


def train_step(model, optimizer, rgb_batch, annotations):
    if not isinstance(rgb_batch, torch.Tensor) or rgb_batch.ndim != 4:
        raise ValueError('normalized RGB batch tensor required')
    if rgb_batch.shape[0] != len(tuple(annotations)):
        raise ValueError('RGB and annotation batch counts disagree')
    targets = build_targets(annotations)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    outputs = model(rgb_batch)
    loss = keypoint_loss(outputs, targets)
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite keypoint training loss')
    loss.backward()
    squared_norm = 0.0
    gradient_tensors = 0
    nonzero_gradient_tensors = 0
    gradients_finite = True
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        gradient_tensors += 1
        if not torch.isfinite(parameter.grad).all():
            gradients_finite = False
            break
        squared_norm += float(parameter.grad.detach().pow(2).sum().item())
        if torch.any(parameter.grad != 0):
            nonzero_gradient_tensors += 1
    gradient_norm = math.sqrt(squared_norm)
    if not gradients_finite or not math.isfinite(gradient_norm):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError('nonfinite keypoint gradient')
    optimizer.step()
    return {
        'loss': float(loss.detach().item()),
        'gradient_norm': gradient_norm,
        'gradient_tensors': gradient_tensors,
        'nonzero_gradient_tensors': nonzero_gradient_tensors,
        'gradient_finite': gradients_finite,
    }


def _evaluate_loss(model, root, records):
    model.eval()
    losses = []
    with torch.no_grad():
        for start in range(0, len(records), 8):
            batch_records = records[start:start + 8]
            output = model(_image_tensor(root, batch_records))
            loss = keypoint_loss(output, build_targets(batch_records))
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite evaluation loss')
            losses.append((float(loss.item()), len(batch_records)))
    return sum(value * count for value, count in losses) / sum(
        count for _, count in losses)


def train_from_manifest(manifest_path, session_splits_path, output_dir, *,
                        provenance_path, seed=20261009, epochs=10, batch_size=8,
                        max_seconds=2700):
    if (type(seed) is not int or type(epochs) is not int or not 1 <= epochs <= 1000
            or type(batch_size) is not int or not 1 <= batch_size <= 128
            or not math.isfinite(float(max_seconds)) or not 1 <= max_seconds <= 2700):
        raise ValueError('bounded seed, epoch, batch, and time settings required')
    corpus = load_training_corpus(manifest_path, session_splits_path, provenance_path)
    destination = Path(output_dir)
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise ValueError('output directory must be unique and empty') from None
    torch.manual_seed(seed)
    random.seed(seed)
    model = CuboidKeypointNet().cpu()
    initial_sha = _model_state_sha256(model)
    config_sha = _sha256_bytes(json.dumps(_MODEL_CONFIG, sort_keys=True).encode('utf-8'))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_records = corpus.splits['train']
    if not any(record.status == 'present' and any(record.visible)
               for record in train_records):
        raise ValueError('training split needs at least one visible present target')

    started = time.monotonic()
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    epoch_rows = []
    max_gradient_norm = 0.0
    nonzero_gradient = False
    gradients_finite = True
    try:
        generator = torch.Generator().manual_seed(seed)
        for epoch in range(epochs):
            order = torch.randperm(len(train_records), generator=generator).tolist()
            step_rows = []
            for start in range(0, len(order), batch_size):
                if time.monotonic() - started > max_seconds:
                    raise TimeoutError('bounded keypoint training budget reached')
                batch_records = tuple(train_records[index]
                                      for index in order[start:start + batch_size])
                metrics = train_step(model, optimizer,
                                     _image_tensor(corpus.root, batch_records), batch_records)
                step_rows.append(metrics)
                max_gradient_norm = max(max_gradient_norm, metrics['gradient_norm'])
                nonzero_gradient = (nonzero_gradient
                                    or metrics['nonzero_gradient_tensors'] > 0)
                gradients_finite = gradients_finite and metrics['gradient_finite']
            epoch_rows.append({
                'epoch': epoch + 1,
                'train_loss': sum(row['loss'] for row in step_rows) / len(step_rows),
                'validation_loss': _evaluate_loss(
                    model, corpus.root, corpus.splits['validation']),
                'step_count': len(step_rows),
            })
    finally:
        torch.set_num_threads(old_threads)

    metadata = {
        'data_kind': corpus.data_kind,
        'source_sha256': corpus.source_sha256,
        'split_sha256': corpus.split_sha256,
        'provenance_sha256': corpus.provenance_sha256,
        'capture_count_attestation': (
            'operator_declared_not_independently_verified'
            if corpus.data_kind == 'real_target_capture' else 'synthetic_generator_declared'),
        'config_sha256': config_sha,
        'initialization_sha256': initial_sha,
        'seed': seed,
        'annotation_count': corpus.annotation_count,
        'session_splits': corpus.session_splits,
        'gradient_finite': gradients_finite,
        'gradient_nonzero': nonzero_gradient,
        'max_gradient_norm': max_gradient_norm,
    }
    checkpoint_path = destination / 'keypoints.pt'
    checkpoint_sha = save_checkpoint(model, checkpoint_path, metadata=metadata)
    reloaded, _ = load_checkpoint(checkpoint_path, expected_sha256=checkpoint_sha)
    probe = torch.zeros((1, 3, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=torch.float32)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        original_output = model(probe)
        restored_output = reloaded(probe)
    reload_exact = all(torch.equal(original_output[key], restored_output[key])
                       for key in original_output)
    report = {
        **metadata,
        'data_kind': corpus.data_kind,
        'real_capture_count': (
            corpus.annotation_count if corpus.data_kind == 'real_target_capture' else 0),
        'annotation_count': corpus.annotation_count,
        'split_counts': {name: len(rows) for name, rows in corpus.splits.items()},
        'test_split_used_for_optimization': False,
        'epoch_metrics': epoch_rows,
        'checkpoint_path': str(checkpoint_path.resolve()),
        'checkpoint_sha256': checkpoint_sha,
        'checkpoint_reload_exact': reload_exact,
        'elapsed_seconds': time.monotonic() - started,
        'model_weights_finite': all(
            bool(torch.isfinite(value).all()) for value in model.state_dict().values()),
    }
    _write_report_exclusive(destination / 'report.json', report)
    return report


def _synthetic_fixture(seed):
    del seed  # Geometry and source digest are intentionally fixed for exact replay.
    colors = (
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255),
    )
    points_base = (
        (0, 0), (64, 0), (64, 52), (0, 52),
        (20, -16), (84, -16), (84, 36), (20, 36),
    )
    images = []
    annotations = []
    source = hashlib.sha256()
    for index in range(8):
        x_shift = 92 + (index % 4) * 15
        y_shift = 80 + (index // 4) * 30
        pixels = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
        points = []
        for point_index, ((dx, dy), color) in enumerate(zip(points_base, colors)):
            x, y = x_shift + dx, y_shift + dy
            points.append((float(x), float(y)))
            pixels[y - 4:y + 5, x - 4:x + 5] = color
            source.update(bytes((point_index, x & 0xff, y & 0xff)))
        images.append(pixels)
        record = KeypointAnnotation(
            f'synthetic-present-{index // 4}', index, float(index + 1),
            f'frames/synthetic-{index}.png', 'present', tuple(points), (True,) * 8)
        annotations.append(record)
        source.update(pixels.tobytes(order='C'))
    for status, session in (('absent', 'synthetic-absent'),
                            ('ambiguous', 'synthetic-ambiguous')):
        blank = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
        images.append(blank)
        annotations.append(KeypointAnnotation(
            session, 1, 1.0, f'frames/{status}.png', status,
            (None,) * 8, (False,) * 8))
        source.update(blank.tobytes(order='C'))
        source.update(status.encode('ascii'))
    return torch.from_numpy(np.stack(images).copy()).permute(0, 3, 1, 2).float().div_(255.0), tuple(
        annotations), source.hexdigest()


def _write_report_exclusive(path, report):
    payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n'
    with Path(path).open('x', encoding='utf-8') as output:
        output.write(payload)


def run_synthetic_engineering_check(output_dir, *, seed=20261009,
                                    max_seconds=600, steps=80):
    if (type(seed) is not int or type(steps) is not int or not 1 <= steps <= 2000
            or not math.isfinite(float(max_seconds)) or not 1 <= max_seconds <= 600):
        raise ValueError('synthetic CPU check must stay within the ten-minute bound')
    destination = Path(output_dir)
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise ValueError('synthetic output directory must be unique') from None

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    try:
        rgb, records, source_sha = _synthetic_fixture(seed)
        model = CuboidKeypointNet().cpu()
        initial_sha = _model_state_sha256(model)
        config_sha = _sha256_bytes(json.dumps(_MODEL_CONFIG, sort_keys=True).encode('utf-8'))
        targets = build_targets(records)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        model.eval()
        with torch.no_grad():
            initial_loss = float(keypoint_loss(model(rgb), targets).item())
        started = time.monotonic()
        gradient_finite = True
        gradient_nonzero = False
        max_gradient_norm = 0.0
        steps_completed = 0
        for _ in range(steps):
            if time.monotonic() - started > max_seconds:
                raise TimeoutError('synthetic keypoint CPU engineering-check budget reached')
            metrics = train_step(model, optimizer, rgb, records)
            steps_completed += 1
            gradient_finite = gradient_finite and metrics['gradient_finite']
            gradient_nonzero = (gradient_nonzero
                                or metrics['nonzero_gradient_tensors'] > 0)
            max_gradient_norm = max(max_gradient_norm, metrics['gradient_norm'])
        model.eval()
        with torch.no_grad():
            final_output = model(rgb)
            final_loss = float(keypoint_loss(final_output, targets).item())
        weights_finite = all(
            bool(torch.isfinite(value).all()) for value in model.state_dict().values())
        metadata = {
            'data_kind': 'synthetic_engineering_fixture',
            'fixture_scope': 'color-coded projected corner markers; no camera or robot data',
            'source_sha256': source_sha,
            'config_sha256': config_sha,
            'initialization_sha256': initial_sha,
            'seed': seed,
            'sample_count': len(records),
            'present_count': sum(record.status == 'present' for record in records),
            'absent_count': sum(record.status == 'absent' for record in records),
            'ambiguous_count': sum(record.status == 'ambiguous' for record in records),
            'gradient_finite': gradient_finite,
            'gradient_nonzero': gradient_nonzero,
            'max_gradient_norm': max_gradient_norm,
            'final_train_loss': final_loss,
        }
        checkpoint = destination / 'keypoints.pt'
        checkpoint_sha = save_checkpoint(model, checkpoint, metadata=metadata)
        restored, _ = load_checkpoint(checkpoint, expected_sha256=checkpoint_sha)
        restored.eval()
        with torch.no_grad():
            restored_output = restored(rgb)
        reload_exact = all(torch.equal(final_output[key], restored_output[key])
                           for key in final_output)
        report = {
            **metadata,
            'real_capture_count': 0,
            'steps_requested': steps,
            'steps_completed': steps_completed,
            'initial_train_loss': initial_loss,
            'loss_decreased': final_loss < initial_loss,
            'learnability_probe_passed': final_loss < initial_loss,
            'gradient_finite': gradient_finite,
            'gradient_nonzero': gradient_nonzero,
            'model_weights_finite': weights_finite,
            'checkpoint_path': str(checkpoint.resolve()),
            'checkpoint_sha256': checkpoint_sha,
            'checkpoint_reload_exact': reload_exact,
            'elapsed_seconds': time.monotonic() - started,
            'claim_scope': 'synthetic engineering smoke only; not real-image accuracy or deployment evidence',
            'output_dir': str(destination.resolve()),
        }
        if not (gradient_finite and gradient_nonzero and weights_finite and reload_exact):
            raise RuntimeError('synthetic keypoint engineering checks did not pass')
        _write_report_exclusive(destination / 'report.json', report)
        return report
    finally:
        torch.set_num_threads(old_threads)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train RGB-only cuboid keypoints from audited annotations')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--session-splits', required=True)
    parser.add_argument('--provenance', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=20261009)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-seconds', type=float, default=2700)
    args = parser.parse_args(argv)
    result = train_from_manifest(
        args.manifest, args.session_splits, args.output, seed=args.seed,
        provenance_path=args.provenance, epochs=args.epochs, batch_size=args.batch_size,
        max_seconds=args.max_seconds)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
