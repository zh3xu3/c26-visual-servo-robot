"""CPU recorded-image inference. ONNX path does not import PyTorch or transports."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import time

import numpy as np

from .observations import TargetEstimate
from .profile import is_sha256, load_profile, pose_solver, sha256_file
from .replay import load_recording_frames


HEADS = {'keypoints_xy_norm': (1, 8, 2), 'visibility_logits': (1, 8), 'presence_logits': (1,)}


def decode_outputs(outputs):
    """NumPy counterpart of the fixed keypoint decode contract for ARM ONNX."""
    result = {'status': 'unknown', 'reason': 'invalid_model_output', 'corners_xy': None,
              'visible': [False] * 8, 'corner_confidence': [0.0] * 8, 'presence_confidence': 0.0}
    if not isinstance(outputs, dict) or set(outputs) != set(HEADS):
        return result
    if any(not isinstance(outputs[k], np.ndarray) or outputs[k].shape != shape
           or outputs[k].dtype.kind != 'f' for k, shape in HEADS.items()):
        return result
    if any(not np.isfinite(v).all() for v in outputs.values()):
        return dict(result, reason='nonfinite_model_output')
    xy = outputs['keypoints_xy_norm'][0].astype(np.float64)
    if np.any(xy < 0) or np.any(xy >= 1):
        return dict(result, reason='out_of_range_model_output')
    with np.errstate(over='ignore'):
        confidence = 1 / (1 + np.exp(-outputs['visibility_logits'][0].astype(np.float32)))
        presence = float((1 / (1 + np.exp(-outputs['presence_logits'].astype(np.float32))))[0])
    visible = confidence >= 0.5
    result.update(visible=visible.tolist(), corner_confidence=confidence.tolist(),
                  presence_confidence=presence)
    if presence < 0.75:
        return dict(result, reason='low_presence_confidence')
    if sum(visible) < 6:
        return dict(result, reason='insufficient_visible_points')
    return dict(result, status='valid', reason='ok', corners_xy=[
        [float(p[0] * 320), float(p[1] * 240)] if seen else None
        for p, seen in zip(xy, visible)])


def load_runner(model_path, expected_sha256, backend='torch', *, external_data_sha256=None):
    path = Path(model_path).resolve(strict=True)
    if not is_sha256(expected_sha256) or sha256_file(path) != expected_sha256:
        raise ValueError('model SHA256 mismatch')
    if backend == 'torch':
        import torch
        from .keypoints import load_checkpoint
        model, metadata = load_checkpoint(path, expected_sha256=expected_sha256)
        model.eval()

        def run(tensor):
            with torch.no_grad():
                output = model(torch.from_numpy(tensor))
            return {key: value.detach().cpu().numpy() for key, value in output.items()}

        return run, metadata
    if backend != 'onnx':
        raise ValueError('backend must be torch or onnx')
    import onnx
    import onnxruntime as ort
    graph = onnx.load_model(str(path), load_external_data=False)
    expected_external = external_data_sha256 or {}
    referenced = set()
    for tensor in graph.graph.initializer:
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        attributes = {entry.key: entry.value for entry in tensor.external_data}
        name = attributes.get('location', '')
        relative = PurePosixPath(name)
        if (not name or '\\' in name or ':' in name or relative.is_absolute()
                or len(relative.parts) != 1 or relative.name in ('.', '..')):
            raise ValueError('unsafe ONNX external data location')
        weight = (path.parent / name).resolve(strict=True)
        if weight.parent != path.parent or not is_sha256(expected_external.get(name)):
            raise ValueError('ONNX external data SHA256 required: ' + name)
        if sha256_file(weight) != expected_external[name]:
            raise ValueError('ONNX external data SHA256 mismatch: ' + name)
        referenced.add(name)
    if set(expected_external) != referenced:
        raise ValueError('ONNX external data manifest does not match model')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (len(inputs) != 1 or inputs[0].type != 'tensor(float)'
            or inputs[0].shape != [1, 3, 240, 320]
            or {v.name: tuple(v.shape) for v in outputs} != HEADS
            or any(v.type != 'tensor(float)' for v in outputs)):
        raise ValueError('ONNX interface must be fixed RGB and three keypoint heads')

    def run(tensor):
        return dict(zip(HEADS, session.run(list(HEADS), {inputs[0].name: tensor})))

    return run, {'data_kind': 'unknown', 'external_data_sha256': expected_external}


def _tensor(frame):
    return np.ascontiguousarray(frame.rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def infer_recording(manifest_path, model_path, expected_sha256, profile_path, *,
                    backend='torch', output_dir=None, external_data_sha256=None):
    if output_dir is not None and Path(output_dir).exists():
        raise FileExistsError('inference output directory must be new')
    frames = tuple(load_recording_frames(manifest_path))
    if not frames or len(frames) > 3000:
        raise ValueError('recording must contain 1 to 3000 frames per bounded run')
    identities = [(f.session_id, f.frame_id) for f in frames]
    if len(set(identities)) != len(identities):
        raise ValueError('duplicate recording frame identity')
    profile = load_profile(profile_path)
    solver = pose_solver(profile)
    runner, metadata = load_runner(model_path, expected_sha256, backend,
                                    external_data_sha256=external_data_sha256)
    runner(_tensor(frames[0]))  # One untimed CPU warmup, explicitly excluded below.
    rows, timings = [], []
    source_digest = hashlib.sha256(Path(manifest_path).read_bytes())
    for frame in frames:
        started = time.perf_counter()
        prediction = decode_outputs(runner(_tensor(frame)))
        estimate = None
        if prediction['status'] == 'valid':
            corners = [p if p is not None else [0.0, 0.0] for p in prediction['corners_xy']]
            pose = solver.solve(np.array(corners), np.array(prediction['visible'], dtype=bool))
            if pose.valid:
                estimate = TargetEstimate(
                    frame.session_id, frame.frame_id, tuple(map(tuple, corners)),
                    tuple(prediction['visible']), tuple(prediction['corner_confidence']),
                    prediction['presence_confidence'], pose, True, 'ok')
            else:
                prediction.update(status='unknown', reason=pose.reason)
        timings.append((time.perf_counter() - started) * 1000)
        rows.append({'session_id': frame.session_id, 'frame_id': frame.frame_id,
                     'status': prediction['status'], 'reason': prediction['reason'],
                     'estimate': None if estimate is None else {
                         key: value for key, value in asdict(estimate).items()
                         if key not in ('session_id', 'frame_id')}})
        source_digest.update(frame.rgb.tobytes())
    report = {
        'status': 'offline_inference_complete', 'backend': backend,
        'frame_count': len(frames), 'valid_count': sum(r['status'] == 'valid' for r in rows),
        'reasons': dict(Counter(r['reason'] for r in rows)), 'predictions': rows,
        'model_sha256': expected_sha256, 'profile_sha256': sha256_file(profile_path),
        'input_sha256': source_digest.hexdigest(), 'model_data_kind': metadata.get('data_kind', 'unknown'),
        'profile_data_kind': profile.get('data_kind', 'unknown'),
        'latency_ms': {'p50': float(np.median(timings)), 'p95': float(np.percentile(timings, 95)),
                       'max': float(max(timings)), 'samples': len(timings), 'warmup_excluded': 1},
        'hardware_io': False, 'physical_sends': 0,
        'claim_scope': 'offline CPU inference and geometry; not live-camera latency or field accuracy',
    }
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=False)
        with (destination / 'predictions.jsonl').open('x', encoding='utf-8') as output:
            for row in rows:
                output.write(json.dumps(row, allow_nan=False) + '\n')
        with (destination / 'report.json').open('x', encoding='utf-8') as output:
            json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
    return report
