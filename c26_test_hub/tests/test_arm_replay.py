"""Arm replay service: parity, five-axis output and the 15 Hz paced loop."""
import json
from pathlib import Path

import numpy as np
import pytest

from c26_test_hub.arm_replay import ArmReplayService, ReplayUnavailable


def write_bundle(root, *, model=b'onnx-bytes', parity=True, manifest=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / 's2_ff_target.onnx').write_bytes(model)
    (root / 'verify.py').write_text('# verify\n', encoding='utf-8')
    (root / 'five_dof_arm.py').write_text('# kin\n', encoding='utf-8')
    arrays = {
        'image': np.zeros((4, 3, 128, 128), dtype=np.float32),
        'proprio': np.zeros((4, 10), dtype=np.float32),
        'stage': np.zeros((4,), dtype=np.int64),
        'target': np.zeros((4, 5), dtype=np.float32),
        'golden': np.zeros((4, 5), dtype=np.float32),
        'random_count': np.array(2, dtype=np.int32),
        'raw': np.zeros((2, 3, 256, 256), dtype=np.uint8),
        'tip': np.zeros((2, 3), dtype=np.float64),
        'q': np.zeros((2, 5), dtype=np.float64),
    }
    np.savez(root / 'parity.npz', **arrays)
    import hashlib
    sums = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ('s2_ff_target.onnx', 'parity.npz', 'verify.py',
                         'five_dof_arm.py')}
    (root / 'SHA256SUMS.json').write_text(json.dumps(manifest or sums), encoding='utf-8')
    return root


def test_missing_artifacts_are_reported_as_waiting(tmp_path):
    svc = ArmReplayService(root=tmp_path / 'absent')
    status = svc.status()
    assert status['ready'] is False
    assert status['reason'] == 'missing_artifacts'
    assert status['missing']


def test_hash_mismatch_blocks_the_bundle(tmp_path):
    root = write_bundle(tmp_path / 's2')
    (root / 's2_ff_target.onnx').write_bytes(b'tampered')
    svc = ArmReplayService(root=root)
    status = svc.status()
    assert status['ready'] is False
    assert status['reason'] == 'artifact_hash_mismatch'
    assert 's2_ff_target.onnx' in status['detail']


def test_ready_bundle_reports_hash_and_axis_contract(tmp_path):
    root = write_bundle(tmp_path / 's2')
    svc = ArmReplayService(root=root)
    status = svc.status()
    assert status['ready'] is True
    assert status['model_sha256'] == __import__('hashlib').sha256(b'onnx-bytes').hexdigest()
    assert status['joints'] == ['base_yaw', 'shoulder_pitch', 'elbow_pitch',
                                'wrist_pitch', 'wrist_roll']
    assert status['loop_hz'] == 15
    assert status['ticks'] == 300
    assert status['motion_enabled'] is False
    assert status['hardware_io'] is False


def test_replay_runs_through_the_injected_runner_and_captures_evidence(tmp_path):
    root = write_bundle(tmp_path / 's2')
    seen = {}

    def runner(argv, timeout=None):
        seen['argv'] = list(argv)
        out = Path(argv[argv.index('--json') + 1])
        out.write_text(json.dumps({
            'machine': 'aarch64', 'threads': 2, 'passed': True,
            'hardware_qualified': False,
            'parity': {'native_align': {'n': 24, 'max_abs_diff': 1e-7}},
            'inference': {'n': 288, 'p50_ms': 2.3, 'p95_ms': 2.8, 'max_ms': 3.4},
            'paced_offline_replay': {'deadline_misses': 0, 'loop_hz': 14.99,
                                     'period_ms': 66.6, 'max_abs_diff': 1e-7},
        }), encoding='utf-8')
        from types import SimpleNamespace
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    svc = ArmReplayService(root=root, runner=runner, reports=tmp_path / 'reports')
    result = svc.run(ticks=300, threads=2)
    assert result['result'] == 'finished'
    assert result['passed'] is True
    assert seen['argv'][2].endswith('verify.py')
    assert '--ticks' in seen['argv'] and '300' in seen['argv']
    report = svc.status()['last_run']
    assert report['loop_hz'] == pytest.approx(14.99)
    assert report['deadline_misses'] == 0
    assert report['five_axis']['joints'][0] == 'base_yaw'
    assert (tmp_path / 'reports').exists()


def test_runner_failure_is_reported_as_a_failed_replay(tmp_path):
    root = write_bundle(tmp_path / 's2')

    def runner(argv, timeout=None):
        from types import SimpleNamespace
        return SimpleNamespace(returncode=2, stdout='', stderr='parity failed')

    svc = ArmReplayService(root=root, runner=runner, reports=tmp_path / 'reports')
    result = svc.run()
    assert result['result'] == 'failed'
    assert 'parity failed' in result['detail']


def test_ticks_and_threads_are_bounded(tmp_path):
    root = write_bundle(tmp_path / 's2')
    svc = ArmReplayService(root=root, runner=lambda *a, **k: None,
                           reports=tmp_path / 'reports')
    for bad in (1, 0, -5, 100000):
        with pytest.raises(ValueError):
            svc.run(ticks=bad)
    for bad in (0, 65):
        with pytest.raises(ValueError):
            svc.run(threads=bad)


def test_not_ready_bundle_refuses_to_run(tmp_path):
    svc = ArmReplayService(root=tmp_path / 'absent',
                           runner=lambda *a, **k: pytest.fail('runner must not run'))
    with pytest.raises(ReplayUnavailable):
        svc.run()
