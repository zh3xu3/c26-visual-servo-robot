"""Execution-level checks beyond the isolated measurement helper."""
import hashlib
import json

import numpy as np
import pytest

from navigation_optimization import coherent_benchmark as bench
from navigation_optimization.tests.test_coherent_benchmark import CapturePlanner


def package(tmp_path):
    root = tmp_path / 'package'
    root.mkdir()
    (root/'worker.onnx').write_bytes(b'fixture')
    (root/'navigation.json').write_text(json.dumps({'worker': 'worker.onnx',
        'worker_sha256': hashlib.sha256(b'fixture').hexdigest(), 'motion_enabled': False}))
    return root


def fixture_worker(monkeypatch):
    monkeypatch.setattr('deployment.offline_bundle.verify', lambda root: {'verified': True})
    monkeypatch.setattr(bench, 'OnnxWorker', lambda *args: lambda obs: np.zeros(3))


def test_default_response_has_a_valid_unlimited_acceleration_mode():
    velocity, queue = bench.response_step([.1, 0., .02], [0., 0., 0.], [])
    assert velocity == pytest.approx([.1, 0., .02])
    assert queue == []


def test_near_ranges_reach_existing_controller_instead_of_being_filtered_out():
    result = bench.coherent_sample([2., 2., 0.], [0., 0.], 0., [0., 0., 0.],
        [3., 2.], [.01]*360, 0., CapturePlanner(), policy=lambda obs: np.zeros(3))
    assert result['controller']['state'] == 'stopped'


def test_distinct_layout_indices_include_obstacles():
    assert any(bench.make_layouts(17, index, 1)[0]['obstacles'] for index in range(8))


def test_first_end_to_end_run_is_finite_and_preserves_terminal_samples(tmp_path, monkeypatch):
    root = package(tmp_path)
    fixture_worker(monkeypatch)
    output = tmp_path/'report.json'
    result = bench.run(root, output, 17, 1, 50)
    assert len(result['results']) == 6
    assert all(row['terminal_reason'] != 'pipeline_error' for row in result['results'])
    json.dumps(result, allow_nan=False)
    assert 'benchmark' in result['source_sha256']
    trace = [json.loads(line) for line in output.with_suffix('.trace.jsonl').read_text().splitlines()]
    assert trace
    for row in trace:
        assert np.asarray(row['measured_pose'])[:2] == pytest.approx(
            np.asarray(row['truth_pose'])[:2] + bench.PROFILES[row['profile']].get('xy_bias', (0., 0.)))
        assert row['actuator_twist'] == [0., 0., 0.]


def test_true_arrival_is_scored_without_fabricating_controller_arrival(tmp_path, monkeypatch):
    root = package(tmp_path)
    fixture_worker(monkeypatch)
    monkeypatch.setattr(bench, 'make_layouts', lambda *args: [{'layout_id': 'fixed',
        'start': [2., 2., 0.], 'goal': [2.24, 2.], 'obstacles': []}])
    result = bench.run(root, tmp_path/'report.json', 17, 1, 50)
    row = next(row for row in result['results'] if row['profile'] == 'xy_bias')
    assert row['true_arrival'] is True
    assert row['reported_arrival'] is False
    assert row['terminal_reason'] == 'uncertain_arrival'
    trace = [json.loads(line) for line in (tmp_path/'report.trace.jsonl').read_text().splitlines()]
    terminal = [line for line in trace if line['profile'] == 'xy_bias'][-1]
    assert terminal['terminal_reason'] == 'uncertain_arrival'
    assert terminal['terminal'] is True


def test_integrity_gate_precedes_model_loading(tmp_path, monkeypatch):
    root = package(tmp_path)
    def bomb(*args):
        raise AssertionError('model loaded before integrity')
    monkeypatch.setattr(bench, 'OnnxWorker', bomb)
    with pytest.raises((ValueError, FileNotFoundError)):
        bench.run(root, tmp_path/'report.json', 17, 1, 50)


def test_body_twist_is_rotated_into_world_motion(tmp_path, monkeypatch):
    root = package(tmp_path)
    fixture_worker(monkeypatch)
    monkeypatch.setattr(bench, 'OnnxWorker', lambda *args: lambda obs: np.array([.125, 0., 0.]))
    monkeypatch.setattr(bench, 'make_layouts', lambda *args: [{'layout_id': 'rotated',
        'start': [2., 2., np.pi/2], 'goal': [3., 2.], 'obstacles': []}])
    output = tmp_path/'report.json'
    bench.run(root, output, 17, 1, 50)
    trace = [json.loads(line) for line in output.with_suffix('.trace.jsonl').read_text().splitlines()]
    last = [row for row in trace if row['profile'] == 'base'][-1]
    assert last['next_truth_pose'][0] > 2.1
    assert last['next_truth_pose'][1] == pytest.approx(2.)
    for row in trace:
        assert np.asarray(row['measured_pose'])[:2] == pytest.approx(
            np.asarray(row['truth_pose'])[:2] + bench.PROFILES[row['profile']].get('xy_bias', (0., 0.)))


def test_one_controller_preserves_clock_history_between_measurements():
    ctrl = bench.PreviewController(lambda obs: np.zeros(3))
    args = ([2., 2., 0.], [0., 0.], 0., [0., 0., 0.], [3., 2.], [5.]*360)
    first = bench.coherent_sample(*args, 1., CapturePlanner(), controller=ctrl)
    second = bench.coherent_sample(*args, .9, CapturePlanner(), controller=ctrl)
    assert first['controller']['state'] == 'preview'
    assert second['controller']['state'] == 'stopped'


def test_zero_tick_failure_has_finite_scores_and_a_terminal_trace(tmp_path, monkeypatch):
    root = package(tmp_path)
    fixture_worker(monkeypatch)
    def reject(*args, **kwargs):
        raise ValueError('fixture measurement rejected')
    monkeypatch.setattr(bench, 'coherent_sample', reject)
    output = tmp_path/'report.json'
    result = bench.run(root, output, 17, 1, 50)
    assert len(result['results']) == 6
    json.dumps(result, allow_nan=False)
    trace = [json.loads(line) for line in output.with_suffix('.trace.jsonl').read_text().splitlines()]
    assert len(trace) == 6
    assert all(row['terminal'] and row['measured_pose'] is None for row in trace)
    assert all('fixture measurement rejected' in row['error'] for row in trace)
