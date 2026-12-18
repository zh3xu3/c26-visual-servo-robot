"""Tests for the strictly read-only hand-eye calibration outlier audit tool."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from calibration import analyze_hand_eye_outliers as audit

CALIB = Path(__file__).resolve().parent / 'eye_in_hand_c26_20261208.json'


def _snapshot(path):
    raw = Path(path).read_bytes()
    st = Path(path).stat()
    return {
        'bytes': raw,
        'sha256': hashlib.sha256(raw).hexdigest(),
        'size': len(raw),
        'mtime_ns': st.st_mtime_ns,
    }


def test_archived_calibration_baseline_matches_json_and_stays_read_only():
    before = _snapshot(CALIB)
    report = audit.analyze(CALIB)
    after = _snapshot(CALIB)
    assert after['bytes'] == before['bytes']
    assert after['sha256'] == before['sha256']
    assert after['mtime_ns'] == before['mtime_ns']

    assert report['read_only'] is True
    assert report['calibration']['untouched'] is True
    assert report['calibration']['sha256'] == before['sha256']
    assert report['calibration']['sha256_after_audit'] == before['sha256']
    base = report['baseline']['stored_error_stats']
    assert base['n'] == 9
    assert base['median_mm'] == pytest.approx(1.302, abs=1e-6)
    assert base['p95_mm'] == pytest.approx(2.5326, abs=1e-3)
    assert base['max_mm'] == pytest.approx(2.999, abs=1e-6)
    gate = report['baseline']['json_gate']
    assert gate['passed'] is True
    assert gate['mean_board_base_mm'] == [207.69, 8.3, -79.4]


def test_sample_1_removal_quantifies_error_reduction_and_translation_shift():
    report = audit.analyze(CALIB, sample_id=1)
    s = report['sample_1_impact']
    assert s['excluded_sample_id'] == 1
    assert s['excluded_stored_err_mm'] == pytest.approx(2.999, abs=1e-6)
    st = s['after_removal_error_stats']
    assert st['n'] == 8
    assert st['max_mm'] < 2.1
    assert st['median_mm'] < 1.2
    assert st['p95_mm'] < 2.0
    assert s['delta_vs_baseline']['median_delta_mm'] < 0
    assert s['delta_vs_baseline']['p95_delta_mm'] < 0
    assert s['delta_vs_baseline']['max_delta_mm'] < -0.9
    assert s['gate_passed_on_remaining'] is True

    shift = s['t_cam2base_shift']
    assert len(shift['translation_mm']) == 3
    assert shift['translation_norm_mm'] == pytest.approx(0.375, abs=0.02)
    assert shift['translation_norm_mm'] > 0
    assert shift['rotation_deg'] == 0.0
    assert shift['rotation_observable'] is False
    assert 'not identifiable' in shift['note']

    # Sample #1 (2.999 mm) is the stored maximum and the strongest LOO candidate.
    assert report['conclusion']['sample_1_is_largest_error'] is True
    assert report['conclusion']['sample_1_removal_reduces_max_error'] is True
    assert report['conclusion']['sample_1_removal_reduces_median_error'] is True
    assert report['conclusion']['sample_1_removal_reduces_p95_error'] is True
    assert report['worst_outlier_candidate']['excluded_id'] == 1


def test_loo_covers_every_sample_with_finite_metrics_and_shifts():
    report = audit.analyze(CALIB)
    loo = report['loo']
    assert loo['count'] == 9
    ids = [e['excluded_id'] for e in loo['entries']]
    assert ids == [1, 2, 3, 4, 5, 6, 7, 12, 19]
    for e in loo['entries']:
        st = e['remaining_error_stats']
        assert st['n'] == 8
        for key in ('median_mm', 'p95_mm', 'max_mm', 'mean_mm'):
            assert math.isfinite(st[key])
        assert e['heldout_residual_mm'] >= 0.0
        shift = e['t_cam2base_translation_shift']
        assert shift['translation_norm_mm'] >= 0.0
        assert math.isfinite(shift['translation_norm_mm'])
        assert shift['rotation_deg'] == 0.0
        assert shift['rotation_observable'] is False
    # Removing sample 1 yields the lowest remaining max error among all LOO exclusions.
    by_id = {e['excluded_id']: e for e in loo['entries']}
    assert by_id[1]['remaining_error_stats']['max_mm'] == min(
        e['remaining_error_stats']['max_mm'] for e in loo['entries'])


def test_huber_refit_downweights_sample_1_most_and_reports_shift():
    report = audit.analyze(CALIB, huber_delta_mm=1.5)
    h = report['huber_reweighted_refit']
    assert h['converged'] is True
    assert len(h['weights']) == 9
    weights = {w['id']: w['weight'] for w in h['weights']}
    assert weights[1] == pytest.approx(0.47, abs=0.05)
    assert weights[1] == min(weights.values())
    assert weights[1] < 1.0
    assert h['sample_1_weight'] == weights[1]
    assert np.allclose(h['location_mm'], [207.794, 8.193, -79.246], atol=1e-3)
    shift = h['t_cam2base_translation_shift']
    assert 0.1 < shift['translation_norm_mm'] < 0.5
    assert shift['rotation_deg'] == 0.0
    assert shift['rotation_observable'] is False
    assert h['inlier_error_stats']['n'] >= 5
    assert all(math.isfinite(v) for v in h['location_mm'])


def test_write_report_writes_json_and_markdown_without_touching_calibration(tmp_path):
    before = _snapshot(CALIB)
    report = audit.analyze(CALIB)
    out_json = tmp_path / 'hand_eye_outlier_audit.json'
    out_md = tmp_path / 'hand_eye_outlier_audit.md'
    jp, mp = audit.write_report(report, out_json, out_md)
    assert jp == out_json and mp == out_md
    assert jp.is_file() and mp.is_file()
    loaded = json.loads(jp.read_text(encoding='utf-8'))
    assert loaded['schema'] == audit.SCHEMA
    assert loaded['read_only'] is True
    assert loaded['sample_1_impact']['t_cam2base_shift']['translation_norm_mm'] > 0
    md = mp.read_text(encoding='utf-8')
    assert 'C26 手眼标定异常样本只读审计报告' in md
    assert 'Sample #1' in md
    assert 'T_cam2base 平移偏移' in md
    assert 'rotation_observable' in md
    after = _snapshot(CALIB)
    assert after['bytes'] == before['bytes']
    assert after['sha256'] == before['sha256']
    assert after['mtime_ns'] == before['mtime_ns']


def test_write_report_refuses_to_overwrite_calibration_path(tmp_path):
    report = audit.analyze(CALIB)
    with pytest.raises(ValueError, match='read-only calibration'):
        audit.write_report(report, CALIB)
    with pytest.raises(ValueError, match='read-only calibration'):
        audit.write_report(report, tmp_path / 'audit.json', CALIB)


def test_cli_writes_custom_outputs_and_exits_zero(tmp_path, capsys):
    out_json = tmp_path / 'audit.json'
    out_md = tmp_path / 'audit.md'
    rc = audit.main(['--calibration', str(CALIB), '--out-json', str(out_json),
                     '--out-md', str(out_md), '--sample-id', '1'])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding='utf-8'))
    assert payload['calibration']['untouched'] is True
    assert out_md.read_text(encoding='utf-8').startswith('# C26 手眼标定')
    printed = json.loads(capsys.readouterr().out)
    assert printed['schema'] == audit.SCHEMA
    assert printed['calibration_untouched'] is True
    assert printed['t_cam2base_shift_deg'] == 0.0


def test_missing_sample_id_and_corrupt_schema_fail_closed(tmp_path):
    with pytest.raises(ValueError, match='not found'):
        audit.analyze(CALIB, sample_id=999)
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps({'schema': 'wrong'}), encoding='utf-8')
    with pytest.raises(ValueError, match='schema'):
        audit.analyze(bad)
    with pytest.raises(ValueError, match='delta'):
        audit.huber_reweighted_refit(
            audit.extract_samples(audit.load_calibration_read_only(CALIB)[0]),
            delta_mm=0.0)


def test_error_stats_quantiles_match_numpy_definition():
    errs = [0.673, 0.989, 1.009, 1.24, 1.302, 1.615, 1.7, 1.833, 2.999]
    st = audit.error_stats(errs)
    assert st['median_mm'] == pytest.approx(float(np.median(errs)), abs=1e-4)
    assert st['p95_mm'] == pytest.approx(float(np.percentile(errs, 95)), abs=1e-4)
    assert st['max_mm'] == pytest.approx(2.999, abs=1e-6)
    assert audit.error_stats([]) == {
        'n': 0, 'median_mm': None, 'p95_mm': None, 'max_mm': None, 'mean_mm': None}
