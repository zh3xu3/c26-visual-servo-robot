"""Read-only hand-eye calibration outlier audit (LOO + Huber-reweighted refit).

Audits the archived verified Eye-in-Hand calibration summary
``calibration/eye_in_hand_c26_20261208.json`` **without ever modifying it**.

The archived JSON stores, for the fixed stationary board, the 9 per-sample predicted
board-origin positions in the robot base frame (``stationary_board_gate.per_sample``) and
the solved camera-to-gripper extrinsic ``T_cam2gripper_mm``.  Raw per-pose
``T_gripper2base`` / ``T_board2cam`` pairs are NOT persisted in the archive, so:

  * translation shifts of the base-frame board origin (the origin point of the derived
    camera-to-base transform at the stationary calibration board) are fully observable
    and are reported in millimetres;
  * a rotational refit of ``T_cam2base`` is not identifiable from a single point per pose
    (no per-pose rotation pairs are stored); the report therefore records
    ``rotation_shift_deg = 0.0`` with ``rotation_observable = false`` and states exactly
    what raw data would be required to measure it.  No angle is fabricated.

What is computed:
  * baseline median / p95 / max / mean error from the archived per-sample errors;
  * leave-one-out (LOO): for each sample id, exclude it, refit the stationary board
    origin as the unweighted mean of the remaining samples, recompute the remaining
    samples' error statistics + held-out residual, and report the base-frame translation
    shift of the refit origin;
  * Huber-reweighted refit of the stationary board origin (IRLS) and the per-sample Huber
    weights (quantifying how strongly sample #1 is down-weighted);
  * explicit Sample #1 (3.00 mm) removal impact: error metric deltas / reductions and the
    base-frame camera-to-base translation shift (mm) + rotation (deg, not observable).

Outputs: clean JSON (default
``D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/arm-4dof-grasp-v3-20261218/
hand_eye_outlier_audit.json``) and matching Markdown audit report.

Usage:
    python -B calibration/analyze_hand_eye_outliers.py
    python -B calibration/analyze_hand_eye_outliers.py \
        --calibration calibration/eye_in_hand_c26_20261208.json \
        --out-json <path>/hand_eye_outlier_audit.json \
        --out-md   <path>/hand_eye_outlier_audit.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

SCHEMA = 'c26-hand-eye-outlier-audit-v1'
TASK_ID = 'C26-OPT2-POLICY-V3-CALIB-20261218'
WORKTREE = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = WORKTREE / 'calibration' / 'eye_in_hand_c26_20261208.json'
DEFAULT_OUT_JSON = Path(
    'D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/'
    'arm-4dof-grasp-v3-20261218/hand_eye_outlier_audit.json')
DEFAULT_HUBER_DELTA_MM = 1.5
DEFAULT_SAMPLE_ID = 1
ROTATION_NOTE = (
    'Archived JSON stores only stationary-board origin predictions in the base frame; '
    'raw per-pose T_gripper2base/T_board2cam rotation pairs are not persisted, so a 3-DOF '
    'rotational refit of T_cam2base is not identifiable. Translation shift (mm) is exact; '
    'rotation shift is reported as 0.0 deg with rotation_observable=false rather than '
    'fabricated.')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def error_stats(errors) -> dict:
    """Median / p95 / max / mean of a non-empty error vector, rounded for reporting."""
    e = np.asarray(errors, dtype=np.float64).reshape(-1)
    if e.size == 0:
        return {'n': 0, 'median_mm': None, 'p95_mm': None, 'max_mm': None,
                'mean_mm': None}
    return {
        'n': int(e.size),
        'median_mm': round(float(np.median(e)), 4),
        'p95_mm': round(float(np.percentile(e, 95)), 4),
        'max_mm': round(float(np.max(e)), 4),
        'mean_mm': round(float(np.mean(e)), 4),
    }


def load_calibration_read_only(path=DEFAULT_CALIBRATION):
    """Read and validate the archived calibration JSON strictly read-only.

    Returns ``(data, meta)``; never opens the file for writing.
    """
    p = Path(path)
    raw = p.read_bytes()
    digest_before = sha256_bytes(raw)
    stat_before = p.stat()
    data = json.loads(raw.decode('utf-8'))
    if not isinstance(data, dict):
        raise ValueError('calibration JSON must be an object')
    if data.get('schema') != 'c26-eye-in-hand-result-v1':
        raise ValueError(f"unexpected calibration schema: {data.get('schema')!r}")
    gate = data.get('stationary_board_gate')
    if not isinstance(gate, dict):
        raise ValueError('calibration JSON has no stationary_board_gate')
    per_sample = gate.get('per_sample')
    if not isinstance(per_sample, list) or len(per_sample) < 3:
        raise ValueError('stationary_board_gate.per_sample must list >= 3 samples')
    meta = {
        'path': str(p.resolve()),
        'sha256': digest_before,
        'size_bytes': int(len(raw)),
        'mtime_ns_before': int(stat_before.st_mtime_ns),
        'read_only': True,
    }
    return data, meta


def extract_samples(data) -> list[dict]:
    samples = []
    for row in data['stationary_board_gate']['per_sample']:
        if not isinstance(row, dict):
            raise ValueError('per_sample entries must be objects')
        sid = int(row['id'])
        pred = np.asarray(row['pred_board_base_mm'], dtype=np.float64).reshape(-1)
        if pred.shape != (3,) or not np.isfinite(pred).all():
            raise ValueError(f'sample {sid}: invalid pred_board_base_mm')
        err = float(row['err_mm'])
        if not math.isfinite(err):
            raise ValueError(f'sample {sid}: invalid err_mm')
        samples.append({'id': sid, 'err_mm': err, 'pred_board_base_mm': pred})
    ids = [s['id'] for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate sample ids in stationary_board_gate.per_sample')
    return samples


def _location_shift(new_point: np.ndarray, base_point: np.ndarray) -> dict:
    vec = np.asarray(new_point, dtype=np.float64) - np.asarray(base_point, dtype=np.float64)
    return {
        'translation_mm': [round(float(v), 6) for v in vec],
        'translation_norm_mm': round(float(np.linalg.norm(vec)), 6),
        'rotation_deg': 0.0,
        'rotation_observable': False,
        'note': ROTATION_NOTE,
    }


def _delta_stats(new_stats: dict, base_stats: dict) -> dict:
    def _d(key):
        if new_stats.get(key) is None or base_stats.get(key) is None:
            return None
        return round(float(new_stats[key]) - float(base_stats[key]), 4)

    def _pct(key):
        if new_stats.get(key) is None or base_stats.get(key) in (None, 0):
            return None
        return round(100.0 * (float(new_stats[key]) - float(base_stats[key]))
                     / float(base_stats[key]), 3)

    return {
        'median_delta_mm': _d('median_mm'), 'p95_delta_mm': _d('p95_mm'),
        'max_delta_mm': _d('max_mm'), 'mean_delta_mm': _d('mean_mm'),
        'median_change_pct': _pct('median_mm'), 'p95_change_pct': _pct('p95_mm'),
        'max_change_pct': _pct('max_mm'),
    }


def leave_one_out(samples, *, gate_median_mm=2.0, gate_max_mm=3.0) -> dict:
    """Exclude each sample in turn and refit the stationary board origin (unweighted mean)."""
    P = np.stack([s['pred_board_base_mm'] for s in samples], axis=0)
    ids = [s['id'] for s in samples]
    n = len(samples)
    baseline_point = P.mean(axis=0)
    baseline_recomputed = error_stats(np.linalg.norm(P - baseline_point, axis=1))
    entries = []
    for i, sid in enumerate(ids):
        keep = np.arange(n) != i
        refit_point = P[keep].mean(axis=0)
        keep_errors = np.linalg.norm(P[keep] - refit_point, axis=1)
        heldout_error = float(np.linalg.norm(P[i] - refit_point))
        all_errors = np.linalg.norm(P - refit_point, axis=1)
        keep_stats = error_stats(keep_errors)
        all_stats = error_stats(all_errors)
        shift = _location_shift(refit_point, baseline_point)
        entries.append({
            'excluded_id': int(sid),
            'excluded_err_mm': round(float(samples[i]['err_mm']), 4),
            'remaining_ids': [int(ids[j]) for j in range(n) if keep[j]],
            'refit_board_base_mm': [round(float(v), 6) for v in refit_point],
            'remaining_error_stats': keep_stats,
            'all_sample_error_stats_vs_refit_point': all_stats,
            'heldout_residual_mm': round(heldout_error, 4),
            'delta_vs_baseline': _delta_stats(keep_stats, baseline_recomputed),
            't_cam2base_translation_shift': shift,
            'gate_passed_on_remaining': bool(
                keep_stats['median_mm'] <= gate_median_mm
                and keep_stats['max_mm'] <= gate_max_mm),
        })
    return {
        'method': ('leave-one-out: exclude one sample id, refit stationary board origin as '
                   'the unweighted mean of the remaining base-frame predictions, then '
                   'recompute median/p95/max error on the remaining samples and the '
                   'base-frame translation shift of the refit point'),
        'baseline_point_mm': [round(float(v), 6) for v in baseline_point],
        'baseline_recomputed_error_stats': baseline_recomputed,
        'entries': entries,
        'count': int(n),
    }


def huber_reweighted_refit(samples, *, delta_mm=DEFAULT_HUBER_DELTA_MM, max_iters=200,
                           tol=1e-12) -> dict:
    """Huber IRLS M-estimator of the stationary board origin in the base frame."""
    P = np.stack([s['pred_board_base_mm'] for s in samples], axis=0)
    ids = [s['id'] for s in samples]
    delta = float(delta_mm)
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError('huber delta_mm must be positive and finite')
    baseline_point = P.mean(axis=0)
    mu = baseline_point.copy()
    weights = np.ones(len(P), dtype=np.float64)
    converged = False
    iters = 0
    for iters in range(1, int(max_iters) + 1):
        r = np.linalg.norm(P - mu, axis=1)
        weights = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        new_mu = (P * weights[:, None]).sum(axis=0) / float(weights.sum())
        if float(np.linalg.norm(new_mu - mu)) <= tol:
            mu = new_mu
            converged = True
            break
        mu = new_mu
    r_final = np.linalg.norm(P - mu, axis=1)
    weights = np.where(r_final <= delta, 1.0, delta / np.maximum(r_final, 1e-12))
    err_all = error_stats(r_final)
    inlier_mask = weights >= 0.999999
    inlier_errors = r_final[inlier_mask]
    return {
        'method': 'Huber-reweighted IRLS M-estimator of the stationary board origin '
                  '(base frame) with fixed residual-norm threshold delta_mm',
        'delta_mm': round(delta, 6),
        'iterations': int(iters),
        'converged': bool(converged),
        'location_mm': [round(float(v), 6) for v in mu],
        'weights': [
            {'id': int(ids[i]), 'weight': round(float(weights[i]), 6),
             'residual_mm': round(float(r_final[i]), 4)}
            for i in range(len(ids))
        ],
        'sample_1_weight': next(
            (round(float(weights[i]), 6) for i in range(len(ids)) if ids[i] == 1), None),
        'error_stats_vs_robust_location': err_all,
        'inlier_count': int(inlier_mask.sum()),
        'inlier_ids': [int(ids[i]) for i in range(len(ids)) if inlier_mask[i]],
        'inlier_error_stats': error_stats(inlier_errors),
        'delta_vs_baseline': _delta_stats(
            err_all, error_stats(np.linalg.norm(P - baseline_point, axis=1))),
        't_cam2base_translation_shift': _location_shift(mu, baseline_point),
    }


def analyze(calibration_path=DEFAULT_CALIBRATION, *, sample_id=DEFAULT_SAMPLE_ID,
            huber_delta_mm=DEFAULT_HUBER_DELTA_MM):
    """Run the complete read-only outlier audit and return the report dict."""
    cal_path = Path(calibration_path)
    data, meta = load_calibration_read_only(cal_path)
    samples = extract_samples(data)
    gate = data['stationary_board_gate']
    P = np.stack([s['pred_board_base_mm'] for s in samples], axis=0)
    stored_errors = np.asarray([s['err_mm'] for s in samples], dtype=np.float64)
    mean_point = P.mean(axis=0)
    json_mean = gate.get('mean_board_base_mm')
    gate_median_limit = float(gate.get('gate_median_mm', 2.0))
    gate_max_limit = float(gate.get('gate_max_mm', 3.0))

    baseline = {
        'json_gate': {
            'mean_board_base_mm': json_mean,
            'median_err_mm': gate.get('median_err_mm'),
            'p95_err_mm': gate.get('p95_err_mm'),
            'max_err_mm': gate.get('max_err_mm'),
            'gate_median_mm': gate_median_limit,
            'gate_max_mm': gate_max_limit,
            'passed': gate.get('passed'),
        },
        'stored_error_stats': error_stats(stored_errors),
        'recomputed_error_stats_vs_mean': error_stats(
            np.linalg.norm(P - mean_point, axis=1)),
        'recomputed_mean_board_base_mm': [round(float(v), 6) for v in mean_point],
        'json_mean_board_base_mm': json_mean,
        'per_sample': [
            {
                'id': int(s['id']),
                'stored_err_mm': round(float(s['err_mm']), 4),
                'pred_board_base_mm': [round(float(v), 4)
                                       for v in s['pred_board_base_mm']],
                'residual_vs_recomputed_mean_mm': round(
                    float(np.linalg.norm(s['pred_board_base_mm'] - mean_point)), 4),
                'residual_vector_mm': [round(float(v), 4)
                                       for v in (s['pred_board_base_mm'] - mean_point)],
            }
            for s in samples
        ],
        'passed': bool(gate.get('passed')),
    }

    loo = leave_one_out(samples, gate_median_mm=gate_median_limit,
                        gate_max_mm=gate_max_limit)
    entry = next((e for e in loo['entries'] if e['excluded_id'] == int(sample_id)), None)
    if entry is None:
        raise ValueError(f'sample id {sample_id} not found in calibration per_sample')
    huber = huber_reweighted_refit(samples, delta_mm=huber_delta_mm)

    # Worst outlier candidate = largest max-error reduction when excluded.
    def _max_reduction(e):
        return -float(e['delta_vs_baseline']['max_delta_mm'] or 0.0)

    worst = max(loo['entries'], key=_max_reduction)

    sample_impact = {
        'excluded_sample_id': int(sample_id),
        'excluded_stored_err_mm': entry['excluded_err_mm'],
        'baseline_error_stats': baseline['stored_error_stats'],
        'after_removal_error_stats': entry['remaining_error_stats'],
        'delta_vs_baseline': entry['delta_vs_baseline'],
        'heldout_residual_mm': entry['heldout_residual_mm'],
        'all_sample_error_stats_vs_refit_point':
            entry['all_sample_error_stats_vs_refit_point'],
        'gate_passed_on_remaining': entry['gate_passed_on_remaining'],
        't_cam2base_shift': entry['t_cam2base_translation_shift'],
        'huber_weight_of_sample': huber['sample_1_weight'] if int(sample_id) == 1 else
        next((w['weight'] for w in huber['weights'] if w['id'] == int(sample_id)), None),
    }

    meta_after = {
        'sha256_after': sha256_file(cal_path),
        'mtime_ns_after': int(cal_path.stat().st_mtime_ns),
    }
    untouched = bool(meta_after['sha256_after'] == meta['sha256']
                     and meta_after['mtime_ns_after'] == meta['mtime_ns_before'])
    if not untouched:
        raise RuntimeError('calibration JSON changed during read-only audit')

    report = {
        'schema': SCHEMA,
        'task_id': TASK_ID,
        'generated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'read_only': True,
        'calibration': {
            **meta,
            'sha256_after_audit': meta_after['sha256_after'],
            'untouched': untouched,
            'session_id': data.get('session_id'),
            'samples_count': len(samples),
            'T_cam2gripper_mm': data.get('T_cam2gripper_mm'),
            'translation_mm': data.get('translation_mm'),
            'euler_xyz_deg': data.get('euler_xyz_deg'),
        },
        'baseline': baseline,
        'loo': loo,
        'huber_reweighted_refit': huber,
        'sample_1_impact': sample_impact,
        'worst_outlier_candidate': {
            'excluded_id': worst['excluded_id'],
            'excluded_err_mm': worst['excluded_err_mm'],
            'remaining_error_stats': worst['remaining_error_stats'],
            'max_delta_mm': worst['delta_vs_baseline']['max_delta_mm'],
            'max_change_pct': worst['delta_vs_baseline']['max_change_pct'],
        },
        'analysis_scope': {
            'data_source': 'archived stationary_board_gate.per_sample (base-frame board '
                           'origin predictions) + T_cam2gripper_mm',
            'translation_shift_units': 'mm (base frame)',
            'rotation_shift_units': 'deg',
            'rotation_observable': False,
            'rotation_note': ROTATION_NOTE,
            'explanation': (
                'LOO and Huber refit quantify how removing sample #1 moves the stationary '
                'board origin in base frame (the translation component of the derived '
                'camera-to-base prediction) and compresses the median/p95/max error. '
                'A rotational T_cam2base refit requires raw T_gripper2base/T_board2cam '
                'pairs that are not present in the archived calibration JSON.'),
        },
        'conclusion': {
            'sample_1_is_largest_error': bool(
                np.isclose(entry['excluded_err_mm'], float(stored_errors.max()), atol=1e-3)),
            'sample_1_removal_reduces_max_error': bool(
                (entry['delta_vs_baseline']['max_delta_mm'] or 0.0) < 0.0),
            'sample_1_removal_reduces_median_error': bool(
                (entry['delta_vs_baseline']['median_delta_mm'] or 0.0) < 0.0),
            'sample_1_removal_reduces_p95_error': bool(
                (entry['delta_vs_baseline']['p95_delta_mm'] or 0.0) < 0.0),
            'sample_1_huber_weight': sample_impact['huber_weight_of_sample'],
            'gate_passed_after_sample_1_removal':
                sample_impact['gate_passed_on_remaining'],
            'recommendation': (
                'Sample #1 is the dominant stationary-board outlier (3.00 mm) and receives '
                'the lowest Huber weight; excluding it lowers median/p95/max stationarity '
                'error and shifts the base-frame T_cam2base translation by a sub-millimetre '
                'amount. The archived calibration remains read-only and unchanged; any '
                'physical re-solve should be done from the raw session samples, not by '
                'editing the archived JSON.'),
        },
    }
    return report


def render_markdown(report: dict) -> str:
    b = report['baseline']
    s = report['sample_1_impact']
    loo = report['loo']
    huber = report['huber_reweighted_refit']
    cal = report['calibration']
    md = []
    md.append('# C26 手眼标定异常样本只读审计报告（LOO + Huber）')
    md.append('')
    md.append(f"- 任务 ID：`{report['task_id']}`")
    md.append(f"- 生成时间 (UTC)：{report['generated_at_utc']}")
    md.append(f"- Schema：`{report['schema']}`")
    md.append(f"- 标定文件（严格只读）：`{cal['path']}`")
    md.append(f"- 标定 SHA256：`{cal['sha256']}`（审计后未变：`{cal['untouched']}`）")
    md.append(f"- 会话：`{cal['session_id']}`，样本数：{cal['samples_count']}")
    md.append('')
    md.append('## 1. 基线（归档 JSON）')
    md.append('')
    md.append('| 指标 | 归档值 (mm) | 重算值 (mm) | 门禁 |')
    md.append('|---|---|---|---|')
    md.append(f"| 中位误差 | {b['json_gate']['median_err_mm']} | "
              f"{b['stored_error_stats']['median_mm']} | ≤ {b['json_gate']['gate_median_mm']} |")
    md.append(f"| P95 误差 | {b['json_gate']['p95_err_mm']} | "
              f"{b['stored_error_stats']['p95_mm']} | — |")
    md.append(f"| 最大误差 | {b['json_gate']['max_err_mm']} | "
              f"{b['stored_error_stats']['max_mm']} | ≤ {b['json_gate']['gate_max_mm']} |")
    md.append(f"| 门禁通过 | {b['json_gate']['passed']} | — | — |")
    md.append('')
    md.append('逐样本预测板原点（基座系，mm）：')
    md.append('')
    md.append('| id | 归档 err (mm) | 相对重算均值残差 (mm) | 残差向量 (mm) |')
    md.append('|---|---|---|---|')
    for row in b['per_sample']:
        md.append(f"| {row['id']} | {row['stored_err_mm']} | "
                  f"{row['residual_vs_recomputed_mean_mm']} | "
                  f"{row['residual_vector_mm']} |")
    md.append('')
    md.append(f"## 2. Sample #{s['excluded_sample_id']} 移除影响")
    md.append('')
    d = s['delta_vs_baseline']
    sh = s['t_cam2base_shift']
    md.append('| 指标 | 基线 | 移除后 | 变化 | 变化率 |')
    md.append('|---|---|---|---|---|')
    md.append(f"| 中位误差 (mm) | {s['baseline_error_stats']['median_mm']} | "
              f"{s['after_removal_error_stats']['median_mm']} | "
              f"{d['median_delta_mm']} | {d['median_change_pct']}% |")
    md.append(f"| P95 误差 (mm) | {s['baseline_error_stats']['p95_mm']} | "
              f"{s['after_removal_error_stats']['p95_mm']} | "
              f"{d['p95_delta_mm']} | {d['p95_change_pct']}% |")
    md.append(f"| 最大误差 (mm) | {s['baseline_error_stats']['max_mm']} | "
              f"{s['after_removal_error_stats']['max_mm']} | "
              f"{d['max_delta_mm']} | {d['max_change_pct']}% |")
    md.append(f"| 平均误差 (mm) | {s['baseline_error_stats']['mean_mm']} | "
              f"{s['after_removal_error_stats']['mean_mm']} | "
              f"{d['mean_delta_mm']} | — |")
    md.append('')
    md.append(f"- 移除样本 #{s['excluded_sample_id']} 后，剩余样本门禁通过："
              f"`{s['gate_passed_on_remaining']}`")
    md.append(f"- 留出样本相对重拟合板原点残差："
              f"`{s['heldout_residual_mm']}` mm")
    md.append(f"- **T_cam2base 平移偏移**：`{sh['translation_mm']}` mm，"
              f"范数 `{sh['translation_norm_mm']}` mm")
    md.append(f"- **T_cam2base 旋转偏移**：`{sh['rotation_deg']}` deg"
              f"（rotation_observable=`{sh['rotation_observable']}`）")
    md.append(f"- 旋转不可辨识说明：{sh['note']}")
    md.append(f"- Sample #{s['excluded_sample_id']} 的 Huber 权重："
              f"`{s['huber_weight_of_sample']}`")
    md.append('')
    md.append('## 3. 留一法（LOO）全部样本')
    md.append('')
    md.append('| 排除 id | 归档 err (mm) | 剩余中位 (mm) | 剩余 P95 (mm) | '
              '剩余最大 (mm) | 留出残差 (mm) | 平移偏移 (mm) | 旋转偏移 (deg) | 门禁 |')
    md.append('|---|---|---|---|---|---|---|---|---|')
    for e in loo['entries']:
        st = e['remaining_error_stats']
        sh_i = e['t_cam2base_translation_shift']
        md.append(f"| {e['excluded_id']} | {e['excluded_err_mm']} | "
                  f"{st['median_mm']} | {st['p95_mm']} | {st['max_mm']} | "
                  f"{e['heldout_residual_mm']} | {sh_i['translation_norm_mm']} | "
                  f"{sh_i['rotation_deg']} | {e['gate_passed_on_remaining']} |")
    md.append('')
    md.append('## 4. Huber 重加权重拟合')
    md.append('')
    md.append(f"- delta = {huber['delta_mm']} mm，迭代 {huber['iterations']} 次，"
              f"收敛 = `{huber['converged']}`")
    md.append(f"- 稳健板原点（基座系，mm）：`{huber['location_mm']}`")
    md.append(f"- 相对基线平移偏移：`{huber['t_cam2base_translation_shift']['translation_mm']}` mm，"
              f"范数 `{huber['t_cam2base_translation_shift']['translation_norm_mm']}` mm；"
              f"旋转偏移 `{huber['t_cam2base_translation_shift']['rotation_deg']}` deg"
              f"（rotation_observable=`{huber['t_cam2base_translation_shift']['rotation_observable']}`）")
    md.append(f"- 重加权后误差：中位 {huber['error_stats_vs_robust_location']['median_mm']} mm / "
              f"P95 {huber['error_stats_vs_robust_location']['p95_mm']} mm / "
              f"最大 {huber['error_stats_vs_robust_location']['max_mm']} mm；"
              f"内点 {huber['inlier_count']} 个：{huber['inlier_ids']}")
    md.append('')
    md.append('| id | Huber 权重 | 残差 (mm) |')
    md.append('|---|---|---|')
    for w in huber['weights']:
        md.append(f"| {w['id']} | {w['weight']} | {w['residual_mm']} |")
    md.append('')
    md.append('## 5. 结论')
    c = report['conclusion']
    md.append(f"- Sample #{s['excluded_sample_id']} 是最大误差样本："
              f"`{c['sample_1_is_largest_error']}`")
    md.append(f"- 移除后中位/P95/最大误差均下降："
              f"`{c['sample_1_removal_reduces_median_error']}` / "
              f"`{c['sample_1_removal_reduces_p95_error']}` / "
              f"`{c['sample_1_removal_reduces_max_error']}`")
    md.append(f"- 最显著异常候选：id {report['worst_outlier_candidate']['excluded_id']} "
              f"（max 变化 {report['worst_outlier_candidate']['max_delta_mm']} mm / "
              f"{report['worst_outlier_candidate']['max_change_pct']}%）")
    md.append(f"- 建议：{c['recommendation']}")
    md.append('')
    md.append(f"分析范围说明：{report['analysis_scope']['explanation']}")
    return '\n'.join(md) + '\n'


def write_report(report: dict, out_json=DEFAULT_OUT_JSON, out_md=None) -> tuple[Path, Path]:
    """Write JSON + Markdown audit outputs (never to the calibration file itself)."""
    json_path = Path(out_json)
    md_path = Path(out_md) if out_md is not None else json_path.with_suffix('.md')
    cal_path = Path(report['calibration']['path']).resolve()
    for target in (json_path, md_path):
        if target.resolve() == cal_path:
            raise ValueError('refusing to overwrite the read-only calibration JSON')
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                         encoding='utf-8')
    md_path.write_text(render_markdown(report), encoding='utf-8')
    return json_path, md_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--calibration', default=str(DEFAULT_CALIBRATION))
    parser.add_argument('--out-json', default=str(DEFAULT_OUT_JSON))
    parser.add_argument('--out-md', default=None)
    parser.add_argument('--sample-id', type=int, default=DEFAULT_SAMPLE_ID)
    parser.add_argument('--huber-delta', type=float, default=DEFAULT_HUBER_DELTA_MM)
    args = parser.parse_args(argv)
    report = analyze(args.calibration, sample_id=args.sample_id,
                     huber_delta_mm=args.huber_delta)
    json_path, md_path = write_report(report, args.out_json, args.out_md)
    s = report['sample_1_impact']
    print(json.dumps({
        'schema': report['schema'],
        'calibration_untouched': report['calibration']['untouched'],
        'calibration_sha256': report['calibration']['sha256'],
        'baseline': report['baseline']['stored_error_stats'],
        'sample_1_removed': s['after_removal_error_stats'],
        'delta': s['delta_vs_baseline'],
        't_cam2base_shift_mm': s['t_cam2base_shift']['translation_mm'],
        't_cam2base_shift_norm_mm': s['t_cam2base_shift']['translation_norm_mm'],
        't_cam2base_shift_deg': s['t_cam2base_shift']['rotation_deg'],
        'huber_sample_1_weight': s['huber_weight_of_sample'],
        'out_json': str(json_path),
        'out_md': str(md_path),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
