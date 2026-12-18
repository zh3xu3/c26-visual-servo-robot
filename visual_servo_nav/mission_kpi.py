"""Fail-safe Mission Blackbox KPI logger for C26 autonomous grasp missions.

Terminal missions (``DONE`` / ``FAULT_STOP`` / ``ESTOP_LOCKED``) are appended as
one JSON object per line (UTF-8 JSONL).  All disk I/O is strictly best-effort:
an unwritable path, corrupt log line, or serialization edge case must never
raise into mission execution or a read-only HTTP handler.
"""
from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import threading


TERMINAL_STATES = ('DONE', 'FAULT_STOP', 'ESTOP_LOCKED')

RECORD_FIELDS = (
    'timestamp_iso',
    'mode',
    'color',
    'solver',
    'state',
    'fault_reason',
    'total_duration_s',
    'stage_durations_s',
    'cubes_completed',
    'grasp_retries',
    'hardware_writes',
    'id4_commanded',
    'grasp_xy_mm',
    'theta_deg',
    'orbit_used',
    'grasp_x_offset_mm',
    'grasp_y_offset_mm',
    'final_odometry',
    'verify_reason',
)
CSV_FIELDS = RECORD_FIELDS

DEFAULT_KPI_LOG_PATH = Path(
    os.environ.get(
        'C26_MISSION_KPI_LOG',
        os.environ.get('C26_KPI_LOG_PATH', str(Path.home() / '.c26' / 'mission_kpi.jsonl')),
    )
)


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _finite_float(value, default=None):
    if value is None or isinstance(value, bool):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def _round_float(value, digits=3, default=None):
    out = _finite_float(value, None)
    if out is None:
        return default
    return round(out, digits)


def _as_int(value, default=0, *, minimum=0):
    if isinstance(value, bool) or value is None:
        return default
    try:
        out = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, out)


def _as_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


def _clean_text(value):
    if value is None:
        return None
    if hasattr(value, 'value') and isinstance(value.value, str):
        value = value.value
    text = str(value).strip()
    return text or None


def _json_sanitize(value, _depth=0):
    """Convert arbitrary values into strict JSON-safe primitives (no NaN/Inf)."""
    if _depth > 10:
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {
            str(key): _json_sanitize(val, _depth + 1)
            for key, val in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_sanitize(val, _depth + 1) for val in value]
    if hasattr(value, 'item'):
        try:
            return _json_sanitize(value.item(), _depth + 1)
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def _extract_xy(value):
    if isinstance(value, dict):
        x = _finite_float(value.get('x'))
        y = _finite_float(value.get('y'))
        if x is not None and y is not None:
            return [round(x, 3), round(y, 3)]
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        x = _finite_float(value[0])
        y = _finite_float(value[1])
        if x is not None and y is not None:
            return [round(x, 3), round(y, 3)]
    return None


def derive_stage_durations(history, total_duration_s=0.0):
    """Derive per-state elapsed seconds from controller transition ``history[]``."""
    try:
        entries = []
        if isinstance(history, (list, tuple)):
            for row in history:
                if not isinstance(row, dict):
                    continue
                state = _clean_text(row.get('to') or row.get('state') or row.get('stage'))
                if not state:
                    continue
                t = _finite_float(row.get('t'), 0.0)
                entries.append((max(0.0, t), state))
        total = max(0.0, _finite_float(total_duration_s, 0.0) or 0.0)
        totals = {}
        for idx, (start, state) in enumerate(entries):
            if idx + 1 < len(entries):
                end = entries[idx + 1][0]
                if end < start:
                    end = start
            else:
                end = max(start, total)
            duration = max(0.0, end - start)
            totals[state] = totals.get(state, 0.0) + duration
        return {state: round(value, 3) for state, value in totals.items()}
    except Exception:  # noqa: BLE001 - KPI derivation must never raise
        return {}


def build_kpi_record(snapshot, *, timestamp_iso=None):
    """Normalize one terminal controller snapshot into the blackbox schema.

    Returns ``None`` when ``snapshot`` is not a terminal mission mapping.
    """
    if not isinstance(snapshot, dict):
        return None
    try:
        state = _clean_text(snapshot.get('state')) or ''
        if state not in TERMINAL_STATES:
            return None
        config = snapshot.get('config') if isinstance(snapshot.get('config'), dict) else {}
        best = snapshot.get('best_cube') if isinstance(snapshot.get('best_cube'), dict) else {}
        history = snapshot.get('history') if isinstance(snapshot.get('history'), list) else []

        ts = _clean_text(timestamp_iso) or _clean_text(snapshot.get('timestamp_iso')) or _now_iso()
        mode = _clean_text(snapshot.get('mode')) or _clean_text(config.get('mode')) or 'unknown'
        color = _clean_text(snapshot.get('color')) or _clean_text(config.get('color')) or 'any'
        solver = _clean_text(snapshot.get('solver')) or _clean_text(config.get('solver')) or 'analytic_ik'

        total = _finite_float(snapshot.get('total_duration_s'))
        if total is None:
            total = _finite_float(snapshot.get('duration_s'))
        if total is None:
            total = _finite_float(snapshot.get('elapsed_s'))
        if total is None:
            history_times = [
                _finite_float(row.get('t'))
                for row in history if isinstance(row, dict)
            ]
            history_times = [t for t in history_times if t is not None]
            total = max(history_times) if history_times else 0.0
        total = round(max(0.0, float(total)), 3)

        explicit_stages = snapshot.get('stage_durations_s')
        if history:
            stages = derive_stage_durations(history, total)
        elif isinstance(explicit_stages, dict):
            stages = {}
            for key, val in explicit_stages.items():
                fval = _finite_float(val)
                if fval is not None and fval >= 0.0:
                    stages[str(key)] = round(fval, 3)
        else:
            stages = {}

        grasp_xy = _extract_xy(snapshot.get('grasp_xy_mm'))
        if grasp_xy is None:
            grasp_xy = _extract_xy(snapshot.get('last_grasp_xy_mm'))
        if grasp_xy is None:
            grasp_xy = _extract_xy(snapshot.get('grasp_center_xy_mm'))
        if grasp_xy is None:
            grasp_xy = _extract_xy(best.get('center_xy_mm'))
        if grasp_xy is None:
            grasp_xy = _extract_xy(snapshot.get('locked_target_xy_mm'))

        theta_raw = snapshot.get('theta_deg')
        if theta_raw is None:
            theta_raw = snapshot.get('grasp_theta_deg')
        if theta_raw is None:
            theta_raw = best.get('theta_deg')
        theta = _round_float(theta_raw, 3)

        if isinstance(snapshot.get('orbit_used'), bool):
            orbit_used = bool(snapshot.get('orbit_used'))
        elif snapshot.get('orbit_used') is not None:
            orbit_used = _as_bool(snapshot.get('orbit_used'))
        else:
            texts = [
                snapshot.get('last_detail'),
                snapshot.get('detail'),
                snapshot.get('verify_reason'),
            ]
            last_verify = snapshot.get('last_verify')
            if isinstance(last_verify, dict):
                texts.append(last_verify.get('reason'))
            elif last_verify is not None:
                texts.append(last_verify)
            for row in history:
                if isinstance(row, dict):
                    texts.extend((row.get('reason'), row.get('detail'), row.get('to')))
            orbit_used = any(
                'orbit' in str(text).lower()
                for text in texts if text is not None
            ) or _as_bool(snapshot.get('orbiting')) or _as_bool(snapshot.get('used_orbit'))

        odom = snapshot.get('final_odometry')
        if odom is None:
            odom = snapshot.get('odometry')
        final_odometry = _json_sanitize(odom) if odom is not None else None
        if final_odometry is not None and not isinstance(final_odometry, (dict, list)):
            final_odometry = None

        verify_reason = snapshot.get('verify_reason')
        if verify_reason is None:
            last_verify = snapshot.get('last_verify')
            if isinstance(last_verify, dict):
                verify_reason = last_verify.get('reason')
            elif last_verify is not None:
                verify_reason = last_verify
        verify_reason = _clean_text(verify_reason)

        offset_x = _finite_float(snapshot.get('grasp_x_offset_mm'))
        if offset_x is None:
            offset_x = _finite_float(config.get('grasp_x_offset_mm'), 0.0)
        offset_y = _finite_float(snapshot.get('grasp_y_offset_mm'))
        if offset_y is None:
            offset_y = _finite_float(config.get('grasp_y_offset_mm'), 0.0)

        record = {
            'timestamp_iso': ts,
            'mode': mode,
            'color': color,
            'solver': solver,
            'state': state,
            'fault_reason': _clean_text(snapshot.get('fault_reason')),
            'total_duration_s': total,
            'stage_durations_s': stages,
            'cubes_completed': _as_int(snapshot.get('cubes_completed'), 0),
            'grasp_retries': _as_int(snapshot.get('grasp_retries'), 0),
            'hardware_writes': _as_int(snapshot.get('hardware_writes'), 0),
            'id4_commanded': _as_bool(snapshot.get('id4_commanded'), False),
            'grasp_xy_mm': grasp_xy,
            'theta_deg': theta,
            'orbit_used': bool(orbit_used),
            'grasp_x_offset_mm': round(float(offset_x), 3),
            'grasp_y_offset_mm': round(float(offset_y), 3),
            'final_odometry': final_odometry,
            'verify_reason': verify_reason,
        }
        return _json_sanitize(record)
    except Exception:  # noqa: BLE001 - blackbox schema conversion is fail-safe
        return None


def _empty_summary():
    return {
        'total_runs': 0,
        'real_runs': 0,
        'success_count': 0,
        'success_rate': 0.0,
        'avg_duration_s': 0.0,
        'avg_retries': 0.0,
        'solver_breakdown': {},
        'recent_runs': [],
    }


class MissionKpiStore:
    """Thread-safe, fail-safe JSONL mission blackbox store.

    ``path=None`` resolves to :data:`DEFAULT_KPI_LOG_PATH` (persistent by default).
    Use :meth:`in_memory` for hermetic/in-memory stores that never touch disk.
    """

    def __init__(self, path=None, *, log_path=None, max_records=None):
        selected = log_path if log_path is not None else path
        if selected is None:
            selected = DEFAULT_KPI_LOG_PATH
        if selected is False or selected == '':
            self.path = None
        else:
            try:
                self.path = Path(selected)
            except (TypeError, ValueError):
                self.path = None
        self.log_path = self.path
        self.max_records = None if max_records is None else _as_int(max_records, 0)
        self._lock = threading.RLock()
        self._records = []
        self.last_io_error = None
        self._load_safely()

    @classmethod
    def in_memory(cls, *, max_records=None):
        return cls(False, max_records=max_records)

    def _load_safely(self):
        if self.path is None:
            return
        try:
            if not self.path.is_file():
                return
            text = self.path.read_text(encoding='utf-8')
        except Exception as exc:  # noqa: BLE001
            self.last_io_error = f'{type(exc).__name__}: {exc}'
            return
        try:
            loaded = []
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except Exception:  # noqa: BLE001 - skip corrupt blackbox lines
                    continue
                if not isinstance(raw, dict):
                    continue
                rec = build_kpi_record(raw)
                if rec is not None:
                    loaded.append(rec)
            with self._lock:
                self._records = loaded
                self._trim_memory_locked()
        except Exception as exc:  # noqa: BLE001
            self.last_io_error = f'{type(exc).__name__}: {exc}'

    def _trim_memory_locked(self):
        if self.max_records is not None and self.max_records > 0 \
                and len(self._records) > self.max_records:
            self._records = self._records[-self.max_records:]

    def _append_line_safely(self, line):
        if self.path is None:
            return True
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8', newline='\n') as fh:
                fh.write(line + '\n')
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except (OSError, ValueError):
                    pass
            return True
        except Exception as exc:  # noqa: BLE001 - disk failure must never break mission
            self.last_io_error = f'{type(exc).__name__}: {exc}'
            return False

    def record(self, snapshot=None, **overrides):
        """Append one terminal mission snapshot. Never raises; returns record or None."""
        try:
            if snapshot is None:
                payload = dict(overrides)
            elif isinstance(snapshot, dict):
                payload = dict(snapshot)
                if overrides:
                    payload.update(overrides)
            else:
                return None
            rec = build_kpi_record(payload)
            if rec is None:
                return None
            with self._lock:
                self._records.append(rec)
                self._trim_memory_locked()
                try:
                    line = json.dumps(
                        rec, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                except Exception as exc:  # noqa: BLE001
                    self.last_io_error = f'{type(exc).__name__}: {exc}'
                    return rec
                self._append_line_safely(line)
            return copy.deepcopy(rec)
        except Exception as exc:  # noqa: BLE001
            self.last_io_error = f'{type(exc).__name__}: {exc}'
            return None

    append = record
    record_mission = record
    log = record

    def summary(self, limit=15):
        """Return aggregate KPIs over all valid runs plus recent newest-first runs."""
        try:
            limit_int = int(limit)
        except (TypeError, ValueError):
            limit_int = 15
        limit_int = max(0, limit_int)
        try:
            with self._lock:
                records = [copy.deepcopy(r) for r in self._records]
            total = len(records)
            if total == 0:
                return _empty_summary()
            real_runs = sum(1 for r in records if r.get('mode') != 'dry_run')
            success_count = sum(1 for r in records if r.get('state') == 'DONE')
            durations = []
            retries = []
            solvers = {}
            for rec in records:
                dur = _finite_float(rec.get('total_duration_s'))
                if dur is not None:
                    durations.append(max(0.0, dur))
                retry_val = _finite_float(rec.get('grasp_retries'))
                retries.append(max(0.0, retry_val) if retry_val is not None else 0.0)
                solver = _clean_text(rec.get('solver')) or 'unknown'
                solvers[solver] = solvers.get(solver, 0) + 1
            recent = list(reversed(records[-limit_int:])) if limit_int > 0 else []
            return {
                'total_runs': total,
                'real_runs': real_runs,
                'success_count': success_count,
                'success_rate': round(success_count * 100.0 / total, 2),
                'avg_duration_s': round(sum(durations) / len(durations), 2) if durations else 0.0,
                'avg_retries': round(sum(retries) / len(retries), 2) if retries else 0.0,
                'solver_breakdown': dict(sorted(solvers.items())),
                'recent_runs': recent,
            }
        except Exception as exc:  # noqa: BLE001
            self.last_io_error = f'{type(exc).__name__}: {exc}'
            return _empty_summary()

    def recent(self, limit=15):
        return self.summary(limit=limit).get('recent_runs', [])

    def export_csv(self):
        """Return clean UTF-8 CSV (header + all rows, nested values as JSON)."""
        try:
            with self._lock:
                records = [copy.deepcopy(r) for r in self._records]
            out = io.StringIO(newline='')
            writer = csv.DictWriter(
                out, fieldnames=list(RECORD_FIELDS), lineterminator='\n',
                extrasaction='ignore')
            writer.writeheader()
            for rec in records:
                row = {}
                for field in RECORD_FIELDS:
                    val = rec.get(field)
                    if val is None:
                        row[field] = ''
                    elif isinstance(val, (dict, list)):
                        row[field] = json.dumps(
                            _json_sanitize(val), ensure_ascii=False,
                            sort_keys=True, separators=(',', ':'))
                    elif isinstance(val, bool):
                        row[field] = 'true' if val else 'false'
                    else:
                        row[field] = val
                writer.writerow(row)
            return out.getvalue()
        except Exception as exc:  # noqa: BLE001
            self.last_io_error = f'{type(exc).__name__}: {exc}'
            return ','.join(RECORD_FIELDS) + '\n'

    def export_csv_bytes(self):
        return self.export_csv().encode('utf-8')

    def __len__(self):
        with self._lock:
            return len(self._records)
