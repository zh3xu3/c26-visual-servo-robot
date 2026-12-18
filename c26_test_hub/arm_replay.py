"""Arm replay panel around the deployed S2 verification bundle.

The bundle at ``~/c26_deploy/validation/s2-ff-target-20261120-r1`` already ships
the ONNX policy, the archived parity tensors and ``verify.py``. This panel never
reimplements that math: it hash-verifies the bundle, shells out to the pinned
script with a bounded tick/thread count, and keeps the JSON it produced.
"""
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

JOINTS = ['base_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_pitch', 'wrist_roll']
LOOP_HZ = 15
DEFAULT_TICKS = 300
MIN_TICKS, MAX_TICKS = 30, 3000
REQUIRED = ('s2_ff_target.onnx', 'parity.npz', 'verify.py', 'five_dof_arm.py',
            'SHA256SUMS.json')


class ReplayUnavailable(RuntimeError):
    def __init__(self, reason, detail):
        super().__init__(f'{reason}: {detail}')
        self.reason = reason
        self.detail = detail


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ArmReplayService:
    def __init__(self, *, root, runner=None, reports=None, python=None,
                 clock=time.monotonic):
        self.root = Path(root)
        self.reports = Path(reports) if reports else self.root / 'reports'
        self._runner = runner or self._subprocess
        self.python = python
        self.clock = clock
        self._lock = threading.Lock()
        self._last = None
        self._running = False
        self._probe = self._probe_bundle()

    # --- readiness ----------------------------------------------------
    def _probe_bundle(self):
        missing = [name for name in REQUIRED if not (self.root / name).is_file()]
        if missing:
            return {'ready': False, 'reason': 'missing_artifacts',
                    'missing': missing, 'detail': ', '.join(missing)}
        try:
            manifest = json.loads((self.root / 'SHA256SUMS.json').read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            return {'ready': False, 'reason': 'bad_manifest', 'missing': [],
                    'detail': str(exc)}
        if not isinstance(manifest, dict) or not manifest:
            return {'ready': False, 'reason': 'bad_manifest', 'missing': [],
                    'detail': 'SHA256SUMS.json is not a mapping'}
        for name, digest in manifest.items():
            path = (self.root / name).resolve()
            if not path.is_relative_to(self.root.resolve()):
                return {'ready': False, 'reason': 'artifact_hash_mismatch',
                        'missing': [], 'detail': f'{name} escapes the bundle'}
            if not path.is_file():
                return {'ready': False, 'reason': 'missing_artifacts',
                        'missing': [name], 'detail': name}
            if _sha256(path) != digest:
                return {'ready': False, 'reason': 'artifact_hash_mismatch',
                        'missing': [], 'detail': f'{name} sha256 mismatch'}
        return {'ready': True, 'reason': None, 'missing': [], 'detail': None,
                'model_sha256': _sha256(self.root / 's2_ff_target.onnx')}

    def status(self):
        probe = self._probe
        return {
            'module': 'arm',
            'ready': probe['ready'],
            'reason': probe['reason'],
            'detail': probe['detail'],
            'missing': probe['missing'],
            'root': str(self.root),
            'model_sha256': probe.get('model_sha256'),
            'joints': list(JOINTS),
            'loop_hz': LOOP_HZ,
            'ticks': DEFAULT_TICKS,
            'last_run': self._last,
            'running': self._running,
            'scope': 'archived inputs and measured-pose IK residual; offline replay only',
            'motion_enabled': False,
            'hardware_io': False,
        }

    # --- execution ----------------------------------------------------
    def run(self, *, ticks=DEFAULT_TICKS, threads=2):
        if type(ticks) is not int or not MIN_TICKS <= ticks <= MAX_TICKS:
            raise ValueError(f'ticks must be an integer {MIN_TICKS}..{MAX_TICKS}')
        if type(threads) is not int or not 1 <= threads <= 64:
            raise ValueError('threads must be an integer 1..64')
        with self._lock:
            if not self._probe['ready']:
                raise ReplayUnavailable(self._probe['reason'], self._probe['detail'] or '')
            if self._running:
                return {'result': 'busy', 'state': 'running'}
            self._running = True
            self.reports.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
            out = self.reports / f'arm-replay-{stamp}.json'
            argv = self._argv(out, ticks, threads)
            try:
                result = self._runner(argv, timeout=180)
            finally:
                self._running = False
            returncode = getattr(result, 'returncode', 1)
            stderr = (getattr(result, 'stderr', '') or '').strip()
            report = None
            if out.is_file():
                try:
                    report = json.loads(out.read_text(encoding='utf-8'))
                except (OSError, json.JSONDecodeError):
                    report = None
            if returncode != 0 or report is None:
                self._last = {
                    'result': 'failed', 'detail': stderr or 'replay exited nonzero',
                    'returncode': returncode, 'report': str(out),
                    'started_utc': stamp,
                }
                return {'result': 'failed', 'detail': self._last['detail'],
                        'returncode': returncode, 'report': str(out)}
            paced = report.get('paced_offline_replay') or {}
            self._last = {
                'result': 'finished',
                'passed': bool(report.get('passed')),
                'returncode': returncode,
                'report': str(out),
                'started_utc': stamp,
                'parity': report.get('parity'),
                'inference': report.get('inference'),
                'loop_hz': paced.get('loop_hz'),
                'deadline_misses': paced.get('deadline_misses'),
                'period_ms': paced.get('period_ms'),
                'max_abs_diff': paced.get('max_abs_diff'),
                'five_axis': {'joints': list(JOINTS), 'loop_hz': LOOP_HZ},
                'machine': report.get('machine'),
                'hardware_qualified': bool(report.get('hardware_qualified')),
            }
            return {'result': 'finished', 'passed': self._last['passed'],
                    'report': str(out),
                    'loop_hz': paced.get('loop_hz'),
                    'deadline_misses': paced.get('deadline_misses')}

    def _argv(self, out, ticks, threads):
        return [self.python or 'python3', '-B', str(self.root / 'verify.py'),
                '--threads', str(threads), '--ticks', str(ticks), '--json', str(out)]

    def _subprocess(self, argv, timeout=None):
        return subprocess.run(list(argv), capture_output=True, text=True,
                              timeout=timeout or 180, cwd=str(self.root), check=False)
