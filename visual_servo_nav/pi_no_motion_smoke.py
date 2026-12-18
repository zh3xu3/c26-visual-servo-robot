"""No-motion Pi smoke check for the dual-mode visual servo package.

Runs entirely without opening a serial device, starting a service, or moving
hardware. It answers one question: does this package import cleanly, load the
frozen L detector, refuse to arm, and hold the final-settle gate on the target
host?

Usage (on the Pi, no motion, no device access):

    /home/zh3/c26_deploy/validation/v16-20261027-r2/venv/bin/python \
        -B -m visual_servo_nav.pi_no_motion_smoke \
        --package-root /home/zh3/c26_deploy/validation/v16-20261027-r2/arm64/package

Exit codes: 0 all checks passed, 1 a check failed, 2 the environment lacks a
required input.
"""
import argparse
import importlib
import json
import platform
import sys
from pathlib import Path

CHECKS = []


def check(name):
    def wrap(fn):
        CHECKS.append((name, fn))
        return fn
    return wrap


@check('python_version')
def _python_version():
    info = sys.version_info
    if info < (3, 9):
        raise AssertionError(f'python {info.major}.{info.minor} is too old')
    return f'{info.major}.{info.minor}.{info.micro} on {platform.machine()}'


@check('package_imports')
def _package_imports():
    modules = ['visual_servo_nav.config', 'visual_servo_nav.dual_mode',
               'visual_servo_nav.dual_mode_cli', 'visual_servo_nav.stopping',
               'visual_servo_nav.obstacles', 'visual_servo_nav.sources',
               'visual_servo_nav.pi_openmv_bridge']
    for name in modules:
        importlib.import_module(name)
    return f'{len(modules)} modules import'


@check('frozen_grasp_detector')
def _frozen_detector(root):
    from visual_alignment.onnx_detection import OnnxCubeDetector
    runtime = Path(root) / 'runtime.json'
    if not runtime.is_file():
        raise FileNotFoundError(f'runtime.json not found at {runtime}')
    detector = OnnxCubeDetector.from_config(runtime)
    return f'L detector sha256={detector.sha256[:16]}…'


@check('uncalibrated_config_refuses_arming')
def _refuses_arming(root):
    from visual_servo_nav.config import load_config
    from visual_servo_nav.dual_mode import DualModeConfig, DualModeCoordinator
    config_path = Path(root).parent / 'visual_servo_config.json'
    if not config_path.is_file():
        config_path = Path(__file__).resolve().parents[1] / 'visual_servo_config.json'
    config = load_config(config_path)
    try:
        DualModeCoordinator(config, DualModeConfig(), None, motion_enabled=True)
    except ValueError as exc:
        return f'refused as designed: {exc}'
    raise AssertionError('an uncalibrated config was allowed to arm')


@check('armed_cli_entrypoint_is_blocked')
def _armed_cli_blocked():
    from visual_servo_nav import dual_mode_cli
    args = dual_mode_cli.build_parser().parse_args([
        '--search-runtime', 's.json', '--grasp-runtime', 'g.json',
        '--armed', '--port', '/dev/serial/by-id/verified',
        '--obstacle-guard', '--scan', 'live://scan',
        '--require-stillstand', '--feedback', 'live://wheel',
    ])
    try:
        dual_mode_cli.run(args)
    except SystemExit as exc:
        return f'blocked as designed: {exc}'
    raise AssertionError('the armed entrypoint did not block')


@check('final_settle_gate_holds_arrival')
def _settle_gate():
    from visual_servo_nav import stopping
    clock = stopping.COMMON_CLOCK

    def sample(captured, seq, speeds=(0, 0, 0, 0)):
        return {'captured_at': captured, 'wheel_speeds': list(speeds),
                'age_s': 0.0, 'seq': seq, 'clock': clock}

    gate = stopping.PostZeroStopGate(required_samples=3, max_speed=0.01)
    gate.arm(0.0)
    assert gate.update(sample(0.1, 1), received_at=0.12) is False
    assert gate.update(sample(0.2, 2), received_at=0.22) is False
    assert gate.update(sample(0.3, 3), received_at=0.32) is True
    # Moving wheels never confirm, and a pre-zero sample is rejected outright.
    moving = stopping.PostZeroStopGate(required_samples=1, max_speed=0.01)
    moving.arm(0.0)
    assert moving.update(sample(0.1, 1, speeds=(0.05, 0, 0, 0)),
                         received_at=0.12) is False
    pre_zero = stopping.PostZeroStopGate(required_samples=1, max_speed=0.01)
    pre_zero.arm(1.0)
    try:
        pre_zero.update(sample(0.5, 1), received_at=1.02)
    except ValueError:
        pass
    else:
        raise AssertionError('the settle gate accepted pre-zero evidence')
    # Queued evidence: captured before zero, received after it, must not count.
    queued = stopping.PostZeroStopGate(required_samples=1, max_speed=0.01)
    queued.arm(1.0)
    try:
        queued.update(sample(0.85, 1), received_at=1.02)
    except ValueError:
        pass
    else:
        raise AssertionError('the settle gate rebased queued pre-zero evidence')
    # An undeclared/foreign clock fails closed rather than being self-aligned.
    for clock_name in (None, 'wheel', 'wall'):
        foreign = stopping.PostZeroStopGate(required_samples=1, max_speed=0.01)
        foreign.arm(0.0)
        payload = sample(0.1, 1)
        if clock_name is None:
            payload.pop('clock')
        else:
            payload['clock'] = clock_name
        try:
            foreign.update(payload, received_at=0.12)
        except ValueError:
            continue
        raise AssertionError(f'the settle gate accepted clock {clock_name!r}')
    return ('gate holds before proof, rejects pre-zero/queued evidence '
            'and refuses untrusted clocks')


@check('live_producer_report')
def _live_report():
    from visual_servo_nav.dual_mode_cli import live_producer_availability
    report = live_producer_availability()
    if report['scan']['available'] or report['wheel_feedback']['available']:
        raise AssertionError('this build should report no live producers')
    return 'no live scan / wheel-feedback producer is available (expected)'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--package-root', required=True,
                        help='deployed package directory containing runtime.json')
    args = parser.parse_args(argv)
    root = Path(args.package_root)
    if not root.is_dir():
        print(json.dumps({'status': 'missing-input', 'package_root': str(root)}))
        return 2

    results, failures = [], 0
    for name, fn in CHECKS:
        try:
            detail = fn(root) if fn.__code__.co_argcount else fn()
            results.append({'check': name, 'ok': True, 'detail': detail})
        except Exception as exc:
            failures += 1
            results.append({'check': name, 'ok': False,
                            'detail': f'{exc.__class__.__name__}: {exc}'})
    report = {'status': 'passed' if not failures else 'failed',
              'failures': failures, 'checks': results,
              'motion_enabled': False, 'serial_opened': False,
              'services_started': False}
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
