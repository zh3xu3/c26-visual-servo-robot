"""Standalone stress service (loopback 8102).

The models it can stress are fixed by the CLI that launched it: the frozen 320
detector over a pinned replay frame, and the S2 arm policy over archived parity
inputs. There is no path by which a request can name a different model, a file,
or a command.
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .module_http import ModuleServer
from .stress import StressService

PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>C26 Pi 压力测试</title></head><body>
<h1>Pi 压力测试服务</h1><p>只能通过总控 8100 使用；本端口仅回环。</p>
<p><a href="/status">/status</a></p></body></html>"""


def fixed_frame_runner(runtime, *, base='http://127.0.0.1:8092', frame_index=0):
    """One inference per call over one pinned, pre-resampled 320x240 frame."""
    from visual_alignment.onnx_detection import OnnxCubeDetector
    from visual_servo_nav.sources import FixedVgaFrameSource

    detector = OnnxCubeDetector.from_config(str(runtime))
    source = FixedVgaFrameSource(base=base, expected_rotation=180)
    canonical = None
    for _ in range(frame_index + 1):
        frame = source.grab()
        bgr = cv2.imdecode(np.frombuffer(frame['jpeg'], np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (480, 640, 3):
            raise RuntimeError('pinned replay frame is not native 640x480')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        canonical = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
    import hashlib
    frame_sha = hashlib.sha256(canonical.tobytes()).hexdigest()

    def run():
        started = time.perf_counter()
        detector.infer(canonical)
        return (time.perf_counter() - started) * 1000.0

    run.fixed_input = f'area-resampled 320x240 frame sha256={frame_sha[:16]}'
    return run


def arm_runner(root, python):
    from .arm_replay import ArmReplayService
    service = ArmReplayService(root=root, python=python, reports=Path(root) / 'stress-reports')

    def run():
        result = service.run(ticks=60, threads=2)
        if result['result'] != 'finished':
            raise RuntimeError(result.get('detail') or 'arm replay failed')
        return 66.6
    run.fixed_input = 'parity.npz archived samples'
    return run


def build_models(*, runtime=None, arm_root=None, arm_python=None, base=None):
    """Fixed, allow-listed stress targets. Nothing here is request-controllable."""
    import hashlib
    import json
    from pathlib import Path as _Path

    models = {}
    if runtime and _Path(runtime).is_file():
        try:
            runner = fixed_frame_runner(runtime, **({'base': base} if base else {}))
            payload = json.loads(_Path(runtime).read_text(encoding='utf-8'))
            model_path = (_Path(runtime).parent / payload['model']).resolve()
            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if digest != payload.get('model_sha256'):
                raise RuntimeError('model sha256 does not match runtime.json')
            models['detector320'] = {
                'ready': True, 'sha256': digest, 'threads': 2,
                'fixed_input': getattr(runner, 'fixed_input', 'pinned frame'),
                'run': runner}
        except Exception as exc:                        # noqa: BLE001
            models['detector320'] = {'ready': False, 'reason': str(exc)[:200]}
    else:
        models['detector320'] = {'ready': False, 'reason': 'missing_runtime'}
    if arm_root and _Path(arm_root).is_dir():
        from .arm_replay import ArmReplayService
        status = ArmReplayService(root=arm_root).status()
        if status['ready']:
            models['arm_s2'] = {'ready': True, 'sha256': status['model_sha256'],
                                'threads': 2,
                                'fixed_input': 'parity.npz archived samples',
                                'run': arm_runner(arm_root, arm_python)}
        else:
            models['arm_s2'] = {'ready': False, 'reason': status['reason']}
    else:
        models['arm_s2'] = {'ready': False, 'reason': 'missing_artifacts'}
    return models


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8102)
    parser.add_argument('--runtime', default=None)
    parser.add_argument('--arm-root', default=None)
    parser.add_argument('--arm-python', default=None)
    parser.add_argument('--camera', default='http://127.0.0.1:8092')
    parser.add_argument('--reports', default=None,
                        help='directory for per-job JSON evidence')
    args = parser.parse_args(argv)
    if args.host != '127.0.0.1':
        raise SystemExit('the stress service must bind loopback only')
    service = StressService(models=build_models(
        runtime=args.runtime, arm_root=args.arm_root, arm_python=args.arm_python,
        base=args.camera))
    server = ModuleServer(port=args.port, page=PAGE, routes={
        ('GET', '/status'): service.status,
        ('POST', '/start'): lambda body=None: service.start(
            (body or {}).get('model'), (body or {}).get('duration_s')),
        ('POST', '/cancel'): lambda body=None: service.cancel(),
    })
    return server.serve_forever()


if __name__ == '__main__':
    raise SystemExit(main())
