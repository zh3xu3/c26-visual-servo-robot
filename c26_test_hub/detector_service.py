"""Standalone detector service (loopback 8098).

Replaces the legacy 8098 process, which depended on the old camera protocol. This
one reads the deployed fixed 640x480 stream, area-resamples it, and runs the
already-qualified frozen 320 detector.
"""
import argparse

from .detector import DetectorService
from .module_http import ModuleServer

PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>C26 识别模型</title></head><body>
<h1>识别模型服务</h1><p>只能通过总控 8100 使用；本端口仅回环。</p>
<p><a href="/status">/status</a></p></body></html>"""


def build(*, runtime, search640_runtime=None, grasp320_runtime=None, source=None,
          prefetch=True):
    if type(prefetch) is not bool:
        raise ValueError('prefetch must be a boolean')
    from visual_alignment.onnx_detection import OnnxCubeDetector
    if source is None:
        from visual_servo_nav.sources import FixedVgaFrameSource
        source = FixedVgaFrameSource(base='http://127.0.0.1:8092', expected_rotation=180)
    return DetectorService(
        runtime_path=runtime, source=source,
        detector_factory=lambda config: OnnxCubeDetector.from_config(str(runtime)),
        search640_runtime=search640_runtime,
        grasp320_runtime=grasp320_runtime,
        prefetch=prefetch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8098)
    parser.add_argument('--runtime', required=True)
    parser.add_argument('--search640-runtime', default=None)
    parser.add_argument('--grasp320-runtime', default=None)
    args = parser.parse_args(argv)
    if args.host != '127.0.0.1':
        raise SystemExit('the detector service must bind loopback only')
    service = build(runtime=args.runtime, search640_runtime=args.search640_runtime,
                    grasp320_runtime=args.grasp320_runtime)
    server = ModuleServer(port=args.port, page=PAGE, routes={
        ('GET', '/status'): service.status,
        ('GET', '/detect'): service.detect,
        ('POST', '/detect'): lambda body=None: service.detect(
            model=(body or {}).get('model')),
    })
    try:
        return server.serve_forever()
    finally:
        service.close()


if __name__ == '__main__':
    raise SystemExit(main())
