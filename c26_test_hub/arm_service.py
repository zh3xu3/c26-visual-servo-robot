"""Standalone arm replay service (loopback 8101)."""
import argparse
from pathlib import Path

from .arm_replay import ArmReplayService
from .module_http import ModuleServer

PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>C26 机械臂回放</title></head><body>
<h1>机械臂回放服务</h1><p>只能通过总控 8100 使用；本端口仅回环。</p>
<p><a href="/status">/status</a></p></body></html>"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8101)
    parser.add_argument('--root', required=True)
    parser.add_argument('--python', default=None)
    parser.add_argument('--reports', default=None)
    args = parser.parse_args(argv)
    if args.host != '127.0.0.1':
        raise SystemExit('the arm service must bind loopback only')
    service = ArmReplayService(root=args.root, python=args.python,
                               reports=Path(args.reports) if args.reports else None)
    server = ModuleServer(port=args.port, page=PAGE, routes={
        ('GET', '/status'): service.status,
        ('POST', '/run'): lambda body=None: service.run(
            ticks=(body or {}).get('ticks', 300),
            threads=(body or {}).get('threads', 2)),
    })
    return server.serve_forever()


if __name__ == '__main__':
    raise SystemExit(main())
