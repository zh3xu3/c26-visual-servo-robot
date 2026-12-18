"""The fixed module catalogue.

The web UI can only address the modules declared here. There is deliberately no
place to put a command, a path, an arbitrary host or an arbitrary port: every
action resolves through this manifest, which is why a refused request cannot
turn into a shell call.

``host`` records where the deployed service actually listens. The 8092 camera
producer binds loopback; the already-deployed 8097 capture page binds the Pi's
Tailscale address. Both are *local* to the Pi; the hub still only exposes 8100.
"""
from dataclasses import dataclass

HUB_PORT = 8100
HUB_BIND = '127.0.0.1'
HUB_UNIT = 'c26-test-hub.service'
PI_ADDRESS = '100.97.4.90'

LOOPBACK = '127.0.0.1'

#: ``kind`` meanings
#:   managed  - started/stopped through a pinned ``systemctl --user`` unit
#:   external - an already-deployed service the hub only reads and links to
#:   embedded - served by the hub process itself (no separate port)
@dataclass(frozen=True)
class Module:
    id: str
    port: int
    path: str
    title: str
    kind: str
    unit: str | None
    health: str | None
    summary: str
    host: str = LOOPBACK


MODULES = (
    Module('camera', 8092, 'camera', '相机与采图', 'external', None, '/status',
           '固定 640x480 取流：实际尺寸、帧 ID、帧龄与故障'),
    Module('capture', 8097, 'capture', '连续采图', 'external', None, '/status',
           '已部署的 640x480 采图页，保留既有落盘数据', host=PI_ADDRESS),
    Module('chassis', 8099, 'chassis', '轮组测试', 'managed',
           'c26-test-chassis.service', '/state',
           '假串口六方向点动与停止；不打开真实串口'),
    Module('detector', 8098, 'detector', '识别模型', 'managed',
           'c26-test-detector.service', '/status',
           'VGA 帧 INTER_AREA 缩到 320x240 后跑冻结检测器'),
    Module('arm', 8101, 'arm', '机械臂回放', 'managed',
           'c26-test-arm.service', '/status',
           'S2 五轴 ONNX 数值对齐与 15 Hz 离线回放'),
    Module('stress', 8102, 'stress', 'Pi 压力测试', 'managed',
           'c26-test-stress.service', '/status',
           '固定回放输入，30 秒 / 5 分钟单任务压测'),
    Module('diagnostics', 8100, 'diagnostics', '板端诊断', 'embedded', None, None,
           '磁盘、模型文件、OpenMV/STM32 与反馈接入（只读）'),
)

_BY_ID = {module.id: module for module in MODULES}
MANAGED_IDS = tuple(m.id for m in MODULES if m.kind == 'managed')
EXTERNAL_IDS = tuple(m.id for m in MODULES if m.kind == 'external')
MODULE_IDS = tuple(m.id for m in MODULES)


def module(module_id):
    """Resolve one catalogue entry. Anything else is refused, never guessed."""
    if not isinstance(module_id, str) or module_id not in _BY_ID:
        raise ValueError(f'unknown module: {module_id!r}')
    return _BY_ID[module_id]


def home_url(host=HUB_BIND, port=HUB_PORT):
    return f'http://{host}:{port}/'


def module_url(module_id, host=HUB_BIND, port=HUB_PORT):
    return f'http://{host}:{port}/tests/{module(module_id).path}/'


def public_manifest():
    return [
        {'id': m.id, 'port': m.port, 'path': m.path, 'title': m.title,
         'kind': m.kind, 'unit': m.unit, 'summary': m.summary, 'host': m.host}
        for m in MODULES
    ]
