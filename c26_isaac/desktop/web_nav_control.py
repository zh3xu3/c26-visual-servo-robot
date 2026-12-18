#!/usr/bin/env python3
"""
C26 Web Navigation Control — 交互式视觉导航控制台

功能：
1. 实时摄像头画面（从树莓派获取）
2. 机械臂视角调整（点击预设位置）
3. 点击画面选择导航目标
4. 自动导航到目标位置

启动：
  # 台式机运行（需要先启动 LocateAnything 服务器）
  python web_nav_control.py --port 8080 --rpi-host 100.74.244.29

  # 浏览器访问
  http://localhost:8080
"""
import argparse
import base64
import json
import socket
import struct
import threading
import time
from http.server import HTTPServer, ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import io

import numpy as np

# ===== 配置 =====

# 机械臂预设视角（PWM 值）
ARM_PRESETS = {
    'forward': [1500, 1500, 1500, 1500, 1500, 1500],  # 正前方
    'down': [1500, 1800, 1800, 1500, 1500, 1500],      # 看地面
    'up': [1500, 1200, 1200, 1500, 1500, 1500],        # 看上方
    'left': [1200, 1500, 1500, 1500, 1500, 1500],      # 看左边
    'right': [1800, 1500, 1500, 1500, 1500, 1500],     # 看右边
}

# 视觉检测服务器
DETECT_SERVER = "localhost:5555"


class RobotController:
    """机器人控制器 - 通过 TCP 与树莓派通信"""

    def __init__(self, rpi_host, rpi_port=8081):
        self.rpi_host = rpi_host
        self.rpi_port = rpi_port
        self._sock = None
        self._lock = threading.Lock()

    def connect(self):
        """连接树莓派控制服务"""
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(5.0)
            self._sock.connect((self.rpi_host, self.rpi_port))
            print(f"[Robot] Connected to {self.rpi_host}:{self.rpi_port}")
            return True
        except Exception as e:
            print(f"[Robot] Connection failed: {e}")
            self._sock = None
            return False

    def send_command(self, cmd: dict) -> dict:
        """发送命令到树莓派"""
        with self._lock:
            if self._sock is None:
                if not self.connect():
                    return {"success": False, "error": "Not connected"}
            try:
                data = json.dumps(cmd).encode('utf-8')
                self._sock.sendall(struct.pack('>I', len(data)) + data)
                # 接收响应
                len_bytes = self._recv_exact(4)
                length = struct.unpack('>I', len_bytes)[0]
                resp_bytes = self._recv_exact(length)
                return json.loads(resp_bytes.decode('utf-8'))
            except Exception as e:
                print(f"[Robot] Error: {e}")
                self._sock = None
                return {"success": False, "error": str(e)}

    def _recv_exact(self, n: int) -> bytes:
        data = b""
        while len(data) < n:
            chunk = self._sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("Socket closed")
            data += chunk
        return data

    def set_arm_preset(self, preset_name: str) -> dict:
        """设置机械臂预设姿态"""
        if preset_name not in ARM_PRESETS:
            return {"success": False, "error": f"Unknown preset: {preset_name}"}
        return self.send_command({
            "type": "arm_preset",
            "pwms": ARM_PRESETS[preset_name]
        })

    def set_arm_pwm(self, channel: int, pwm: int) -> dict:
        """设置单个舵机 PWM"""
        return self.send_command({
            "type": "arm_pwm",
            "channel": channel,
            "pwm": pwm
        })

    def navigate_to(self, x: float, y: float) -> dict:
        """导航到目标位置（相对坐标）"""
        return self.send_command({
            "type": "navigate",
            "goal_x": x,
            "goal_y": y
        })

    def stop(self) -> dict:
        """停止所有动作"""
        return self.send_command({"type": "stop"})

    def auto_search(self, target: str) -> dict:
        """自动旋转搜索目标"""
        return self.send_command({
            "type": "auto_search",
            "target": target
        })

    def get_camera_frame(self) -> bytes:
        """获取摄像头画面（JPEG）"""
        resp = self.send_command({"type": "get_frame"})
        if resp.get("success") and resp.get("frame"):
            return base64.b64decode(resp["frame"])
        return None


class DetectClient:
    """LocateAnything 检测客户端"""

    def __init__(self, server_addr: str):
        if ':' in server_addr:
            host, port = server_addr.rsplit(':', 1)
            self.host = host
            self.port = int(port)
        else:
            self.host = server_addr
            self.port = 5555
        self._sock = None
        self._lock = threading.Lock()

    def connect(self):
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(10.0)
            self._sock.connect((self.host, self.port))
            print(f"[Detect] Connected to {self.host}:{self.port}")
            return True
        except Exception as e:
            print(f"[Detect] Connection failed: {e}")
            self._sock = None
            return False

    def detect(self, image_b64: str, target: str) -> dict:
        """发送检测请求"""
        with self._lock:
            if self._sock is None:
                if not self.connect():
                    return {"found": False, "error": "Not connected"}
            try:
                req = {"target": target, "image_base64": image_b64}
                data = json.dumps(req).encode('utf-8')
                self._sock.sendall(struct.pack('>I', len(data)) + data)
                len_bytes = self._recv_exact(4)
                length = struct.unpack('>I', len_bytes)[0]
                resp_bytes = self._recv_exact(length)
                return json.loads(resp_bytes.decode('utf-8'))
            except Exception as e:
                print(f"[Detect] Error: {e}")
                self._sock = None
                return {"found": False, "error": str(e)}

    def _recv_exact(self, n: int) -> bytes:
        data = b""
        while len(data) < n:
            chunk = self._sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("Socket closed")
            data += chunk
        return data


class WebNavHandler(BaseHTTPRequestHandler):
    """HTTP 请求处理器"""

    robot = None
    detector = None
    current_frame = None
    _last_frame_time = 0
    current_target = "red cup"
    nav_status = {"navigating": False, "target": None}
    _frame_lock = threading.Lock()
    _detect_result = None  # 最新检测结果 {bbox, center, found}
    _detect_overlay_frame = None  # 带检测框的帧
    _detect_overlay_lock = threading.Lock()

    @classmethod
    def _background_frame_fetcher(cls):
        """后台线程：持续从 RPi 获取最新帧，放入缓存（失败时保留旧帧，不闪烁）"""
        delay = 0.05
        max_delay = 5.0
        empty_count = 0
        while True:
            if cls.robot:
                try:
                    frame = cls.robot.get_camera_frame()
                    if frame:
                        with cls._frame_lock:
                            cls.current_frame = frame
                            cls._last_frame_time = time.time()
                        delay = 0.05
                        empty_count = 0
                    else:
                        empty_count += 1
                        if empty_count > 10:
                            delay = min(delay * 1.5, max_delay)
                except Exception as e:
                    # 失败后每隔几秒打印一次，但不清空帧缓存
                    if empty_count == 1:
                        print(f"[FrameCache] Error: {e} (keeping last frame)")
                    delay = min(delay * 2, max_delay)
                    empty_count += 1
            time.sleep(delay)

    def log_message(self, format, *args):
        """禁用默认日志"""
        pass

    def do_GET(self):
        """处理 GET 请求"""
        parsed = urlparse(self.path)
        path = parsed.path

        if path == '/' or path == '/index.html':
            self._serve_html()
        elif path == '/video_feed':
            self._serve_video_feed()
        elif path == '/status':
            self._serve_status()
        elif path == '/frame':
            self._serve_frame()
        else:
            self.send_error(404)

    def do_POST(self):
        """处理 POST 请求"""
        parsed = urlparse(self.path)
        path = parsed.path

        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length) if content_length > 0 else b''

        try:
            data = json.loads(body) if body else {}
        except:
            data = {}

        if path == '/api/arm_preset':
            self._handle_arm_preset(data)
        elif path == '/api/arm_pwm':
            self._handle_arm_pwm(data)
        elif path == '/api/navigate':
            self._handle_navigate(data)
        elif path == '/api/stop':
            self._handle_stop()
        elif path == '/api/detect':
            self._handle_detect(data)
        elif path == '/api/set_target':
            self._handle_set_target(data)
        elif path == '/api/auto_search':
            self._handle_auto_search()
        else:
            self.send_error(404)

    def _serve_html(self):
        """提供主页 HTML"""
        html = '''<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>C26 视觉导航控制台</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: "Microsoft YaHei", Arial, sans-serif; background: #1a1a2e; color: #eee; }
        .container { display: flex; height: 100vh; }
        .left-panel { flex: 1; padding: 20px; display: flex; flex-direction: column; }
        .right-panel { width: 320px; padding: 20px; background: #16213e; overflow-y: auto; }

        h1 { color: #e94560; margin-bottom: 20px; font-size: 1.5em; }
        h2 { color: #e94560; margin: 15px 0 10px; font-size: 1.1em; }

        .video-container {
            position: relative;
            background: #000;
            border: 2px solid #333;
            border-radius: 8px;
            overflow: hidden;
            cursor: crosshair;
        }
        .video-container img {
            width: 100%;
            height: auto;
            display: block;
        }
        .click-marker {
            position: absolute;
            width: 20px;
            height: 20px;
            background: #e94560;
            border: 2px solid #fff;
            border-radius: 50%;
            transform: translate(-50%, -50%);
            pointer-events: none;
            display: none;
            z-index: 10;
        }

        .controls { margin-top: 15px; }

        .btn {
            padding: 10px 16px;
            margin: 4px;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 14px;
            font-weight: bold;
            transition: all 0.2s;
        }
        .btn:hover { transform: scale(1.05); }
        .btn-primary { background: #e94560; color: white; }
        .btn-secondary { background: #533483; color: white; }
        .btn-danger { background: #c23616; color: white; }
        .btn-success { background: #27ae60; color: white; }
        .btn-warning { background: #f39c12; color: #333; }
        .btn-big { padding: 15px 24px; font-size: 16px; width: 100%; margin: 8px 0; }

        .btn-group { display: flex; flex-wrap: wrap; gap: 5px; margin: 10px 0; }

        .status-box {
            background: #0f3460;
            padding: 15px;
            border-radius: 8px;
            margin: 10px 0;
        }
        .status-box .label { color: #888; font-size: 0.9em; }
        .status-box .value { color: #e94560; font-size: 1.2em; font-weight: bold; }

        .target-input {
            width: 100%;
            padding: 12px;
            background: #0f3460;
            border: 2px solid #533483;
            border-radius: 6px;
            color: #eee;
            font-size: 16px;
            margin: 10px 0;
        }
        .target-input:focus {
            outline: none;
            border-color: #e94560;
        }

        .slider-group { margin: 10px 0; }
        .slider-group label { display: block; margin-bottom: 5px; color: #888; }
        .slider-group input[type="range"] { width: 100%; }

        .log-box {
            background: #0a0a1a;
            padding: 10px;
            border-radius: 4px;
            height: 150px;
            overflow-y: auto;
            font-family: monospace;
            font-size: 12px;
            margin-top: 10px;
        }
        .log-entry { margin: 2px 0; }
        .log-info { color: #3498db; }
        .log-success { color: #2ecc71; }
        .log-error { color: #e74c3c; }
        .log-warn { color: #f39c12; }

        .search-overlay {
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(233, 69, 96, 0.3);
            display: none;
            justify-content: center;
            align-items: center;
            z-index: 20;
        }
        .search-overlay.active { display: flex; }
        .search-text {
            background: rgba(0,0,0,0.8);
            padding: 20px 40px;
            border-radius: 10px;
            font-size: 24px;
            color: #fff;
            animation: pulse 1.5s infinite;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }

        .quick-targets {
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            margin: 10px 0;
        }
        .quick-target {
            padding: 6px 12px;
            background: #0f3460;
            border: 1px solid #533483;
            border-radius: 20px;
            cursor: pointer;
            font-size: 13px;
            transition: all 0.2s;
        }
        .quick-target:hover {
            background: #e94560;
            border-color: #e94560;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="left-panel">
            <h1>🎯 C26 视觉导航控制台</h1>

            <div class="video-container" id="videoContainer">
                <img id="videoFeed" src="/video_feed" alt="Camera Feed" style="background: #111;">
                <div class="click-marker" id="clickMarker"></div>
                <div class="search-overlay" id="searchOverlay">
                    <div class="search-text">🔍 自动搜索中...</div>
                </div>
            </div>

            <div class="controls">
                <h2>🎮 视角控制</h2>
                <div class="btn-group">
                    <button class="btn btn-primary" onclick="armPreset('forward')">⬆ 正前方</button>
                    <button class="btn btn-primary" onclick="armPreset('down')">⬇ 看地面</button>
                    <button class="btn btn-primary" onclick="armPreset('up')">⬆ 看上方</button>
                    <button class="btn btn-primary" onclick="armPreset('left')">⬅ 看左边</button>
                    <button class="btn btn-primary" onclick="armPreset('right')">➡ 看右边</button>
                </div>
            </div>
        </div>

        <div class="right-panel">
            <h2>🎯 目标设置</h2>
            <input type="text" class="target-input" id="targetInput" value="红色杯子" placeholder="输入中文目标描述...">
            <button class="btn btn-primary btn-big" onclick="setTarget()">✅ 设置目标</button>

            <h3 style="color:#888; margin-top:10px;">快速选择：</h3>
            <div class="quick-targets">
                <span class="quick-target" onclick="quickTarget('红色杯子')">红色杯子</span>
                <span class="quick-target" onclick="quickTarget('蓝色方块')">蓝色方块</span>
                <span class="quick-target" onclick="quickTarget('绿色瓶子')">绿色瓶子</span>
                <span class="quick-target" onclick="quickTarget('手机')">手机</span>
                <span class="quick-target" onclick="quickTarget('书本')">书本</span>
                <span class="quick-target" onclick="quickTarget('遥控器')">遥控器</span>
            </div>

            <div class="status-box">
                <div class="label">当前目标</div>
                <div class="value" id="currentTarget">红色杯子</div>
            </div>

            <h2>🚀 自动搜索</h2>
            <button class="btn btn-warning btn-big" onclick="autoSearch()">🔄 自动旋转搜索并导航</button>
            <button class="btn btn-success btn-big" onclick="detectTarget()">🔍 单次检测</button>
            <button class="btn btn-danger btn-big" onclick="stopAll()">⏹ 紧急停止</button>

            <div class="status-box">
                <div class="label">系统状态</div>
                <div class="value" id="navStatus">待命</div>
            </div>

            <div class="status-box">
                <div class="label">点击坐标</div>
                <div class="value" id="clickCoords">-</div>
            </div>

            <h2>🦾 机械臂微调</h2>
            <div class="slider-group">
                <label>底座 (CH0): <span id="ch0Val">1500</span></label>
                <input type="range" min="500" max="2500" value="1500" id="ch0" oninput="updatePWM(0)">
            </div>
            <div class="slider-group">
                <label>大臂 (CH1): <span id="ch1Val">1500</span></label>
                <input type="range" min="500" max="2500" value="1500" id="ch1" oninput="updatePWM(1)">
            </div>
            <div class="slider-group">
                <label>小臂 (CH2): <span id="ch2Val">1500</span></label>
                <input type="range" min="500" max="2500" value="1500" id="ch2" oninput="updatePWM(2)">
            </div>

            <h2>📋 操作日志</h2>
            <div class="log-box" id="logBox"></div>
        </div>
    </div>

    <script>
        const videoContainer = document.getElementById('videoContainer');
        const clickMarker = document.getElementById('clickMarker');
        const searchOverlay = document.getElementById('searchOverlay');
        const logBox = document.getElementById('logBox');
        let isSearching = false;

        // 点击视频选择目标
        videoContainer.addEventListener('click', function(e) {
            if (isSearching) return;  // 搜索中禁止点击

            const rect = this.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            const relX = x / rect.width;
            const relY = y / rect.height;

            // 显示标记
            clickMarker.style.left = x + 'px';
            clickMarker.style.top = y + 'px';
            clickMarker.style.display = 'block';

            // 更新坐标显示
            document.getElementById('clickCoords').textContent =
                `(${(relX * 100).toFixed(1)}%, ${(relY * 100).toFixed(1)}%)`;

            // 计算导航目标（像素坐标转相对坐标）
            // 假设摄像头视野 60°，目标在画面上方 = 前方
            const goalX = (0.5 - relY) * 3.0;  // 前后，画面上方=前方
            const goalY = (0.5 - relX) * 3.0;  // 左右，画面左侧=左侧

            log(`📍 点击位置: (${(relX * 100).toFixed(1)}%, ${(relY * 100).toFixed(1)}%)`, 'info');
            log(`🎯 计算目标: (${goalX.toFixed(2)}m, ${goalY.toFixed(2)}m)`, 'info');

            // 发送导航命令
            navigateTo(goalX, goalY);
        });

        // 日志函数
        function log(msg, type = 'info') {
            const entry = document.createElement('div');
            entry.className = `log-entry log-${type}`;
            entry.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
            logBox.appendChild(entry);
            logBox.scrollTop = logBox.scrollHeight;
        }

        // API 调用函数
        async function apiCall(endpoint, data = {}) {
            try {
                const resp = await fetch(endpoint, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(data)
                });
                const result = await resp.json();
                if (!result.success) {
                    log(`❌ ${endpoint}: ${result.error || '失败'}`, 'error');
                }
                return result;
            } catch (e) {
                log(`❌ Error: ${e.message}`, 'error');
                return {success: false, error: e.message};
            }
        }

        // 快捷目标选择
        function quickTarget(target) {
            document.getElementById('targetInput').value = target;
            setTarget();
        }

        function armPreset(preset) {
            log(`🦾 机械臂姿态: ${preset}`, 'info');
            apiCall('/api/arm_preset', {preset: preset});
        }

        function updatePWM(ch) {
            const val = document.getElementById(`ch${ch}`).value;
            document.getElementById(`ch${ch}Val`).textContent = val;
            apiCall('/api/arm_pwm', {channel: ch, pwm: parseInt(val)});
        }

        function setTarget() {
            const target = document.getElementById('targetInput').value;
            document.getElementById('currentTarget').textContent = target;
            log(`🎯 目标设置: ${target}`, 'success');
            apiCall('/api/set_target', {target: target});
        }

        function detectTarget() {
            log('🔍 开始检测目标...', 'info');
            // 直接 fetch 来获取并显示检测结果
            fetch('/api/detect', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: '{}'
            })
            .then(r => r.json())
            .then(result => {
                if (result.found && result.bbox) {
                    const bbox = result.bbox;
                    const cx = ((bbox[0] + bbox[2])/2 * 100).toFixed(1);
                    const cy = ((bbox[1] + bbox[3])/2 * 100).toFixed(1);
                    log(`✅ 检测到「${document.getElementById('currentTarget').textContent}」在 (${cx}%, ${cy}%)`, 'success');
                    document.getElementById('navStatus').textContent = `已检测到 (${cx}%, ${cy}%)`;
                    // 后台已经在画面上叠加了检测框（MJPEG 流会显示 3 秒）
                } else if (result.error) {
                    log(`❌ 检测失败: ${result.error}`, 'error');
                } else {
                    log(`❌ 未检测到「${document.getElementById('currentTarget').textContent}」`, 'error');
                    document.getElementById('navStatus').textContent = '未检测到目标';
                }
            })
            .catch(e => {
                log(`❌ 检测错误: ${e.message}`, 'error');
            });
        }

        // 自动旋转搜索功能
        async function autoSearch() {
            if (isSearching) {
                log('⚠️ 搜索已在进行中', 'warn');
                return;
            }

            isSearching = true;
            searchOverlay.classList.add('active');
            document.getElementById('navStatus').textContent = '自动搜索中...';
            log('🔄 开始自动旋转搜索...', 'success');

            try {
                // 发送自动搜索命令
                const result = await apiCall('/api/auto_search');

                if (result.success) {
                    if (result.found) {
                        log(`✅ 找到目标！位置: (${result.x.toFixed(2)}m, ${result.y.toFixed(2)}m)`, 'success');
                        log('🚀 开始导航到目标...', 'success');
                        document.getElementById('navStatus').textContent =
                            `导航中 (${result.x.toFixed(1)}m, ${result.y.toFixed(1)}m)`;
                    } else {
                        log('❌ 未找到目标，请调整视角或更换目标', 'error');
                        document.getElementById('navStatus').textContent = '未找到目标';
                    }
                } else {
                    log(`❌ 搜索失败: ${result.error}`, 'error');
                    document.getElementById('navStatus'].textContent = '搜索失败';
                }
            } catch (e) {
                log(`❌ 搜索异常: ${e.message}`, 'error');
            } finally {
                isSearching = false;
                searchOverlay.classList.remove('active');
            }
        }

        function navigateTo(x, y) {
            document.getElementById('navStatus').textContent = `导航中 (${x.toFixed(1)}m, ${y.toFixed(1)}m)`;
            log(`🚀 开始导航: (${x.toFixed(2)}m, ${y.toFixed(2)}m)`, 'success');
            apiCall('/api/navigate', {x: x, y: y});
        }

        function stopAll() {
            isSearching = false;
            searchOverlay.classList.remove('active');
            document.getElementById('navStatus').textContent = '已停止';
            log('⏹ 紧急停止', 'error');
            apiCall('/api/stop');
        }

        // 定期更新状态
        setInterval(async () => {
            try {
                const resp = await fetch('/status');
                const status = await resp.json();
                if (status.nav_status && !isSearching) {
                    document.getElementById('navStatus').textContent =
                        status.nav_status.navigating ?
                        `导航中 (${status.nav_status.target[0].toFixed(1)}m, ${status.nav_status.target[1].toFixed(1)}m)` :
                        '待命';
                }
            } catch (e) {}
        }, 2000);

        // 初始化日志
        log('🎮 Web 控制台已启动', 'success');
        log('📝 支持中文目标输入（如：红色杯子、手机、书本）', 'info');
        log('👆 点击摄像头画面手动选择目标', 'info');
        log('🔄 点击「自动旋转搜索」让小车自动寻找目标', 'info');

        // MJPEG 视频流（通过 /video_feed 持续推送帧）
        // 浏览器自动处理帧刷新，无需 polling
        // 若连接断开，自动重连
        const videoFeed = document.getElementById('videoFeed');
        videoFeed.addEventListener('error', function() {
            console.log('Video feed lost, retrying in 1s...');
            setTimeout(() => {
                videoFeed.src = '/video_feed?' + new Date().getTime();
            }, 1000);
        });
    </script>
</body>
</html>'''
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode('utf-8'))

    def _serve_video_feed(self):
        """提供 MJPEG 视频流（固定 10fps，断连时保留最后一帧，不闪烁）"""
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        self.end_headers()

        while True:
            # 优先发送检测叠加帧（检测后短暂显示框），否则发普通帧
            with WebNavHandler._detect_overlay_lock:
                overlay = WebNavHandler._detect_overlay_frame
                if overlay is not None:
                    frame = overlay
                else:
                    with self._frame_lock:
                        frame = self.current_frame

            if frame is None:
                frame = self._generate_test_frame()

            # 检测环境光亮度
            try:
                import io
                from PIL import Image
                import numpy as np
                img = Image.open(io.BytesIO(frame)).convert('RGB')
                avg_brightness = np.array(img).mean()
                if avg_brightness < 10:
                    # 画面太暗，添加提示
                    from PIL import ImageDraw
                    draw = ImageDraw.Draw(img)
                    draw.text((10, 10), "⚠️ 暗光环境 - 请开灯", fill="red")
                    buf = io.BytesIO()
                    img.save(buf, format='JPEG', quality=85)
                    frame = buf.getvalue()
            except:
                pass

            try:
                self.wfile.write(b'--frame\r\n')
                self.wfile.write(b'Content-Type: image/jpeg\r\n')
                self.wfile.write(f'Content-Length: {len(frame)}\r\n'.encode())
                self.wfile.write(b'\r\n')
                self.wfile.write(frame)
                self.wfile.write(b'\r\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                break
            time.sleep(0.1)  # 固定 10fps

    def _serve_frame(self):
        """提供单帧 JPEG（无缓存）"""
        frame = self._get_frame()
        if frame:
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', len(frame))
            self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Expires', '0')
            self.end_headers()
            self.wfile.write(frame)
        else:
            self.send_error(503, "No frame available")

    def _serve_status(self):
        """提供状态 JSON"""
        status = {
            "nav_status": self.nav_status,
            "current_target": self.current_target,
        }
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(status).encode('utf-8'))

    def _get_frame(self):
        """获取最新缓存的摄像头画面（后台线程持续更新）"""
        with self._frame_lock:
            if self.current_frame is not None:
                return self.current_frame
        # 没有缓存帧时返回测试图
        return self._generate_test_frame()

    def _generate_test_frame(self):
        """生成测试画面（服务器未连接时）"""
        from PIL import Image, ImageDraw
        img = Image.new('RGB', (640, 480), (30, 30, 50))
        draw = ImageDraw.Draw(img)
        draw.text((200, 200), "Waiting for camera...", fill=(100, 100, 100))
        draw.text((200, 230), "Connect RPi to see feed", fill=(80, 80, 80))
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=70)
        return buf.getvalue()

    def _handle_arm_preset(self, data):
        """处理机械臂预设姿态"""
        preset = data.get('preset', 'forward')
        if self.robot:
            result = self.robot.set_arm_preset(preset)
        else:
            result = {"success": False, "error": "Robot not connected"}
        self._send_json(result)

    def _handle_arm_pwm(self, data):
        """处理单个舵机 PWM"""
        channel = data.get('channel', 0)
        pwm = data.get('pwm', 1500)
        if self.robot:
            result = self.robot.set_arm_pwm(channel, pwm)
        else:
            result = {"success": False, "error": "Robot not connected"}
        self._send_json(result)

    def _handle_navigate(self, data):
        """处理导航命令"""
        x = data.get('x', 0)
        y = data.get('y', 0)
        self.nav_status = {"navigating": True, "target": [x, y]}
        if self.robot:
            result = self.robot.navigate_to(x, y)
        else:
            result = {"success": False, "error": "Robot not connected"}
        self._send_json(result)

    def _handle_stop(self):
        """处理停止命令"""
        self.nav_status = {"navigating": False, "target": None}
        if self.robot:
            result = self.robot.stop()
        else:
            result = {"success": True, "message": "Stopped (no robot connected)"}
        self._send_json(result)

    def _handle_detect(self, data):
        """处理检测请求，返回结果并在画面上叠加检测框"""
        if not self.detector:
            self._send_json({"success": False, "error": "Detector not connected"})
            return

        frame = self._get_frame()
        if not frame:
            self._send_json({"success": False, "error": "No frame"})
            return

        # 检测
        import base64
        frame_b64 = base64.b64encode(frame).decode('ascii')
        result = self.detector.detect(frame_b64, self.current_target)

        # 如果找到目标，在帧上画框并缓存为叠加帧
        if result.get("found") and result.get("bbox"):
            try:
                from PIL import Image, ImageDraw
                import io
                img = Image.open(io.BytesIO(frame)).convert('RGB')
                w, h = img.size
                bbox = result["bbox"]
                x1 = int(bbox[0] * w)
                y1 = int(bbox[1] * h)
                x2 = int(bbox[2] * w)
                y2 = int(bbox[3] * h)

                draw = ImageDraw.Draw(img)
                draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill="red")
                label = f"{self.current_target} ({result.get('confidence', 0):.2f})"
                draw.text((x1, y1 - 20), label, fill="lime")

                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=85)
                overlay_jpeg = buf.getvalue()

                with WebNavHandler._detect_overlay_lock:
                    WebNavHandler._detect_overlay_frame = overlay_jpeg

                def _clear_overlay():
                    time.sleep(3)
                    with WebNavHandler._detect_overlay_lock:
                        WebNavHandler._detect_overlay_frame = None
                threading.Thread(target=_clear_overlay, daemon=True).start()

                print(f"[Detect] Found '{self.current_target}' at "
                      f"({x1},{y1})-({x2},{y2}) in {w}x{h} frame")
            except Exception as e:
                print(f"[Detect] Overlay error: {e}")

        result["success"] = result.get("found", False)
        self._send_json(result)

    def _handle_set_target(self, data):
        """设置检测目标"""
        self.current_target = data.get('target', 'red cup')
        self._send_json({"success": True, "target": self.current_target})

    def _handle_auto_search(self):
        """处理自动旋转搜索请求"""
        if self.robot:
            result = self.robot.auto_search(self.current_target)
        else:
            # 模拟模式：返回未连接
            result = {"success": False, "error": "Robot not connected", "found": False}
        self._send_json(result)

    def _send_json(self, data):
        """发送 JSON 响应"""
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description='C26 Web Navigation Control')
    parser.add_argument('--port', type=int, default=8080, help='Web server port')
    parser.add_argument('--rpi-host', default='100.74.244.29', help='RPi hostname/IP')
    parser.add_argument('--rpi-port', type=int, default=8081, help='RPi control port')
    parser.add_argument('--detect-server', default='localhost:5555', help='Detection server')
    args = parser.parse_args()

    # 初始化控制器
    WebNavHandler.robot = RobotController(args.rpi_host, args.rpi_port)
    WebNavHandler.detector = DetectClient(args.detect_server)

    # 启动后台帧获取线程
    fetcher = threading.Thread(target=WebNavHandler._background_frame_fetcher, daemon=True)
    fetcher.start()
    time.sleep(0.5)  # 等待第一帧

    # 启动 Web 服务器
    server = ThreadingHTTPServer(('0.0.0.0', args.port), WebNavHandler)
    print(f"============================================")
    print(f"  C26 Web Navigation Control")
    print(f"============================================")
    print(f"  Web UI:    http://localhost:{args.port}")
    print(f"  RPi:       {args.rpi_host}:{args.rpi_port}")
    print(f"  Detect:    {args.detect_server}")
    print(f"")
    print(f"  点击摄像头画面选择导航目标")
    print(f"  机械臂控制: 使用右侧面板")
    print(f"============================================")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == '__main__':
    main()
