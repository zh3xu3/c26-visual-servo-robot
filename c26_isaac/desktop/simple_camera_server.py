#!/usr/bin/env python3
"""
简易摄像头服务器 - 即插即用版
支持：USB 摄像头 / 树莓派摄像头
"""
import argparse
import cv2
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
import time


class WebHandler(BaseHTTPRequestHandler):
    """HTTP 处理器"""

    camera = None

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            self._serve_html()
        elif self.path == '/frame':
            self._serve_frame()
        else:
            self.send_error(404)

    def _serve_html(self):
        html = '''<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>摄像头监控</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: "Microsoft YaHei", Arial, sans-serif;
            background: #1a1a2e;
            color: #eee;
            display: flex;
            flex-direction: column;
            align-items: center;
            min-height: 100vh;
            padding: 20px;
        }
        h1 { color: #e94560; margin-bottom: 20px; }
        .container {
            max-width: 900px;
            width: 100%;
        }
        .video-box {
            background: #000;
            border: 2px solid #333;
            border-radius: 12px;
            overflow: hidden;
            margin-bottom: 20px;
        }
        img {
            width: 100%;
            height: auto;
            display: block;
        }
        .info {
            background: #16213e;
            padding: 15px;
            border-radius: 8px;
            display: flex;
            justify-content: space-between;
        }
        .status {
            color: #2ecc71;
            font-weight: bold;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎥 实时摄像头监控</h1>
        <div class="video-box">
            <img id="video" src="/frame" alt="Camera Feed">
        </div>
        <div class="info">
            <span>状态: <span class="status" id="status">连接中...</span></span>
            <span id="time"></span>
        </div>
    </div>
    <script>
        function update() {
            document.getElementById('video').src = '/frame?' + Date.now();
            document.getElementById('status').textContent = '● 实时';
            document.getElementById('time').textContent =
                new Date().toLocaleTimeString();
        }
        setInterval(update, 100);  // 10fps
        update();
    </script>
</body>
</html>'''
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode('utf-8'))

    def _serve_frame(self):
        frame = None
        if self.camera:
            ret, frame = self.camera.read()
            if not ret:
                frame = None

        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "No Camera", (200, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (100, 100, 100), 3)

        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

        self.send_response(200)
        self.send_header('Content-Type', 'image/jpeg')
        self.send_header('Content-Length', len(jpeg.tobytes()))
        self.end_headers()
        self.wfile.write(jpeg.tobytes())


def main():
    parser = argparse.ArgumentParser(description='简易摄像头服务器')
    parser.add_argument('--port', type=int, default=8080, help='Web 端口')
    parser.add_argument('--camera', default='0', help='摄像头 (0, 1, /dev/video0)')
    args = parser.parse_args()

    # 初始化摄像头
    try:
        idx = int(args.camera)
        WebHandler.camera = cv2.VideoCapture(idx)
    except ValueError:
        WebHandler.camera = cv2.VideoCapture(args.camera)

    if not WebHandler.camera.isOpened():
        print(f"[ERROR] Cannot open camera: {args.camera}")
        print("\nAvailable cameras:")
        for i in range(10):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"  /dev/video{i}")
                cap.release()
        return

    # 设置分辨率
    WebHandler.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    WebHandler.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # 启动服务器
    server = HTTPServer(('0.0.0.0', args.port), WebHandler)

    print("\n==========================================")
    print("  摄像头服务器已启动")
    print("==========================================")
    print(f"  访问地址: http://localhost:{args.port}")
    print(f"  摄像头: {args.camera}")
    print("==========================================\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n关闭服务器...")
        server.shutdown()
        WebHandler.camera.release()


if __name__ == '__main__':
    main()
