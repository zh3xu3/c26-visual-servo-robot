"""Fixed-VGA (640x480) dataset capture CLI and web page reading from 127.0.0.1:8092.

Reads the already-deployed fixed-VGA stream via ``FixedVgaFrameSource`` without
touching the OpenMV serial port or calling ``/mode``. Every saved JPEG is
verified to decode as native 640x480 before writing to disk.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time

import cv2
import numpy as np

from .sources import FixedVgaFrameSource

EXPECTED_W, EXPECTED_H = 640, 480
SAFE_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
VALID_TAGS = ('red', 'blue', 'both', 'empty', 'untagged')

INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>C26 固定 640×480 数据集采集</title>
<style>
:root{color-scheme:dark;font:15px system-ui;background:#101821;color:#eef5f9}
*{box-sizing:border-box}body{max-width:1080px;margin:auto;padding:20px}
h1{font-size:1.6rem;margin:.2em 0 .4em}p{color:#adbdc9;margin:.3em 0}
.grid{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(260px,1fr);gap:18px;margin-top:14px}
.card{background:#192531;border:1px solid #344655;border-radius:12px;padding:16px}
img{width:100%;aspect-ratio:4/3;display:block;background:#080f16;border-radius:8px;object-fit:contain}
label{display:block;margin-top:10px;color:#c9d7e0;font-size:.9rem}
input,select,button{width:100%;margin-top:5px;padding:10px;border-radius:8px;border:1px solid #4c6276;background:#122030;color:#eef5f9;font:inherit}
button{cursor:pointer;font-weight:600;background:#1f6f5b;border-color:#2b997e}
button.secondary{background:#23384d;border-color:#4c6276}
button.stop{background:#7d2a2a;border-color:#b34444}
.row{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:12px}
.meta{font-family:ui-monospace,monospace;font-size:.85rem;color:#83e6d2;margin-top:10px;white-space:pre-wrap}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<h1>C26 固定 640×480 数据集采集</h1>
<p>直接读取本机 <code>127.0.0.1:8092</code> 固定 VGA 流 · 不切分辨率 · 无电机运动（motion_enabled=false）</p>
<div class="grid">
  <section class="card">
    <img id="preview" alt="640x480 实时画面">
    <div id="meta" class="meta">等待 640×480 画面…</div>
  </section>
  <section class="card">
    <label for="session">会话目录名（训练集与 holdout 请分开命名）</label>
    <input id="session" value="train_20261123">
    <label for="tag">当前拍摄标签</label>
    <select id="tag">
      <option value="red">red（仅红块）</option>
      <option value="blue">blue（仅蓝块）</option>
      <option value="both">both（红蓝同框）</option>
      <option value="empty">empty（纯空场/杂物负样本）</option>
    </select>
    <label for="interval">间隔连拍周期（秒）</label>
    <select id="interval">
      <option value="1.0">1.0 秒</option>
      <option value="1.5" selected>1.5 秒</option>
      <option value="2.0">2.0 秒</option>
    </select>
    <div class="row">
      <button id="snap">单张拍摄</button>
      <button id="auto" class="secondary">开始间隔连拍</button>
    </div>
    <div id="log" class="meta">已保存：0 张</div>
  </section>
</div>
<script>
const $ = id => document.getElementById(id);
let timer = null, count = 0, lastUrl = null;
async function refreshStatus() {
  try {
    const st = await (await fetch('/status', {cache:'no-store'})).json();
    $('meta').textContent = st.ok
      ? `尺寸 ${st.width}x${st.height} | frame_id=${st.frame_id} | 帧龄 ${(st.age_s*1000).toFixed(0)} ms | 已拍 ${st.total_saved} 张`
      : `相机异常: ${st.error}`;
  } catch (e) {
    $('meta').textContent = '连接失败: ' + e.message;
  }
}
async function frameLoop() {
  try {
    const r = await fetch('/frame?t=' + Date.now(), {cache:'no-store'});
    if (r.ok) {
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const prev = lastUrl;
      lastUrl = url;
      $('preview').onload = () => { if (prev) URL.revokeObjectURL(prev); };
      $('preview').src = url;
    }
  } catch (_) {}
  await refreshStatus();
  setTimeout(frameLoop, 120);
}
async function captureOne() {
  const body = {session: $('session').value.trim(), tag: $('tag').value};
  try {
    const r = await fetch('/capture', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    const d = await r.json();
    if (!r.ok || !d.ok) throw Error(d.error || '保存失败');
    count += 1;
    const s = d.sample;
    $('log').textContent = `已保存：${count} 张\\n最新：${s.session}/${s.file}\\n尺寸：${s.width}x${s.height} frame_id=${s.frame_id} tag=${s.tag}`;
  } catch (e) {
    $('log').textContent = '保存失败：' + e.message;
  }
}
$('snap').onclick = captureOne;
$('auto').onclick = () => {
  if (timer) {
    clearInterval(timer); timer = null;
    $('auto').textContent = '开始间隔连拍'; $('auto').className = 'secondary';
  } else {
    const ms = Math.round(parseFloat($('interval').value) * 1000);
    captureOne();
    timer = setInterval(captureOne, ms);
    $('auto').textContent = '停止连拍'; $('auto').className = 'stop';
  }
};
frameLoop();
</script>
</body>
</html>
"""


def _validate_session_name(name):
    if not isinstance(name, str) or not SAFE_NAME.match(name) or name in ('.', '..'):
        raise ValueError('session name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}')
    return name


def _verify_native_vga(jpeg):
    if not isinstance(jpeg, (bytes, bytearray)):
        raise ValueError('JPEG bytes required')
    bgr = cv2.imdecode(np.frombuffer(bytes(jpeg), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('undecodable JPEG')
    if bgr.shape != (EXPECTED_H, EXPECTED_W, 3):
        raise ValueError(
            f'expected native {EXPECTED_W}x{EXPECTED_H} JPEG, got {bgr.shape[1]}x{bgr.shape[0]}')
    return bgr.shape[1], bgr.shape[0]


class VgaCaptureStore:
    """Thread-safe fixed-VGA frame reader and verified disk writer."""

    def __init__(self, output_root, source):
        self.output_root = Path(output_root).resolve()
        self.source = source
        self._lock = threading.Lock()
        self._last_frame = None
        self._last_error = None
        self._total_saved = 0

    def latest_frame(self):
        with self._lock:
            try:
                frame = self.source.grab()
                _verify_native_vga(frame['jpeg'])
                self._last_frame = frame
                self._last_error = None
                return frame
            except Exception as exc:
                self._last_error = str(exc) or exc.__class__.__name__
                raise

    def status(self):
        with self._lock:
            if self._last_frame is None:
                return {
                    'ok': False,
                    'error': self._last_error or 'no frame yet',
                    'total_saved': self._total_saved,
                    'motion_enabled': False,
                }
            f = self._last_frame
            return {
                'ok': self._last_error is None,
                'error': self._last_error,
                'width': int(f['width']),
                'height': int(f['height']),
                'rotation_degrees': int(f.get('rotation_degrees', 180)),
                'frame_id': f.get('frame_id'),
                'age_s': float(f.get('age_s', 0.0)),
                'total_saved': self._total_saved,
                'motion_enabled': False,
            }

    def capture_one(self, *, session, tag='untagged'):
        session = _validate_session_name(session)
        if tag not in VALID_TAGS:
            raise ValueError(f'tag must be one of {VALID_TAGS}')

        with self._lock:
            frame = self.source.grab()
            jpeg = bytes(frame['jpeg'])
            w, h = _verify_native_vga(jpeg)
            digest = hashlib.sha256(jpeg).hexdigest()
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
            fid = frame.get('frame_id')
            fname = f'{stamp}_f{fid}_{tag}.jpg' if fid is not None else f'{stamp}_{tag}.jpg'

            session_dir = (self.output_root / session).resolve()
            if not session_dir.is_relative_to(self.output_root):
                raise ValueError('session directory escapes output root')
            session_dir.mkdir(parents=True, exist_ok=True)
            img_path = session_dir / fname
            img_path.write_bytes(jpeg)

            # Re-verify written bytes on disk match native 640x480.
            check = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if check is None or check.shape != (EXPECTED_H, EXPECTED_W, 3):
                img_path.unlink(missing_ok=True)
                raise ValueError('on-disk JPEG verification failed')

            row = {
                'session': session,
                'file': fname,
                'tag': tag,
                'width': w,
                'height': h,
                'bytes': len(jpeg),
                'sha256': digest,
                'frame_id': fid,
                'age_s': float(frame.get('age_s', 0.0)),
                'rotation_degrees': int(frame.get('rotation_degrees', 180)),
                'captured_utc': stamp,
                'motion_enabled': False,
            }
            manifest = session_dir / 'manifest.jsonl'
            with manifest.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                handle.flush()

            self._last_frame = frame
            self._last_error = None
            self._total_saved += 1
            return row


def make_capture_server(store, *, host='127.0.0.1', port=8097):
    page_bytes = INDEX_HTML.encode('utf-8')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, code, payload):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = self.path.split('?', 1)[0]
            if route == '/':
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return
            if route == '/status':
                try:
                    store.latest_frame()
                except Exception:
                    pass
                self._send_json(200, store.status())
                return
            if route == '/frame':
                try:
                    frame = store.latest_frame()
                except Exception as exc:
                    self._send_json(503, {'ok': False, 'error': str(exc)})
                    return
                jpeg = frame['jpeg']
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                return
            self._send_json(404, {'ok': False, 'error': 'not found'})

        def do_POST(self):
            if self.path.split('?', 1)[0] != '/capture':
                self._send_json(404, {'ok': False, 'error': 'not found'})
                return
            length = int(self.headers.get('Content-Length', '0'))
            raw = self.rfile.read(min(length, 2048))
            try:
                body = json.loads(raw.decode('utf-8')) if raw else {}
                session = body.get('session', 'default')
                tag = body.get('tag', 'untagged')
                sample = store.capture_one(session=session, tag=tag)
            except Exception as exc:
                self._send_json(400, {'ok': False, 'error': str(exc)})
                return
            self._send_json(200, {'ok': True, 'sample': sample})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_grab = sub.add_parser('grab', help='capture N verified 640x480 frames from fixed 8092')
    p_grab.add_argument('--base-url', default='http://127.0.0.1:8092')
    p_grab.add_argument('--output-dir', required=True)
    p_grab.add_argument('--session', default='smoke')
    p_grab.add_argument('--tag', choices=VALID_TAGS, default='untagged')
    p_grab.add_argument('--count', type=int, default=1)
    p_grab.add_argument('--interval', type=float, default=0.5)
    p_grab.add_argument('--rotation', type=int, choices=(0, 180), default=180)

    p_serve = sub.add_parser('serve', help='serve 640x480 web capture UI')
    p_serve.add_argument('--base-url', default='http://127.0.0.1:8092')
    p_serve.add_argument('--output-dir', required=True)
    p_serve.add_argument('--host', default='100.97.4.90')
    p_serve.add_argument('--port', type=int, default=8097)
    p_serve.add_argument('--rotation', type=int, choices=(0, 180), default=180)

    args = parser.parse_args(argv)
    source = FixedVgaFrameSource(base=args.base_url, expected_rotation=args.rotation)
    store = VgaCaptureStore(args.output_dir, source)

    if args.cmd == 'grab':
        rows = []
        for i in range(max(1, args.count)):
            rows.append(store.capture_one(session=args.session, tag=args.tag))
            if i + 1 < args.count and args.interval > 0:
                time.sleep(args.interval)
        print(json.dumps({'saved': len(rows), 'samples': rows}, ensure_ascii=False, indent=2))
        return 0

    server = make_capture_server(store, host=args.host, port=args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
