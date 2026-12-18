#!/usr/bin/env python3
"""C26 Web Control — Arm + Camera + LocateAnything + Navigation"""
import sys, time, struct, threading, json, socket, base64, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from c26_isaac.control_link import open_link
sys.path.insert(0, '/home/zh3xu3/c26_deploy')
from http.server import HTTPServer, BaseHTTPRequestHandler
import socketserver
import serial
import cv2
import numpy as np

# ============ Constants ============
SERIAL_PORT = '/dev/ttyUSB1'
NUM_JOINTS = 6
PWM_MIN, PWM_MAX, PWM_CENTER = 500, 2500, 1500

current_frame = None
frame_lock = threading.Lock()
detect_result = None
detect_lock = threading.Lock()
detect_target = ""
la_client = None
ros2_bridge = None
arm = None
cam = None

nav_active = False
nav_status = "idle"
nav_lock = threading.Lock()

fps_val = 0
jpeg_quality = 70
fps_counter = 0
fps_last = time.time()

log_lines = []
log_lock = threading.Lock()
MAX_LOG = 200

def add_log(tag, msg):
    t = time.strftime('%H:%M:%S')
    line = {'time': t, 'tag': tag, 'msg': str(msg)}
    with log_lock:
        log_lines.append(line)
        if len(log_lines) > MAX_LOG:
            log_lines.pop(0)
    print(f'[{tag}] {msg}')

# ============ OpenMV Camera ============
class OpenMVCamera:
    def __init__(self):
        self.ser = None
        self._buf = b''
        self._port = None
        self._last_keepalive = 0
        self._keepalive_interval = 1.0
        self._err_count = 0
        self._max_err_log = 3
        self._reconnect_delay = 1.0
        self._max_reconnect_delay = 10.0
        self._last_reconnect = 0
        port = self.find_openmv()
        if port is None:
            add_log('CAM', 'OpenMV not found - will retry')
            return
        self._connect(port)

    def _connect(self, port):
        try:
            self.ser = serial.Serial(port, 115200, timeout=0.5)
            self.ser.dtr = True
            self.ser.rts = True
            time.sleep(0.5)
            self.ser.read(self.ser.in_waiting)
            self._buf = b''
            self._port = port
            self._err_count = 0
            self._reconnect_delay = 1.0
            add_log('CAM', f'Connected {port}')
        except Exception as e:
            add_log('CAM', f'WARN: {e}')
            self.ser = None

    @staticmethod
    def find_openmv():
        import glob, subprocess
        for port in sorted(glob.glob('/dev/ttyACM*')):
            try:
                r = subprocess.run(['udevadm', 'info', port], capture_output=True, text=True, timeout=2)
                if 'OpenMV' in r.stdout:
                    return port
            except:
                pass
        return None

    def _send_keepalive(self):
        try:
            if self.ser and self.ser.is_open:
                self.ser.write(b'\x00')
                self.ser.flush()
        except:
            pass

    @property
    def is_connected(self):
        return self.ser is not None and self.ser.is_open

    def read_frame(self):
        now = time.time()
        if self.ser is None:
            if now - self._last_reconnect < self._reconnect_delay:
                return None
            self._last_reconnect = now
            port = self.find_openmv()
            if port:
                self._connect(port)
                if self.ser is None:
                    self._reconnect_delay = min(self._reconnect_delay * 1.5, self._max_reconnect_delay)
            return None
        if now - self._last_keepalive > self._keepalive_interval:
            self._last_keepalive = now
            self._send_keepalive()
        try:
            n = self.ser.in_waiting
            if n > 0:
                self._buf += self.ser.read(n)
        except (OSError, serial.SerialException) as e:
            self._err_count += 1
            if self._err_count <= self._max_err_log:
                add_log('CAM', f'WARN: {e}')
            self._close()
            return None
        for _ in range(3):
            idx = self._buf.find(b'\xaa')
            if idx == -1:
                self._buf = b''
                return None
            if len(self._buf) < idx + 5:
                return None
            length = struct.unpack('<I', self._buf[idx+1:idx+5])[0]
            if length < 500 or length > 50000:
                self._buf = self._buf[idx+1:]
                continue
            total = idx + 5 + length
            if len(self._buf) < total:
                return None
            jpeg = self._buf[idx+5:total]
            self._buf = self._buf[total:]
            try:
                arr = np.frombuffer(jpeg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    return frame
            except:
                pass
        return None

    def _close(self):
        try:
            if self.ser:
                self.ser.close()
        except:
            pass
        self.ser = None

# ============ LocateAnything Client ============
class LocateAnythingClient:
    def __init__(self, host='100.120.49.70', port=5555):
        self.host = host
        self.port = port

    @property
    def is_connected(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1.0)
            s.connect((self.host, self.port))
            s.close()
            return True
        except:
            return False

    def detect(self, frame, target):
        try:
            _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            img_b64 = base64.b64encode(buf).decode('ascii')
            req = json.dumps({'target': target, 'image_base64': img_b64}).encode('utf-8')
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(10.0)
            sock.connect((self.host, self.port))
            sock.sendall(struct.pack('>I', len(req)) + req)
            raw_len = b''
            while len(raw_len) < 4:
                chunk = sock.recv(4 - len(raw_len))
                if not chunk:
                    break
                raw_len += chunk
            if len(raw_len) < 4:
                sock.close()
                return None
            msg_len = struct.unpack('>I', raw_len)[0]
            data = b''
            while len(data) < msg_len:
                chunk = sock.recv(min(msg_len - len(data), 4096))
                if not chunk:
                    break
                data += chunk
            sock.close()
            return json.loads(data.decode('utf-8'))
        except Exception as e:
            add_log('LA', f'Error: {e}')
            return None

# ============ Prompt Optimization ============
def optimize_prompt(target: str) -> str:
    t = target.lower().strip()
    color_map = {
        'red': ['small red object', 'red colored item', 'red block', 'red cube'],
        'blue': ['small blue object', 'blue colored item', 'blue block', 'blue cube'],
        'green': ['small green object', 'green colored item', 'green block'],
        'yellow': ['small yellow object', 'yellow colored item', 'yellow block'],
        'orange': ['small orange object', 'orange colored item'],
        'white': ['small white object', 'white item on dark surface'],
        'black': ['small dark object', 'black item on light surface'],
        'pink': ['small pink object', 'pink colored item'],
        'purple': ['small purple object', 'purple colored item'],
    }
    size_hints = {
        'small': ['tiny', 'small', 'little', 'miniature'],
        'big': ['large', 'big', 'huge'],
        'block': ['cube', 'block', 'box', 'square object'],
        'ball': ['sphere', 'ball', 'round object'],
        'cup': ['cup', 'mug', 'drinking vessel'],
        'bottle': ['bottle', 'container', 'cylinder'],
        'pen': ['pen', 'pencil', 'marker', 'writing tool'],
        'phone': ['phone', 'smartphone', 'mobile device'],
        'book': ['book', 'notebook', 'rectangle object'],
        'toy': ['toy', 'figurine', 'small object'],
    }
    prompt_parts = [f"Locate {target} in this image."]
    for color, extras in color_map.items():
        if color in t:
            prompt_parts.append(f"Look carefully for {', '.join(extras[:3])}.")
            break
    for keyword, hints in size_hints.items():
        if keyword in t:
            prompt_parts.append(f"This is a {', '.join(hints[:2])} object.")
            break
    prompt_parts.append(f"Return the bounding box of the {target}.")
    return " ".join(prompt_parts)

# ============ OpenCV Color Detection ============
def detect_color_block(frame, color='red'):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    ranges = {
        'red':    [([0,120,70], [10,255,255]), ([170,120,70], [180,255,255])],
        'blue':   [([100,120,70], [130,255,255])],
        'green':  [([35,120,70], [85,255,255])],
        'yellow': [([20,120,70], [35,255,255])],
        'orange': [([10,120,70], [20,255,255])],
    }
    color_ranges = ranges.get(color, ranges.get('red', []))
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in color_ranges:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area > 80:
            x, y, w, h = cv2.boundingRect(c)
            H, W = frame.shape[:2]
            return {
                "found": True,
                "bbox": [x/W*1000, y/H*1000, (x+w)/W*1000, (y+h)/H*1000],
                "center": [(x+w/2)/W, (y+h/2)/H],
                "confidence": round(min(1.0, area / 3000), 2),
                "label": f"{color} block (color)",
                "method": "opencv_color",
            }
    return {"found": False, "method": "opencv_color"}

def detect_with_fallback(frame, target):
    global la_client
    prompt = optimize_prompt(target)
    if la_client:
        result = la_client.detect(frame, prompt)
        if result and result.get('found'):
            result['method'] = 'locateanything'
            return result
    color_keywords = ['red', 'blue', 'green', 'yellow', 'orange']
    for color in color_keywords:
        if color in target.lower():
            result = detect_color_block(frame, color)
            if result.get('found'):
                return result
    return {"found": False, "method": "none"}

# ============ ROS2 Bridge ============
NUM_RAYS = 60
MAX_RANGE = 10.0

class ROS2Bridge:
    def __init__(self):
        self.available = False
        self.lidar = np.zeros(NUM_RAYS, dtype=np.float32)
        self.lidar_ready = False
        try:
            import rclpy
            from rclpy.node import Node
            from geometry_msgs.msg import Twist
            from sensor_msgs.msg import LaserScan
            rclpy.init()
            self._rclpy = rclpy
            self._Twist = Twist
            class _NavNode(Node):
                def __init__(self_bridge):
                    super().__init__('c26_web_nav')
                    self_bridge.cmd_pub = self_bridge.create_publisher(Twist, '/cmd_vel', 10)
                    self_bridge.create_subscription(LaserScan, '/scan', self_bridge._scan_cb, 10)
                def _scan_cb(self_bridge, msg):
                    ranges = np.array(msg.ranges, dtype=np.float32)
                    ranges = np.nan_to_num(ranges, nan=MAX_RANGE, posinf=MAX_RANGE, neginf=0.0)
                    ranges = np.clip(ranges, 0.0, MAX_RANGE)
                    if len(ranges) != NUM_RAYS:
                        indices = np.linspace(0, len(ranges) - 1, NUM_RAYS, dtype=int)
                        ranges = ranges[indices]
                    # 保存原始距离 (m) — ONNX 内嵌归一化, 不可预归一化
                    self.lidar = ranges
                    self.lidar_ready = True
            self.node = _NavNode()
            self.available = True
            threading.Thread(target=lambda: rclpy.spin(self.node), daemon=True).start()
            add_log('ROS2', 'Bridge started (/scan + /cmd_vel)')
        except Exception as e:
            add_log('ROS2', f'WARN: {e} — navigation disabled')

    def publish_cmd_vel(self, vx, vy, omega):
        if not self.available:
            return
        cmd = self._Twist()
        cmd.linear.x = float(vx)
        cmd.linear.y = float(vy)
        cmd.angular.z = float(omega)
        self.node.cmd_pub.publish(cmd)

    def stop(self):
        self.publish_cmd_vel(0, 0, 0)

# ============ Arm Serial ============
class ArmSerial:
    def __init__(self, port=None, servo_config=None):
        self.link = open_link(port, servo_config=servo_config) if port else None
        self.ser = self.link.wire if self.link else None

    @property
    def is_connected(self):
        return self.link is not None and self.ser.is_open

    def request_arm(self):
        return self.link.request_arm() if self.link else False

    def send_all(self, pwms, time_ms=1000):
        if not self.link:
            raise ValueError('explicit verified controller port required')
        if not self.link.send_servos(dict(enumerate(pwms)), time_ms):
            raise OSError('servo command not sent')
        return list(pwms)  # command targets only, never measured positions

    def close(self):
        if self.link:
            self.link.close()
            self.ser.close()

# ============ Camera Loop ============
def camera_loop(cam_obj):
    global current_frame, fps_val, fps_counter, fps_last
    while True:
        frame = cam_obj.read_frame()
        if frame is not None:
            with frame_lock:
                current_frame = frame
            fps_counter += 1
            now = time.time()
            if now - fps_last >= 1.0:
                fps_val = fps_counter
                fps_counter = 0
                fps_last = now
        else:
            time.sleep(0.05)

# ============ Detection Loop ============
def detect_loop():
    global detect_result, current_frame
    while True:
        if detect_target and la_client:
            with detect_lock:
                detect_result = {"found": False, "searching": True, "target": detect_target}
            with frame_lock:
                frame = current_frame.copy() if current_frame is not None else None
            if frame is not None:
                result = detect_with_fallback(frame, detect_target)
                if result:
                    with detect_lock:
                        detect_result = result
                    if result.get('found') and result.get('bbox'):
                        bbox = result['bbox']
                        h, w = frame.shape[:2]
                        x1, y1 = int(bbox[0] * w / 1000), int(bbox[1] * h / 1000)
                        x2, y2 = int(bbox[2] * w / 1000), int(bbox[3] * h / 1000)
                        method = result.get('method', '')
                        color = (0, 255, 136) if method == 'opencv_color' else (0, 240, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        conf = result.get('confidence') or 0; label = f"{result.get('label', '')} {conf:.0%}"
                        cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                        with frame_lock:
                            current_frame = frame
                        add_log('DET', f'Found: {detect_target} [{method}]')
        time.sleep(0.5)

# ============ Navigation ============
NAV_OBS_DIM = 70
nav_model = None

def load_nav_model(path):
    global nav_model
    try:
        import onnxruntime as ort
        nav_model = ort.InferenceSession(path)
        add_log('NAV', f'Model loaded: {path}')
        return True
    except Exception as e:
        add_log('NAV', f'WARN: {e}')
        return False

def build_nav_obs(goal_x, goal_y, robot_x, robot_y, robot_yaw, vx, vy, omega, lidar):
    """70D obs，与 obs_definition/build_nav_obs 一致 (原始值, ONNX 内嵌归一化)。

    布局: [0:60]lidar, [60]x, [61]y, [62]yaw, [63:65]vx,vy, [65]wz,
          [66:68]gdx,gdy, [68]gdist, [69]heading_err
    """
    dx = goal_x - robot_x
    dy = goal_y - robot_y
    dist = math.sqrt(dx*dx + dy*dy)
    goal_yaw = math.atan2(dy, dx)
    heading_err = math.atan2(math.sin(goal_yaw - robot_yaw),
                             math.cos(goal_yaw - robot_yaw))
    obs = np.zeros(NAV_OBS_DIM, dtype=np.float32)
    obs[0:60] = lidar[:NUM_RAYS]
    obs[60] = robot_x; obs[61] = robot_y; obs[62] = robot_yaw
    obs[63] = vx; obs[64] = vy; obs[65] = omega
    obs[66] = dx; obs[67] = dy; obs[68] = dist
    obs[69] = heading_err
    return obs

DT = 0.1
MAX_SPEED = 0.5
MAX_TURN = 1.5
TURN_GAIN = 2.0
ARRIVE_AREA = 0.15

def navigate_loop():
    global nav_active, nav_status, detect_result, current_frame
    robot_x, robot_y, robot_yaw = 0.0, 0.0, 0.0
    cur_vx, cur_vy, cur_omega = 0.0, 0.0, 0.0
    while True:
        if not nav_active:
            time.sleep(0.1)
            continue
        with frame_lock:
            frame = current_frame.copy() if current_frame is not None else None
        if frame is None or not la_client or not detect_target:
            time.sleep(0.1)
            continue
        result = detect_with_fallback(frame, detect_target)
        if not result or not result.get('found'):
            with nav_lock:
                nav_status = "lost"
            ros2_bridge.stop()
            time.sleep(0.5)
            continue
        bbox = result['bbox']
        dx_img = ((bbox[0] + bbox[2]) / 2 / 1000.0) - 0.5
        bbox_w = (bbox[2] - bbox[0]) / 1000.0
        bbox_h = (bbox[3] - bbox[1]) / 1000.0
        bbox_area = bbox_w * bbox_h
        with nav_lock:
            nav_status = "navigating"
        if bbox_area > ARRIVE_AREA:
            ros2_bridge.stop()
            with nav_lock:
                nav_status = "arrived"
            add_log('NAV', f'Arrived! area={bbox_area:.3f}')
            cur_vx, cur_vy, cur_omega = 0, 0, 0
            time.sleep(0.5)
            continue
        est_dist = max(0.3, 1.0 / max(bbox_area * 10, 0.5))
        angle_offset = dx_img * 1.0
        goal_angle = robot_yaw + angle_offset
        goal_x = robot_x + est_dist * math.cos(goal_angle)
        goal_y = robot_y + est_dist * math.sin(goal_angle)
        if nav_model and ros2_bridge.lidar_ready:
            obs = build_nav_obs(goal_x, goal_y, robot_x, robot_y, robot_yaw,
                                cur_vx, cur_vy, cur_omega, ros2_bridge.lidar)
            action = nav_model.run(None, {"observation": obs.reshape(1, -1)})[0][0]
            action = np.clip(action, -1.0, 1.0)
            vx = float(action[0]) * 0.8
            vy = float(action[1]) * 0.8
            omega = float(action[2]) * 2.0
        else:
            omega = np.clip(-dx_img * TURN_GAIN, -MAX_TURN, MAX_TURN)
            speed_factor = max(0.3, 1.0 - bbox_area / ARRIVE_AREA)
            vx = MAX_SPEED * speed_factor
            vy = 0.0
        ros2_bridge.publish_cmd_vel(vx, vy, omega)
        cos_yaw = math.cos(robot_yaw)
        sin_yaw = math.sin(robot_yaw)
        robot_x += (vx * cos_yaw - vy * sin_yaw) * DT
        robot_y += (vx * sin_yaw + vy * cos_yaw) * DT
        robot_yaw += omega * DT
        cur_vx, cur_vy, cur_omega = vx, vy, omega
        time.sleep(0.1)

# ============ HTML ============
HTML = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>C26 Control System</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&display=swap');
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg:#0a0a0f;--card:#12121a;--card2:#1a1a28;
  --cyan:#00f0ff;--pink:#ff3366;--green:#00ff88;--yellow:#ffab00;--dim:#555;
  --text:#e0e0e0;--text2:#888;
  --border:rgba(0,240,255,0.12);
  --glow:0 0 15px rgba(0,240,255,0.15);
}
body{font-family:'JetBrains Mono',monospace;background:var(--bg);color:var(--text);min-height:100vh}
a{color:var(--cyan)}

.header{display:flex;align-items:center;justify-content:space-between;padding:12px 24px;background:var(--card);border-bottom:1px solid var(--border)}
.header h1{font-size:16px;font-weight:600;color:var(--cyan);letter-spacing:2px;text-transform:uppercase}
.status-bar{display:flex;gap:16px}
.status-item{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--text2)}
.status-dot{width:8px;height:8px;border-radius:50%;background:var(--dim)}
.status-dot.ok{background:var(--green);box-shadow:0 0 8px var(--green)}
.status-dot.warn{background:var(--yellow);box-shadow:0 0 8px var(--yellow)}
.status-dot.err{background:var(--pink);box-shadow:0 0 8px var(--pink)}

.main{display:grid;grid-template-columns:1fr 360px;gap:0;height:calc(100vh - 48px - 180px)}
@media(max-width:800px){
  .main{grid-template-columns:1fr;height:auto}
  .cam-panel{height:50vh}
  .ctrl-panel{max-height:50vh}
  .header{flex-wrap:wrap;gap:8px}
  .status-bar{flex-wrap:wrap}
}

.cam-panel{position:relative;background:#000;display:flex;align-items:center;justify-content:center;overflow:hidden}
.cam-panel img{width:100%;height:100%;object-fit:contain}
.cam-overlay{position:absolute;top:8px;left:8px;font-size:11px;color:var(--cyan);text-shadow:0 0 4px rgba(0,0,0,0.8)}
.cam-overlay .fps{color:var(--green)}

.ctrl-panel{background:var(--card);border-left:1px solid var(--border);overflow-y:auto;padding:16px}

.section{background:var(--card2);border:1px solid var(--border);border-radius:8px;padding:14px;margin-bottom:12px}
.section-title{font-size:11px;font-weight:600;color:var(--cyan);text-transform:uppercase;letter-spacing:1.5px;margin-bottom:10px;display:flex;align-items:center;gap:6px}
.section-title::before{content:'';width:3px;height:14px;background:var(--cyan);border-radius:2px}

.input-row{display:flex;gap:8px;margin-bottom:8px}
input[type=text]{flex:1;padding:8px 12px;background:var(--bg);border:1px solid var(--border);border-radius:6px;color:var(--text);font-family:inherit;font-size:13px;outline:none}
input[type=text]:focus{border-color:var(--cyan);box-shadow:var(--glow)}
button{padding:8px 16px;border:none;border-radius:6px;font-family:inherit;font-size:12px;font-weight:600;cursor:pointer;transition:all 0.15s}
.btn-cyan{background:var(--cyan);color:#000}
.btn-cyan:hover{box-shadow:0 0 20px rgba(0,240,255,0.4)}
.btn-cyan:disabled{opacity:0.4;cursor:not-allowed}
.btn-pink{background:var(--pink);color:#fff}
.btn-pink:hover{box-shadow:0 0 20px rgba(255,51,102,0.4)}
.btn-green{background:var(--green);color:#000}
.btn-green:hover{box-shadow:0 0 20px rgba(0,255,136,0.4)}
.btn-ghost{background:transparent;border:1px solid var(--border);color:var(--text2)}
.btn-ghost:hover{border-color:var(--cyan);color:var(--cyan)}

.detect-status{font-size:12px;padding:6px 0;color:var(--text2)}
.detect-status .found{color:var(--green)}
.detect-status .searching{color:var(--yellow);animation:pulse 1s infinite}
.detect-status .lost{color:var(--pink)}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.4}}

.servo-row{margin-bottom:10px}
.servo-label{display:flex;justify-content:space-between;font-size:11px;margin-bottom:3px}
.servo-id{color:var(--pink);font-weight:600}
.servo-val{color:var(--green);font-family:inherit}
input[type=range]{width:100%;height:6px;-webkit-appearance:none;background:var(--bg);border-radius:3px;outline:none}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;border-radius:50%;background:var(--cyan);cursor:pointer;box-shadow:0 0 8px var(--cyan)}
.preset-row{display:flex;gap:4px;margin-top:4px;justify-content:center}

.log-panel{height:180px;background:var(--card);border-top:1px solid var(--border);overflow:hidden;display:flex;flex-direction:column}
.log-header{display:flex;justify-content:space-between;align-items:center;padding:6px 16px;border-bottom:1px solid var(--border);cursor:pointer}
.log-header span{font-size:11px;color:var(--text2)}
.log-body{flex:1;overflow-y:auto;padding:4px 16px;font-size:11px;line-height:1.6}
.log-line .time{color:var(--dim)}
.log-line .tag{font-weight:600;margin:0 4px}
.log-line .tag-CAM{color:var(--cyan)}
.log-line .tag-ARM{color:var(--green)}
.log-line .tag-LA{color:var(--yellow)}
.log-line .tag-NAV{color:var(--pink)}
.log-line .tag-ROS2{color:#8888ff}
.log-line .tag-DET{color:var(--green)}
</style>
</head>
<body>

<div class="header">
  <h1>C26 Control System</h1>
  <div class="status-bar">
    <div class="status-item"><div class="status-dot" id="st-cam"></div>CAM</div>
    <div class="status-item"><div class="status-dot" id="st-arm"></div>ARM</div>
    <div class="status-item"><div class="status-dot" id="st-la"></div>LA</div>
    <div class="status-item"><div class="status-dot" id="st-ros"></div>ROS2</div>
  </div>
</div>

<div class="main">
  <div class="cam-panel">
    <img id="cam" src="/stream" alt="camera">
    <div class="cam-overlay">
      <span class="fps" id="fps">-- fps</span>
      <select id="camQuality" onchange="setCamQuality()" style="margin-left:12px;background:#000;color:var(--cyan);border:1px solid var(--border);padding:2px 6px;border-radius:4px;font-size:10px;font-family:inherit">
        <option value="60">SD 60%</option>
        <option value="70" selected>HD 70%</option>
        <option value="85">FHD 85%</option>
      </select>
    </div>
  </div>

  <div class="ctrl-panel">
    <!-- Detection -->
    <div class="section">
      <div class="section-title">Detection</div>
      <div class="input-row">
        <input type="text" id="targetInput" placeholder="e.g. red block, blue cup">
        <button class="btn-cyan" id="detectBtn" onclick="startDetect()">Detect</button>
        <button class="btn-ghost" onclick="stopDetect()">Stop</button>
      </div>
      <div class="detect-status" id="detectStatus">idle</div>
    </div>

    <!-- Navigation -->
    <div class="section">
      <div class="section-title">Navigation</div>
      <div class="input-row">
        <button class="btn-green" id="navBtn" onclick="startNav()">Go to Target</button>
        <button class="btn-pink" onclick="stopNav()">E-Stop</button>
      </div>
      <div class="detect-status" id="navStatus">idle</div>
    </div>

    <!-- Arm Control -->
    <div class="section">
      <div class="section-title">Arm Control</div>
      <div id="servos"></div>
      <div style="margin-top:10px;display:flex;gap:4px;flex-wrap:wrap;justify-content:center">
        <button class="btn-ghost" onclick="lookForward()">NAV VIEW</button>
        <button class="btn-ghost" onclick="homeAll()">HOME</button>
        <button class="btn-ghost" onclick="graspReady()">GRASP</button>
        <button class="btn-ghost" onclick="observeDown()">LOOK DOWN</button>
        <button class="btn-ghost" onclick="storePos()">STORE</button>
      </div>
    </div>
  </div>
</div>

<div class="log-panel">
  <div class="log-header" onclick="toggleLog()">
    <span>LOG</span>
    <span style="font-size:10px;color:var(--dim)">[Space]=Stop [H]=Home [F]=NavView [G]=Grasp</span>
    <span id="logToggle">▼</span>
  </div>
  <div class="log-body" id="logBody"></div>
</div>

<script>
const joints=['base','shoulder','elbow','forearm','wrist_r','wrist_p'];
let pwms=[1500,1500,1500,1500,1500,1500];
let sendTimer=null;
let logOpen=true;

function createServo(i){
  const d=document.createElement('div');d.className='servo-row';
  d.innerHTML=`<div class="servo-label"><span><span class="servo-id">#${i}</span> ${joints[i]}</span><span class="servo-val" id="val${i}">1500</span></div>
    <input type="range" id="srv${i}" min="500" max="2500" value="1500" step="10" oninput="onSlide(${i})">
    <div class="preset-row">
      <button class="btn-ghost" onclick="setAngle(${i},-90)">-90</button>
      <button class="btn-ghost" onclick="setAngle(${i},-45)">-45</button>
      <button class="btn-ghost" onclick="setCenter(${i})">0</button>
      <button class="btn-ghost" onclick="setAngle(${i},45)">45</button>
      <button class="btn-ghost" onclick="setAngle(${i},90)">90</button>
    </div>`;
  return d;
}
function onSlide(i){
  const s=document.getElementById('srv'+i);
  const v=parseInt(s.value);
  document.getElementById('val'+i).textContent=v;
  pwms[i]=v;
  if(sendTimer)clearTimeout(sendTimer);
  sendTimer=setTimeout(sendAll,150);
}
function setAngle(i,deg){const p=Math.round(1500+deg*500/90);document.getElementById('srv'+i).value=p;document.getElementById('val'+i).textContent=p;pwms[i]=p;sendAll();}
function setCenter(i){setAngle(i,0);}
let pending=false;
function sendAll(){
  if(sendTimer){clearTimeout(sendTimer);sendTimer=null;}
  if(pending)return;pending=true;
  fetch('/set',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pwms:[...pwms]})})
  .then(r=>{if(!r.ok)throw new Error(r.status);return r.text();})
  .then(()=>{pending=false;}).catch(()=>{pending=false;});
}
const ctrl=document.getElementById('servos');
for(let i=0;i<6;i++)ctrl.appendChild(createServo(i));
const LOOK_FORWARD=[1500,1830,1900,890,1500,1130];
const GRASP_READY=[1500,1200,1800,1200,1500,1800];
const OBSERVE_DOWN=[1500,1500,2000,1500,1500,2000];
const STORE_POS=[1500,2200,1000,2000,1500,1500];
function applyPreset(arr){pwms=[...arr];for(let i=0;i<6;i++){document.getElementById('srv'+i).value=pwms[i];document.getElementById('val'+i).textContent=pwms[i];}sendAll();}
function lookForward(){applyPreset(LOOK_FORWARD);}
function homeAll(){applyPreset([1500,1500,1500,1500,1500,1500]);}
function graspReady(){applyPreset(GRASP_READY);}
function observeDown(){applyPreset(OBSERVE_DOWN);}
function storePos(){applyPreset(STORE_POS);}

let frames=0,lastFps=Date.now();
document.getElementById('cam').onload=()=>{frames++;const n=Date.now();if(n-lastFps>1000){document.getElementById('fps').textContent=frames+' fps';frames=0;lastFps=n;}};

// Detect
let detectTimer=null;
function startDetect(){
  const target=document.getElementById('targetInput').value.trim();
  if(!target){alert('enter target');return;}
  if(detectTimer){clearInterval(detectTimer);detectTimer=null;}
  document.getElementById('detectStatus').innerHTML='<span class="searching">searching: '+target+'...</span>';
  fetch('/detect/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target})});
  pollResult();
}
function stopDetect(){
  if(detectTimer){clearInterval(detectTimer);detectTimer=null;}
  fetch('/detect/stop');
  document.getElementById('detectStatus').textContent='stopped';
}
function pollResult(){
  detectTimer=setInterval(()=>{
    fetch('/detect/result').then(r=>r.json()).then(d=>{
      const el=document.getElementById('detectStatus');
      if(d.found){
        const m=d.method||'';
        const c=d.confidence?` (${(d.confidence*100).toFixed(0)}%)`:'';
        el.innerHTML=`<span class="found">found: ${d.label||''}${c} [${m}]</span>`;
      }else if(d.searching){
        el.innerHTML='<span class="searching">searching...</span>';
      }else{
        el.innerHTML='<span class="lost">not found</span>';
      }
    }).catch(()=>{});
  },500);
}

// Navigate
let navTimer=null;
function startNav(){
  const target=document.getElementById('targetInput').value.trim();
  if(!target){alert('enter target first');return;}
  document.getElementById('navBtn').disabled=true;
  fetch('/nav/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target})});
  pollNav();
}
function stopNav(){
  if(navTimer){clearInterval(navTimer);navTimer=null;}
  fetch('/nav/stop');
  document.getElementById('navStatus').innerHTML='<span class="lost">stopped</span>';
  document.getElementById('navBtn').disabled=false;
}
function pollNav(){
  navTimer=setInterval(()=>{
    fetch('/nav/status').then(r=>r.json()).then(d=>{
      const el=document.getElementById('navStatus');
      if(d.status==='arrived'){el.innerHTML='<span class="found">Arrived!</span>';stopNavPoll();}
      else if(d.status==='navigating'){el.innerHTML='<span class="searching">Navigating...</span>';}
      else if(d.status==='searching'){el.innerHTML='<span class="searching">Searching...</span>';}
      else if(d.status==='lost'){el.innerHTML='<span class="lost">Target lost!</span>';}
      else{el.textContent=d.status;}
    }).catch(()=>{});
  },500);
}
function stopNavPoll(){if(navTimer){clearInterval(navTimer);navTimer=null;}document.getElementById('navBtn').disabled=false;}

// Status polling
function setCamQuality(){
  const v=document.getElementById('camQuality').value;
  fetch('/api/quality',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({quality:parseInt(v)})});
}
function pollStatus(){
  setInterval(()=>{
    fetch('/api/status').then(r=>r.json()).then(d=>{
      setDot('st-cam', d.camera);
      setDot('st-arm', d.arm);
      setDot('st-la', d.la);
      setDot('st-ros', d.ros2);
    }).catch(()=>{});
  },3000);
}
function setDot(id,connected){
  const el=document.getElementById(id);
  el.className='status-dot'+(connected?' ok':' err');
}

// Log
function toggleLog(){
  logOpen=!logOpen;
  document.getElementById('logBody').style.display=logOpen?'block':'none';
  document.getElementById('logToggle').textContent=logOpen?'▼':'▲';
}
function pollLog(){
  fetch('/api/log').then(r=>r.json()).then(lines=>{
    const body=document.getElementById('logBody');
    body.innerHTML=lines.map(l=>`<div class="log-line"><span class="time">${l.time}</span><span class="tag tag-${l.tag}">[${l.tag}]</span>${l.msg}</div>`).join('');
    body.scrollTop=body.scrollHeight;
  }).catch(()=>{});
  setInterval(()=>{
    fetch('/api/log').then(r=>r.json()).then(lines=>{
      const body=document.getElementById('logBody');
      body.innerHTML=lines.map(l=>`<div class="log-line"><span class="time">${l.time}</span><span class="tag tag-${l.tag}">[${l.tag}]</span>${l.msg}</div>`).join('');
      body.scrollTop=body.scrollHeight;
    }).catch(()=>{});
  },2000);
}

// Keyboard shortcuts
document.addEventListener('keydown', function(e){
  if(e.target.tagName==='INPUT')return;
  if(e.code==='Space'){e.preventDefault();stopNav();stopDetect();}
  if(e.code==='KeyH'){e.preventDefault();homeAll();}
  if(e.code==='KeyF'){e.preventDefault();lookForward();}
  if(e.code==='KeyG'){e.preventDefault();graspReady();}
});

pollStatus();
pollLog();
</script>
</body>
</html>'''

# ============ HTTP Server ============
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        global detect_result
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML.encode('utf-8'))
        elif self.path == '/stream':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache, no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.stream_mjpeg()
        elif self.path == '/detect/result':
            with detect_lock:
                result = detect_result
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(result if result else {"found": False}).encode())
        elif self.path == '/nav/status':
            with nav_lock:
                status = nav_status
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": status}).encode())
        elif self.path == '/api/quality':
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain')
            self.end_headers()
            self.wfile.write(b'ok')
        elif self.path == '/api/status':
            cam_ok = cam is not None and cam.is_connected
            arm_ok = arm is not None and arm.is_connected
            ros_ok = ros2_bridge is not None and ros2_bridge.available
            la_ok = la_client is not None
            status = {
                "camera": cam_ok,
                "arm": arm_ok,
                "la": la_ok,
                "ros2": ros_ok,
            }
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(status).encode())
        elif self.path == '/api/log':
            with log_lock:
                lines = list(log_lines[-100:])
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(lines).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def stream_mjpeg(self):
        global fps_val
        while True:
            with frame_lock:
                frame = current_frame
            if frame is None:
                time.sleep(0.05)
                continue
            display = frame.copy()
            with detect_lock:
                result = detect_result
            if result and result.get('found') and result.get('bbox'):
                bbox = result['bbox']
                h, w = display.shape[:2]
                x1 = int(bbox[0] * w / 1000)
                y1 = int(bbox[1] * h / 1000)
                x2 = int(bbox[2] * w / 1000)
                y2 = int(bbox[3] * h / 1000)
                method = result.get('method', '')
                color = (0, 255, 136) if method == 'opencv_color' else (0, 240, 255)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                conf = result.get('confidence') or 0; label = f"{result.get('label', '')} {conf:.0%}"
                cv2.putText(display, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.putText(display, f"{fps_val}fps", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 240, 255), 1)
            ret, jpeg = cv2.imencode('.jpg', display, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            if ret:
                try:
                    self.wfile.write(b'--frame\r\n')
                    self.wfile.write(b'Content-Type: image/jpeg\r\n')
                    self.wfile.write(f'Content-Length: {len(jpeg)}\r\n'.encode())
                    self.wfile.write(b'\r\n')
                    self.wfile.write(jpeg.tobytes())
                    self.wfile.write(b'\r\n')
                except:
                    break
            time.sleep(0.03)

    def do_POST(self):
        global detect_target, detect_result, nav_active, nav_status
        if self.path == '/detect/start':
            content_len = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_len)
            data = json.loads(body)
            detect_target = data.get('target', '')
            with detect_lock:
                detect_result = {"found": False, "searching": True, "target": detect_target}
            add_log('DET', f'Start: {detect_target}')
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.end_headers()
            self.wfile.write(f'detecting: {detect_target}'.encode())
        elif self.path == '/detect/stop':
            detect_target = ''
            with detect_lock:
                detect_result = None
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.end_headers()
            self.wfile.write('stopped'.encode())
        elif self.path == '/nav/start':
            content_len = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_len)
            data = json.loads(body)
            target = data.get('target', '')
            detect_target = target
            with detect_lock:
                detect_result = {"found": False, "searching": True, "target": target}
            nav_active = True
            with nav_lock:
                nav_status = "searching"
            add_log('NAV', f'Start: {target}')
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.end_headers()
            self.wfile.write(f'navigating to: {target}'.encode())
        elif self.path == '/api/quality':
            content_len = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_len)
            data = json.loads(body)
            global jpeg_quality
            jpeg_quality = data.get('quality', 70)
            add_log('CAM', f'Quality: {jpeg_quality}%')
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain')
            self.end_headers()
            self.wfile.write(b'ok')
        elif self.path == '/nav/stop':
            nav_active = False
            ros2_bridge.stop()
            with nav_lock:
                nav_status = "idle"
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.end_headers()
            self.wfile.write('stopped'.encode())
        elif self.path == '/set':
            content_len = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_len)
            data = json.loads(body)
            pwms = data.get('pwms', [])
            try:
                if arm is None:
                    raise ValueError('arm disabled')
                arm.send_all(pwms)
            except (ValueError, OSError):
                self.send_error(409, 'Arm locked, unconfigured, or disconnected')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(f'OK'.encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *a):
        pass

class ThreadingServer(socketserver.ThreadingMixIn, HTTPServer):
    allow_reuse_address = True
    daemon_threads = True

# ============ Main ============
if __name__ == '__main__':
    print('\n=== C26 Web Control ===\n')
    cam = OpenMVCamera()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm-port', default=None, help='Verified controller port; omitted disables arm')
    args = parser.parse_args()
    arm = ArmSerial(args.arm_port)
    la_client = LocateAnythingClient('100.120.49.70', 5555)
    add_log('LA', 'Client ready: 100.120.49.70:5555')

    ros2_bridge = ROS2Bridge()

    import glob as _glob
    nav_model_path = None
    for p in ['/home/zh3xu3/c26_deploy/models/*.onnx', '/home/zh3xu3/c26_deploy/*.onnx']:
        matches = _glob.glob(p)
        if matches:
            nav_model_path = matches[0]
            break
    if nav_model_path:
        load_nav_model(nav_model_path)
    else:
        add_log('NAV', 'No model found — using simple control')


    threading.Thread(target=camera_loop, args=(cam,), daemon=True).start()
    threading.Thread(target=detect_loop, daemon=True).start()
    threading.Thread(target=navigate_loop, daemon=True).start()
    time.sleep(0.5)

    PORT = 8080
    server = ThreadingServer(('0.0.0.0', PORT), Handler)
    add_log('SYS', f'Listening on http://100.74.244.29:{PORT}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopping...')
    finally:
        nav_active = False
        ros2_bridge.stop()
        arm.close()
        cam._close()
