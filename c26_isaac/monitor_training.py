"""
训练监控脚本 — 进程挂了自动重启，达标自动停止
目标: difficulty 1.0, success_rate >= 85%
"""
import json
import subprocess
import time
import os
from datetime import datetime

PROJECT = r"D:\c26_isaac\c26_isaac"
PYTHON = r"C:\Users\zzw\AppData\Local\Programs\Python\Python311\python.exe"
STATE_FILE = os.path.join(PROJECT, "checkpoints_isaac", "curriculum_state.json")
MONITOR_LOG = os.path.join(PROJECT, "monitor_log.txt")
TRAIN_SCRIPT = os.path.join(PROJECT, "scripts", "train_nav.py")

TARGET_DIFFICULTY = 1.0
TARGET_SUCCESS = 85  # %
CHECK_INTERVAL = 120  # 秒

def log(msg):
    line = f"[{datetime.now().strftime('%m-%d %H:%M')}] {msg}"
    print(line, flush=True)
    with open(MONITOR_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def load_state():
    try:
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    except Exception as e:
        log(f"State read error: {e}")
        return None

def is_training_alive():
    """检查是否有 train_nav.py 进程在跑（排除 monitor 自身）"""
    try:
        result = subprocess.run(
            ["wmic", "process", "where", "name='python.exe'", "get", "processid,commandline",
             "/format:csv"],
            capture_output=True, text=True, timeout=10
        )
        for line in result.stdout.splitlines():
            if "train_nav" in line.lower():
                return True
        return False
    except:
        # fallback: 检查 checkpoint 文件是否在更新
        try:
            mtime = os.path.getmtime(STATE_FILE)
            age = time.time() - mtime
            return age < 600  # 10 分钟内更新过
        except:
            return False

def start_training():
    log("Starting training process...")
    proc = subprocess.Popen(
        [PYTHON, TRAIN_SCRIPT, "--timesteps", "100000000", "--initial-difficulty", "0.7"],
        cwd=PROJECT,
        stdout=open(os.path.join(PROJECT, "train_log.txt"), "a"),
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
    )
    log(f"Training PID: {proc.pid}")
    time.sleep(30)

# Main loop
log("=== Monitor Started ===")
while True:
    # 1. 检查进程
    if not is_training_alive():
        log("Training process NOT found! Restarting...")
        start_training()

    # 2. 检查状态
    state = load_state()
    if state:
        diff = state.get("difficulty", 0)
        episodes = state.get("episode_count", 0)
        recent = state.get("recent_episodes", [])
        success_rate = sum(recent) / len(recent) * 100 if recent else 0

        log(f"diff={diff:.1f}  episodes={episodes}  success={success_rate:.0f}%")

        # 3. 达标检查
        if diff >= TARGET_DIFFICULTY and success_rate >= TARGET_SUCCESS:
            log(f"=== TARGET REACHED: diff={diff}, success={success_rate:.0f}% ===")
            log("Training complete! Model: checkpoints_isaac/c26_isaac_nav.pt")
            break

    time.sleep(CHECK_INTERVAL)
