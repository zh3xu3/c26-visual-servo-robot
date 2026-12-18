"""
智能训练监控 — 自动检测问题并调整参数
目标: difficulty 1.0, success_rate >= 85%

检测:
  - Divergence: 成功率持续下降
  - Stuck: 成功率长期低于阈值无进展
  - Oscillation: 成功率剧烈波动

干预:
  - 自动调整 learning rate, difficulty, reward 系数
  - 记录所有干预操作
  - 进程挂了自动重启
"""
import json
import subprocess
import time
import os
import copy
from datetime import datetime
from collections import deque

PROJECT = r"D:\c26_isaac\c26_isaac"
PYTHON = r"C:\Users\zzw\AppData\Local\Programs\Python\Python311\python.exe"
STATE_FILE = os.path.join(PROJECT, "checkpoints_isaac", "curriculum_state.json")
AUTO_TUNE = os.path.join(PROJECT, "config", "auto_tune.json")
MONITOR_LOG = os.path.join(PROJECT, "smart_monitor_log.txt")
TRAIN_SCRIPT = os.path.join(PROJECT, "scripts", "train_nav.py")

TARGET_DIFFICULTY = 1.0
TARGET_SUCCESS = 85

# Intervention tracking
MAX_INTERVENTIONS = 20
intervention_count = 0

# Metrics history: list of (timestamp, difficulty, episodes, success_rate, avg_reward)
history = deque(maxlen=500)

# Track last successful training state to detect real stalls
last_known_episodes = 0
last_progress_time = time.time()

# Baseline auto_tune values (reset to these after intervention fails)
BASELINE = {
    "policy_lr": 3e-4,
    "critic_lr": 3e-4,
    "entropy_lr": 1e-3,
    "batch_size": 1024,
    "difficulty": 0.3,
    "success_threshold": 0.55,
    "window_size": 100,
    "progress_reward": 5.0,
    "vel_reward": 1.0,
    "heading_reward": 0.3,
    "collision_penalty": -5.0,
    "arrival_bonus": 30.0,
    "proximity_bonus": 2.0,
    "smoothness_penalty": -0.05,
    "time_penalty": -0.01,
}


def log(msg):
    line = f"[{datetime.now().strftime('%m-%d %H:%M')}] {msg}"
    print(line, flush=True)
    with open(MONITOR_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state():
    try:
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return None


def load_auto_tune():
    try:
        with open(AUTO_TUNE, "r") as f:
            return json.load(f)
    except Exception:
        return BASELINE.copy()


def save_auto_tune(data):
    tmp = AUTO_TUNE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=4)
    os.replace(tmp, AUTO_TUNE)


def is_training_alive():
    """Check if training is alive by PID file + process existence."""
    pid_file = os.path.join(PROJECT, "checkpoints_isaac", "training.pid")
    try:
        with open(pid_file, 'r') as f:
            pid = int(f.read().strip())
        # Check if process exists
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=10
        )
        return str(pid) in result.stdout
    except Exception:
        return False


def start_training(difficulty=0.7):
    log(f"Starting training (difficulty={difficulty})...")
    proc = subprocess.Popen(
        [PYTHON, TRAIN_SCRIPT, "--timesteps", "100000000",
         "--initial-difficulty", str(difficulty)],
        cwd=PROJECT,
        stdout=open(os.path.join(PROJECT, "train_log.txt"), "a"),
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
    )
    log(f"Training PID: {proc.pid}")
    time.sleep(30)


def get_recent_success(state):
    """Calculate success rate from recent_episodes."""
    recent = state.get("recent_episodes", [])
    if not recent:
        return 0.0
    return sum(recent) / len(recent) * 100


def detect_divergence():
    """Check if success rate is declining over last 200 episodes."""
    if len(history) < 10:
        return False
    recent = list(history)[-10:]
    first_half = [h[3] for h in recent[:5]]
    second_half = [h[3] for h in recent[5:]]
    avg_first = sum(first_half) / len(first_half)
    avg_second = sum(second_half) / len(second_half)
    # Decline of more than 10% absolute
    return avg_second < avg_first - 10


def detect_stuck():
    """Check if success rate is flat below threshold for many episodes."""
    if len(history) < 15:
        return False
    recent = list(history)[-15:]
    rates = [h[3] for h in recent]
    # All below 50% and no upward trend
    if all(r < 50 for r in rates):
        # Check if max - min < 15 (flat)
        if max(rates) - min(rates) < 15:
            return True
    return False


def detect_oscillation():
    """Check if success rate is oscillating wildly."""
    if len(history) < 10:
        return False
    recent = list(history)[-10:]
    rates = [h[3] for h in recent]
    variance = sum((r - sum(rates)/len(rates))**2 for r in rates) / len(rates)
    return variance > 200  # High variance


def intervene_divergence():
    """Reduce LR, lower difficulty, stabilize training."""
    global intervention_count
    intervention_count += 1
    log(f"=== INTERVENTION #{intervention_count}: DIVERGENCE detected ===")

    at = load_auto_tune()
    current_diff = at.get("difficulty", 0.7)

    # Strategy: reduce LR by 40%, lower difficulty by 0.1
    new_lr = max(1e-5, at.get("policy_lr", 3e-4) * 0.6)
    new_clr = max(1e-5, at.get("critic_lr", 3e-4) * 0.6)
    new_diff = max(0.3, current_diff - 0.1)

    at["policy_lr"] = new_lr
    at["critic_lr"] = new_clr
    at["entropy_lr"] = max(5e-4, at.get("entropy_lr", 1e-3) * 0.8)
    at["difficulty"] = new_diff
    save_auto_tune(at)

    log(f"  LR: {new_lr:.1e} (policy), {new_clr:.1e} (critic)")
    log(f"  Difficulty: {current_diff} -> {new_diff}")

    # Restart training with new difficulty
    kill_training()
    time.sleep(5)
    start_training(new_diff)


def intervene_stuck():
    """Lower difficulty, increase exploration, adjust rewards."""
    global intervention_count
    intervention_count += 1
    log(f"=== INTERVENTION #{intervention_count}: STUCK detected ===")

    at = load_auto_tune()
    current_diff = at.get("difficulty", 0.7)

    # Strategy: lower difficulty, boost progress reward, reduce collision penalty
    new_diff = max(0.3, current_diff - 0.1)
    at["difficulty"] = new_diff
    at["progress_reward"] = min(20.0, at.get("progress_reward", 10.0) * 1.3)
    at["collision_penalty"] = max(-8.0, at.get("collision_penalty", -15.0) * 0.7)
    at["arrival_bonus"] = min(300.0, at.get("arrival_bonus", 200.0) * 1.2)
    at["success_threshold"] = max(0.45, at.get("success_threshold", 0.55) - 0.05)
    save_auto_tune(at)

    log(f"  Difficulty: {current_diff} -> {new_diff}")
    log(f"  progress_reward -> {at['progress_reward']:.1f}")
    log(f"  collision_penalty -> {at['collision_penalty']:.1f}")
    log(f"  arrival_bonus -> {at['arrival_bonus']:.1f}")

    kill_training()
    time.sleep(5)
    start_training(new_diff)


def intervene_oscillation():
    """Increase window size, reduce LR for stability."""
    global intervention_count
    intervention_count += 1
    log(f"=== INTERVENTION #{intervention_count}: OSCILLATION detected ===")

    at = load_auto_tune()
    at["window_size"] = min(200, at.get("window_size", 100) + 50)
    at["policy_lr"] = max(1e-5, at.get("policy_lr", 3e-4) * 0.8)
    at["critic_lr"] = max(1e-5, at.get("critic_lr", 3e-4) * 0.8)
    save_auto_tune(at)

    log(f"  window_size -> {at['window_size']}")
    log(f"  LR reduced to {at['policy_lr']:.1e}")

    # Don't restart, just let it pick up new params at next checkpoint


def kill_training():
    """Kill training process by PID file."""
    pid_file = os.path.join(PROJECT, "checkpoints_isaac", "training.pid")
    try:
        with open(pid_file, 'r') as f:
            pid = f.read().strip()
        if pid:
            subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, timeout=10)
            log(f"  Killed training PID: {pid}")
    except Exception as e:
        log(f"  Kill error: {e}")


def reset_to_baseline():
    """Reset auto_tune to baseline values after too many failed interventions."""
    log("=== RESETTING TO BASELINE (too many interventions) ===")
    save_auto_tune(BASELINE.copy())
    kill_training()
    time.sleep(5)
    start_training(BASELINE["difficulty"])


# === Main Loop ===
log("=" * 60)
log("=== Smart Monitor Started ===")
log(f"Target: difficulty={TARGET_DIFFICULTY}, success>={TARGET_SUCCESS}%")
log("=" * 60)

check_count = 0
last_intervention_step = 0

while True:
    check_count += 1

    # 1. Load state first (this is always available)
    state = load_state()
    if not state:
        time.sleep(120)
        continue

    # 2. Check if training is making progress (episodes increasing)
    current_episodes = state.get("episode_count", 0)
    if current_episodes > last_known_episodes:
        last_known_episodes = current_episodes
        last_progress_time = time.time()

    # 3. Only restart if no progress for 30 minutes AND process is dead
    time_since_progress = time.time() - last_progress_time
    if time_since_progress > 1800:  # 30 minutes no progress
        if not is_training_alive():
            log(f"NO PROGRESS for {time_since_progress/60:.0f}min AND process dead. Restarting...")
            at = load_auto_tune()
            start_training(at.get("difficulty", 0.7))
            last_progress_time = time.time()  # Reset timer
            time.sleep(120)  # Wait for startup
            continue
        else:
            log(f"No progress for {time_since_progress/60:.0f}min but process alive. Waiting...")
            last_progress_time = time.time()  # Reset to avoid spamming

    # 4. Extract metrics
    diff = state.get("difficulty", 0)
    episodes = state.get("episode_count", 0)
    success_rate = get_recent_success(state)
    recent = state.get("recent_episodes", [])

    # Record history
    history.append((time.time(), diff, episodes, success_rate, 0))

    if check_count % 5 == 0:  # Log every ~10 min
        log(f"diff={diff:.1f}  ep={episodes}  success={success_rate:.0f}%  "
            f"interventions={intervention_count}")

    # 3. Target check
    if diff >= TARGET_DIFFICULTY and success_rate >= TARGET_SUCCESS:
        log("=" * 60)
        log(f"TARGET REACHED: diff={diff}, success={success_rate:.0f}%")
        log("Training complete!")
        log("=" * 60)
        break

    # 4. Problem detection (only after enough history)
    if len(history) >= 15 and intervention_count < MAX_INTERVENTIONS:
        # Don't intervene too frequently (at least 500 episodes between interventions)
        if episodes - last_intervention_step > 500:
            if detect_divergence():
                log(f"[!] Divergence detected at ep={episodes}, success={success_rate:.0f}%")
                intervene_divergence()
                last_intervention_step = episodes
                history.clear()
                time.sleep(60)
                continue

            elif detect_stuck():
                log(f"[!] Stuck detected at ep={episodes}, success={success_rate:.0f}%")
                intervene_stuck()
                last_intervention_step = episodes
                history.clear()
                time.sleep(60)
                continue

            elif detect_oscillation():
                log(f"[!] Oscillation detected at ep={episodes}, success={success_rate:.0f}%")
                intervene_oscillation()
                last_intervention_step = episodes
                time.sleep(60)
                continue

    # 5. Too many interventions with no progress -> reset
    if intervention_count >= MAX_INTERVENTIONS:
        reset_to_baseline()
        intervention_count = 0
        last_intervention_step = 0
        history.clear()

    time.sleep(600)  # Check every 10 minutes
