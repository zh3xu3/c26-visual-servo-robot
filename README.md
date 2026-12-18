# C26 Visual-Servo Mobile Manipulator (`c26-visual-servo-robot`)

> End-to-end **Eye-in-Hand visual servoing, 3D oblique-view pose estimation & mecanum orbiting, 4-DOF neural grasp policy distillation (`v1 → v2 → v3`), and STM32F103RC real-time firmware** for an autonomous 4-wheel mecanum mobile manipulation robot.

---

## System Architecture

```mermaid
flowchart TB
    subgraph L3["Training & Verification (Windows / WSL / RTX 4070 SUPER)"]
        SIM["4-DOF Kinematic & Grasp Policy Env"]
        TRAIN["PyTorch Policy Distillation (v1 -> v2 -> v3)"]
        GCC["WSL arm-none-eabi-gcc Reproducible Firmware Build"]
        CI["1,200+ Automated Python & C Host Unit Tests"]
    end

    subgraph L2["Edge Perception & Autonomy (Raspberry Pi 5 · ARM64 · ROS 2 Jazzy)"]
        CAM["8092 OpenMV Camera Bridge (640x480 VGA)"]
        DET["8098 Dual-Mode ONNX Detector (search640 + grasp320 + Async Prefetch)"]
        CTRL["8099 Unified Auto-Grasp Console (Smart Search + Scheme-3 Orbit + 2D Map + KPI)"]
        CAL["8095 Supervised Hand-Eye Calibration Station"]
        HUB["8100 Read-Only Observation Portal"]
    end

    subgraph L1["Real-Time Control (STM32F103RC · Custom Firmware build6)"]
        UART["UART1 115200 (16-Slot Queue + ISR $DST! Preemption)"]
        PID["50Hz 4-Wheel Encoder PID + Zero-Rest Clear + Deadzone Feedforward + 500ms Watchdog"]
        SERVO["UART5 ZX Bus Servos (4 Active Arm Axes + Gripper; Broken ID 4 Excluded)"]
    end

    TRAIN -->|"ONNX Runtime ARM64 (p50 0.09 ms)"| CTRL
    GCC -->|"Pi stm32flash DTR/RTS Auto-ISP + SHA256 Readback"| UART
    CAM --> DET --> CTRL
    CTRL <-->|"20Hz Watchdog Keepalive / Grouped Sync Servo Frames / $C26DIAG!"| UART
    UART --> PID
    UART --> SERVO
```

---

## Key Highlights & Verified Metrics

### 1. Real-Hardware Closed-Loop Visual Servoing & Grasp
- **Verified real-hardware run**: Autonomous search → pitch down → fine visual alignment (`X=174.8 mm, Y=-0.5 mm, θ=-1.9°`) → `onnx_4dof_v2` 4-axis grasp → visual grasp confirmation in **18.48 s, 0 retries** (`DONE`).
- **3-Layer Near-to-Far Smart Search**: `SCAN_NEAR` (low-pitch 12–35 cm direct acquisition) → `SCAN_FAR` (`search640` far detection + base-yaw `ID 0` sweep without spinning wheels) → `SEARCH_SPIN` (segmented chassis rotation with pause-and-check).
- **Scheme-3 3D Unprojection & Far-Edge Anchoring** (`visual_servo_nav/cube_yaw_estimator.py`): Unprojects HSV cube contours onto the physical `z = desk_z + 30 mm` plane under a 24.7° oblique view and anchors the two far top edges to eliminate side-skirt bias — cutting center error from `4.9–20.6 mm` to **`≤1.1 mm`** and yaw error to **`≤0.4°`**. Enables mecanum orbiting when $|\theta| > 10^\circ$ so a 4-DOF arm (broken `ID 4` wrist-roll excluded) always grasps perpendicular to a cube edge.
- **Anti-Jitter Servoing**: 3-frame wrap-aware circular median filter for $(X, Y, \theta)$, 70 mm nearest-neighbor multi-cube target lock, chassis `TwistSlewLimiter` (immediate bypass on zero-twist / E-stop) + near-field PD damping, and async frame prefetch + bridge-restart self-healing in `8098`.

### 2. 4-DOF Grasp Policy Distillation (`v1 → v2 → v3`)
Trained on RTX 4070 SUPER (`c26_isaac/scripts/*_v3.py`, 386k samples, continuous canonical expert + differentiable fingertip loss + decoupled proprio anti-leak training) and deployed via **ONNX Runtime ARM64** (`models/s2_ff_target_4dof_v3.onnx`):

| Policy | Protocol (100 targets × 3 X-bias: 0 / +25 / +35 mm) | Median (mm) | P95 (mm) | Max (mm) | Soft-Limit / ID4 Violations | Gate |
|---|---|---:|---:|---:|:---:|:---:|
| `v1` | Legacy manual $\Delta X$ | 0.8365 | 2.8349 | 4.9709 | 0 / 0 | FAIL |
| `v2` | 180° vertical + axial tip offset | 0.2713 | 0.9235 | 4.5155 | 0 / 0 | FAIL |
| **`v3`** | **Zero-manual-offset (`tip_x_bias_m` conditioned)** | **0.2601** | **0.4770** | **0.7732** | **0 / 0** | **PASS** |
| **`v3` (zeroed)** | **Anti-leak zeroed proprio** | **0.2704** | **0.4868** | **0.6280** | **0 / 0** | **PASS** |

- Theoretical integer-PWM quantization floor: **P95 = 0.4724 mm**.
- Raspberry Pi 5 ARM64 verification (`models/arm_4dof_v3/verify.py`): **5/5 SHA256 PASS**, PyTorch↔ORT parity max diff **`5.96e-07 < 1e-4`**, 8/8 invalid-input rejections, `ID 4 ≡ 0.0`.

### 3. Eye-in-Hand Calibration & LOO Outlier Audit
- Tsai-Lenz + Huber LM calibration (`calibration/eye_in_hand_c26_20261208.json`): stationary-board multi-pose consistency **median `1.302 mm` / P95 `2.532 mm` / max `2.999 mm`** (gate ≤2.0 / ≤3.0 mm).
- Read-only Leave-One-Out + Huber IRLS audit (`calibration/analyze_hand_eye_outliers.py`): removing Sample #1 drops max error `-32.9%` (`2.999 → 2.013 mm`) while base-frame translation shifts by only **`0.375 mm`**.

### 4. STM32F103RC Firmware (`build5 → build6`) & Fail-Closed Safety
- **`build6` (`stm32_flash/overrides/`)**: Skips 150 ms blocking soft-I2C `OLED_CLS()` while armed (fixed-width overwrite when idle), expands `UART_QUEUE_DEPTH` `4 → 16` while preserving ISR `$DST!` zero-queue emergency preemption, adds zero-rest incremental PID clear + conservative low-speed static-friction deadzone feedforward (`MOTOR_DEADZONE_PWM=200`, `MIN_CMD=15`), and compiles reproducibly via WSL `arm-none-eabi-gcc` (47 host C safety tests, flashed via Pi `stm32flash` with byte-for-byte SHA256 readback `diff_bytes=0`).
- **Arm Transport Smoothness**: `ArmExecutor` differential channel skip (`pwm_deadband=3`), grouped 40 ms synchronized emission `((0,1),(2,3),(5,))` preventing daisy-chain bus brownout, adaptive displacement-based duration, and 80 ms `$Car:` quiet window in `MotionLink`.
- **Fail-Closed Safety**: Cold boot defaults to `unlocked=false` / `motion_enabled=false` (`ttyUSB0` unheld), broken `ID 4` structurally blocked at planning/execution/transport layers, `[900, 2100]` PWM soft limits, `Esc` hardware E-stop, and **25/25** Pi cold-boot readiness checks.

---

## Repository Structure

```text
├── visual_servo_nav/          # Core autonomy: 8099 console, smart search, Scheme-3 3D yaw,
│                              #   HandEyeGraspBridge (IK + ONNX v1/v2/v3), ArmExecutor,
│                              #   MissionKpiStore (JSONL + CSV), 2D tactical mini-map
├── calibration/               # 8095 modular hand-eye station (4 modules), FK/IK, Tsai-Lenz,
│                              #   accepted calibration JSONs, LOO outlier audit tool
├── stm32_flash/               # STM32F103RC build6 overrides, reproducible GCC build script,
│                              #   47 host-compiled C safety tests, build6_artifacts/
├── c26_test_hub/              # 8100 read-only portal & 8098 dual-mode ONNX detector
│                              #   (async frame prefetch + camera-bridge rewind recovery)
├── c26_isaac/                 # MotionLink serial protocol, 4-DOF grasp policy v1/v2/v3
│                              #   training/export/eval scripts, Isaac Sim env utilities
├── models/                    # Accepted ONNX policies (v1/v2/v3) + verify.py + model cards
├── navigation_optimization/   # PoseJumpGuard, ObstacleGuard, preview controller & tests
├── deploy/pi/                 # systemd user units, sync_to_pi.py, 25-check verify-cold-boot.sh
├── visual_alignment/          # Canonical 320x240 ONNX cube detector runtime
└── docs/                      # Architecture notes, onboarding & C26_PROJECT_RESUME_BRIEF.md
```

---

## Quick Verification (Offline, Zero Hardware Required)

```bash
# 1. Core autonomy, 8099 console, KPI, ONNX v1/v2/v3 bridge & ArmExecutor
python -B -m pytest -q -p no:cacheprovider \
  c26_isaac/test_control_link.py \
  visual_servo_nav/tests/test_arm_executor.py \
  visual_servo_nav/tests/test_hand_eye_bridge.py \
  visual_servo_nav/tests/test_auto_grasp_controller.py \
  visual_servo_nav/tests/test_mission_kpi.py \
  visual_servo_nav/tests/test_auto_grasp_web_kpi.py

# 2. Calibration, LOO outlier audit & 8098/8100 hub services
python -B -m pytest -q -p no:cacheprovider calibration/ c26_test_hub/tests/

# 3. STM32F103RC firmware host C safety suite (requires GCC / MinGW)
python -B -m pytest -q -p no:cacheprovider stm32_flash/

# 4. Deployment & 25-check cold-boot contract tests
python -B -m pytest -q -p no:cacheprovider deploy/pi/tests/ visual_servo_nav/tests/test_cold_boot_script.py

# 5. Standalone v3 ONNX policy contract, parity & safety verification
python -B models/arm_4dof_v3/verify.py --threads 2 --ticks 100
```

> **Hardware Qualification Note**: Single-cube autonomous grasp (`onnx_4dof_v2`, 18.48 s), Eye-in-Hand calibration, STM32 `build6` flash + readback, and Raspberry Pi 5 ARM64 ONNX `v3` verification are validated on physical hardware. Multi-cube drop-zone delivery, ROS 2 `/scan` avoidance, and full-bench `v3` dynamic grasping are verified offline/in-unit-tests and pending final bench qualification.

---

## Documentation
- Detailed Project & Engineering Overview: [docs/C26_PROJECT_RESUME_BRIEF.md](docs/C26_PROJECT_RESUME_BRIEF.md)
- Developer Onboarding & Safety Invariants: [PROJECT_ONBOARDING.md](PROJECT_ONBOARDING.md)
- Policy v3 Evaluation & Calibration Outlier Audit: [models/arm_4dof_v3/REPORT.md](models/arm_4dof_v3/REPORT.md) · [models/arm_4dof_v3/hand_eye_outlier_audit.md](models/arm_4dof_v3/hand_eye_outlier_audit.md)
