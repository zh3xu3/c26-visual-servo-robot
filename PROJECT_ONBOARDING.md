# C26 智能底盘 + 机械臂视觉抓取项目总览（Agent 协作入职手册）

> **给所有新接入本项目的 AI Agent / 协作者**：本文档是 C26 项目的**唯一当前真相入口**（更新于 `2026-12-12`，基于分支 `codex/visual-servo-nav-20261122`，核心基线 `c749c24`）。仓库内包含早期 Isaac Sim 仿真探索、历史调试日志与现役真机生产模块，**动手前请务必先核对第 1～3 节的活跃边界与安全红线**，不要误改历史归档或只读标定真值。

---

## 1. 仓库与工作树定位（先看这里！）

- **唯一活跃开发工作树**：`D:/c26_isaac/.worktrees/codex/visual-servo-nav-20261122`
- **活跃 Git 分支**：`codex/visual-servo-nav-20261122`（最新核心基线：`c749c24`）
- **注意主目录**：`D:/c26_isaac` 检出的是旧 `master`（`28efe43`），**不要在旧 `master` 上开发**。
- **验收证据与大文件仓库**：`D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/`（存放数据集、训练产出 ONNX、评测报告、树莓派盘点与 SSH 工具，不纳入 Git 源码库）。
- **根目录特殊文件**：工作树根目录下的 `yolo26n.pt` 为未跟踪文件，**严禁删除、修改或 `git add`**。

---

## 2. 系统总体架构与当前进度

```mermaid
flowchart LR
    subgraph Pi["树莓派 (zh3@100.97.4.90 · ARM64)"]
        OMV["OpenMV H7 (/dev/ttyACM1)<br/>8092 相机桥 (640x480 / 320x240)"]
        DET["视觉检测 (8098)<br/>search640 + grasp320"]
        CU["方案三 3D 方块偏航估计<br/>cube_yaw_estimator.py (严格只读)"]
        HE["眼在手上运动学 + 4轴抓取桥<br/>EyeInHandKinematics + HandEyeGraspBridge<br/>(180° 垂直优先 4 轴 IK + 指尖轴向补偿 / s2_ff_target_4dof.onnx)"]
        ORCH["端到端编排器<br/>MissionOrchestrator"]
        NAV["地图导航 + 防跳变守卫<br/>navigation_optimization/pose_guard.py"]
        W8100["8100 统一观察总控台<br/>严格无动力 motion_enabled=false / hardware_io=false<br/>首页只读 GET /api/portal 端口卡片"]
        W8095["8095 受监督机械臂调姿/标定/试抓台<br/>默认锁定 unlocked=false"]
        W8099["8099 受监督全自动寻块/绕角/垂直抓取控台<br/>启动即 idle/locked · 默认 dry_run"]
    end

    subgraph MCU["STM32F103RC (build5 · /dev/ttyUSB0)"]
        FW["受控安全固件 c26-20261123-f01f02<br/>500ms 看门狗 / ISR $DST! 锁存 / $C26DIAG!"]
    end

    subgraph HW["物理执行机构"]
        WHEEL["4 轮麦轮底盘 ($Car:)"]
        ARM["4 轴有效总线舵机机械臂 (UART5 PC12)<br/>ID 0~3 + ID 5 夹爪 (ID 4 损坏已禁用)"]
    end

    OMV --> DET --> HE --> ORCH
    DET --> CU --> W8099
    HE --> W8099
    NAV --> ORCH
    OMV --> W8100
    DET --> W8100
    OMV --> W8095
    HE --> W8095
    W8100 -. "只读 /healthz 探测 + 跳转链接" .-> W8095
    W8100 -. "只读 /healthz 探测 + 跳转链接" .-> W8099
    W8095 -- "人工解锁后受监督控制" --> FW
    W8099 -- "人工启动会话后受监督控制（要求 8095 已锁停）" --> FW
    ORCH -. "待实验室标定后联调" .-> FW
    FW --> WHEEL
    FW --> ARM
```

### 各子系统当前状态一览

| 子系统 | 状态 | 核心指标 / 关键事实 | 负责人机边界 |
|---|---|---|---|
| **STM32 安全固件 (`build5`)** | ✅ 已烧录实机验收 | `c26-20261123-f01f02`，字节回读 0 差异，`$C26DIAG!` 只读能力探测已验证（`c26_isaac/control_link.py`、`calibration/arm_hand_eye_web.py`） | 禁止重新烧录或修改协议 |
| **双模视觉检测 (`search640` / `grasp320`)** | ✅ 已部署树莓派验收 | 60 图隔离集 `98.46%` 召回、`0/8` 空帧误报；`grasp320` Pi CPU `49.1 ms` (~12 FPS) | 已就绪 |
| **地图导航与防跳变 (`pose_guard.py`)** | ✅ 树莓派离线回放通过 | ARM64 回放 `32/32` 通过、`10/10` 位姿跳变拦截通过 | 待与底盘实车联调 |
| **眼在手上手眼标定 (`HC070-3.75`)** | ✅ 真机实测 PASS | 9 组静止板中位 **`1.302 mm`** / 最大 `2.999 mm`；独立三姿态螺丝实测极差 **`X=1.17 mm / Y=1.68 mm`** | 只读真值，勿篡改 |
| **4 轴抓取模型 (`s2_ff_target_4dof.onnx`)** | ✅ 离线 + Pi ARM64 通过 | 100 目标中位 `0.42 mm`（加噪 `2.01 mm`），`ID 4` 硬锁 0，Pi 单步 p50 **`0.0902 ms`**（P95 `0.1111 ms`） | `hardware_qualified=false`，待实验室真机首抓 |
| **4 轴解析 IK（180° 垂直优先 + 指尖轴向补偿）** | ✅ 离线单元测试通过 | `calibration/arm_hand_eye_tool.py`：`preferred_pitch_deg=170°` 起搜索、优先 ≤180° 前倾解、`tip_axial_offset_mm` 沿腕轴修正指尖；`ID 4` 结构性排除 | 只读算法，真机下发须经控台 |
| **端到端编排器 (`MissionOrchestrator`)** | ✅ 离线全分支回归通过 + 🧩 三块执行胶水已补齐（离线） | 10/10 正反例闭环；新增 `ArmExecutor` / `NavAdapter` / `LiveDetectionStream`，默认 `motion_enabled=False` 干跑 | 待实验室实车串联（`hardware_qualified=false`） |
| **方案三 3D 方块偏航估计 (`cube_yaw_estimator.py`)** | ✅ 离线实现（严格只读） | 轮廓点经眼在手上外参反投影到基座水平面 → 毫米级矩形拟合 → 麦轮绕角至边垂直；不开串口、不发 `$C26ARM!`/`$Car:`/舵机帧 | 绕角运动只经受监督控台 |
| **全自动抓取控台 (`auto_grasp_controller.py` + `auto_grasp_web.py`, `8099`)** | ✅ 离线闭环与安全门禁通过；⏳ 未真机 | 启动即 idle/locked、默认 `dry_run`、模式 `dry_run/align_only/full_grasp`、粘滞急停；实机模式要求 `calibrated=true` 且 `8095` 已锁停 | 必须人在现场启动会话 |
| **`8100` 只读门户 (`GET /api/portal`)** | ✅ 只读实现 | 首页探测 `8095/8099` 的 `/healthz` 并给跳转链接；总控台仍 `motion_enabled=False`、`hardware_io=False`，不代理写/运动请求 | 只读，不构成控制入口 |
| **`deploy/pi/` 标准化部署** | ✅ 离线脚本 + 冷启动门禁 | `c26-arm-hand-eye.service`（`8095` 启动即锁定）、`c26-auto-grasp.service`（`8099` 启动即 idle）、`sync_to_pi.py`（默认 dry-run）、`verify-cold-boot.sh`（**25 项只读门禁 = 22 项基线 + 3 类新增**：导入 / 标定配置 / 8099 锁定；后两项在对应对象在线/存在时执行） | 部署本身不授权运动 |
| **底盘视觉伺服标定 (`visual_servo_config.json`)** | ✅ 方向符号已垫空四轮核对（2026-12-09）；⏳ 接近参数待现场 | Pi 持久化 `/home/zh3/c26_deploy/visual_servo_config_calibrated.json`：`calibrated: true`、`signs = {"vx":1,"vy":1,"omega":1}`（证据 `chassis-calib-20261209/chassis-calib-evidence.json`）；仓库模板 `visual_servo_config.json` 保持 `"calibrated": false` 保护态；schema `signs.vx/vy/omega ∈ {1,-1}`（`visual_servo_nav/config.py`） | 只读真值，现场标定才可翻转 |
| **真机 +50 mm 悬停 & 夹爪实抓** | ⏳ 待回实验室验证 | `8095` 已提供点击反算、解析/ONNX 对比、悬停验点与分步试抓 | 必须人在现场确认 |

> **回归验收 2026-12-12 实测**：五套全绿 **1,106 passed，exit 0**（calibration 55 + c26_test_hub 156 + visual_servo_nav/tests 518 + navigation_optimization 334 + stm32_flash 43）；相对 1,077 基线，Track-3 新增 `8100` 门户 21 项 + 冷启动契约 4 项，另 4 项来自并发校准台单元测试；`deploy/pi/tests` 57 passed exit 0（部署工具/单元契约单列，不并入五套）。

---

## 3. 硬件真值与不可违背的安全红线

### 3.1 实机硬件与标定真值（实测锁定）
- **相机**：OpenMV H7（`/dev/ttyACM1`，由 `8092` 桥接），已标定 640×480 内参 `calibration/charuco_intrinsics_640x480.json`（`RMS = 0.4799 px`，`rotation_degrees = 180`）。
- **机械臂几何**：连杆 `L0 = 100.0, L1 = 105.0, L2 = 88.0, L3 = 155.0 mm`（坐标系：`+X` 前、`+Y` 左、`+Z` 上）。
- **眼在手上外参**（`calibration/eye_in_hand_c26_20261208.json`，会话 `eih_20261208T085843Z`）：
  - `T_cam2gripper_mm` 平移：`[-19.369, 4.818, -70.934] mm`
  - 欧拉角 XYZ：`[-5.247°, -1.130°, -93.183°]`
  - 实测桌面平面：`desk_z_mm = -79.4 mm`（30 mm 方块抓心约 `-64.4 mm`）
- **ZX 串行总线舵机实机参数**（`UART5 / PC12`，`115200 bps`，**`270°` 模式 = `7.407 μs/°`**，软限位 `[900, 2100]` ≈ `±81°`）：
  - `ID 0` (`base_yaw`)：`enabled=true, zero=1500, sign=+1`
  - `ID 1` (`shoulder_pitch`)：`enabled=true, zero=1500, sign=-1`
  - `ID 2` (`elbow_pitch`)：`enabled=true, zero=1500, sign=+1`
  - `ID 3` (`wrist_pitch`)：`enabled=true, zero=1500, sign=-1`
  - **`ID 4` (`wrist_roll`)：硬件已损坏，`enabled=false`，永久锁定 `0°`，严禁向串口发 `#004` 指令！**
  - `ID 5` (`gripper`)：`enabled=true, zero=1500, sign=+1`（默认 `open=1250 / close=1750`，待现场微调保存）
- **STM32 串口通信约束**（`/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0` → `/dev/ttyUSB0`）：
  - `UART_QUEUE_DEPTH = 4` 且主循环每 `1.5 s` 刷软件 I2C OLED（阻塞 ~60–100 ms），多舵机连续发送必须限速 `≥100 ms` 并穿插零轮速保活 `$Car:0.000000,0.000000,0.000000,0.000000!`（看门狗 `500 ms`）。
  - 禁止频繁开关串口（Linux `ch341` 驱动打开时会拉 RTS 导致 STM32 复位）。

### 3.2 Agent 安全红线（强制遵守）
1. **严禁自主驱动真实硬件**：未经操作员明确现场授权，**严禁发送 `$C26ARM!`、`$Car:` 非零速度或 `#xxxPxxxxTxxxx!` 舵机指令**；部署或重启 `8095` 后必须核验 `unlocked: false` 且 `fuser /dev/ttyUSB0` 占用为 `0`。
2. **严禁破坏 `8100` 无动力边界**：`c26_test_hub`（`8100`）必须永远保持 `motion_enabled=False`、`hardware_io=False`。
3. **严禁擅改只读契约与真值**：不得擅自修改 `visual_servo_config.json`（保留 `c26-visual-servo-config-v1` 契约以免破坏 `visual_servo_nav` 的 518 项测试）、`calibration/eye_in_hand_c26_20261208.json`、`calibration/charuco_intrinsics_640x480.json` 与 `stm32_flash/` 固件。
4. **软件测试 ≠ 真机验收**：所有离线/仿真通过结果必须显式标注 `hardware_qualified=false`，不得放宽门禁阈值（手眼 `2–3 mm`、4 轴策略中位 `≤ 2.5 mm` / P95 `≤ 4.0 mm`、软限位违例 `= 0`、`ID 4` 非零 `= 0`）。
5. **`8099` 端口互斥与串口独占**：旧 `c26-test-chassis.service`（`chassis_power_web` 假串口后端）与本轮 `c26-auto-grasp.service` 都绑定 `127.0.0.1:8099`，**两者绝不能同时运行**；标准化部署后 `8099` 归自动抓取控台，chassis 不再启用。启动 `8099` 实机会话前必须确认 `8095` 已锁停（`unlocked=false`）且 `/dev/ttyUSB0` 无占用。

---

## 4. 现役生产代码地图（Active Code — 日常开发只看这些目录）

### 4.1 `calibration/` — 手眼标定、4 轴运动学与 `8095` 调姿台
| 文件 | 作用 |
|---|---|
| `charuco_intrinsics_640x480.json` | 640×480 相机内参真值（只读） |
| `eye_in_hand_c26_20261208.json` | 验收通过的眼在手上手眼外参 + 4 轴舵机配置（只读真值） |
| `arm_hand_eye_tool.py` | 内参/外参加载、`EyeInHandKinematics`（4/5 轴 FK、像素反投影到桌面 3D、4 轴解析 IK：180° 垂直优先 + 指尖轴向 `tip_axial_offset_mm` 补偿）、`validate_servo_calibration`、`classify_grasp_outcome` |
| `arm_hand_eye_web.py` | `127.0.0.1:8095` 受监督机械臂调姿、手眼标定、点击 3D 反算、解析/ONNX 对比、`+50 mm` 悬停验点、分步试抓与夹爪标定服务；启动即 `unlocked=false`，`--hardware` 仅选择真实串口工厂，解锁前不发任何舵机帧 |
| `test_arm_hand_eye_tool.py` / `test_arm_hand_eye_web.py` | 55 项单元测试（涵盖 FK/IK、软限位、急停、`ID 4` 屏蔽、悬停与分步抓取契约；含并发校准台新增用例） |

### 4.2 `visual_servo_nav/` — 视觉伺服、抓取桥梁与端到端编排
| 文件 | 作用 |
|---|---|
| `config.py` / `../visual_servo_config.json` | 底盘视觉伺服 fail-closed 配置解析（`c26-visual-servo-config-v1`）；`signs.vx/vy/omega` 逐轴强制 `∈ {1,-1}`，其余字段保持原契约 |
| `dual_mode.py` / `dual_mode_cli.py` | 双模协调器：`SEARCH_HIGH_RES (640)` → `BRAKE_SWITCH` → `GRASP_HIGH_FPS (320)` |
| `detectors.py` / `targeting.py` / `live_producers.py` | `search640` / `grasp320` ONNX 推理、防同色多目标歧义选择、实时帧接入 |
| `control.py` / `runner.py` / `stopping.py` / `obstacles.py` / `arm_pose.py` | 视觉伺服控制律、停止确认、激光避障门控与机械臂巡航姿态核验 |
| `hand_eye_bridge.py` | **视觉→机械臂核心桥梁**：`HandEyeGraspBridge`、`Onnx4DofPolicySolver`（SHA256 校验 + fail-closed）、`compare_solvers()`、`plan_4axis_grasp()` |
| `mission_orchestrator.py` | **端到端任务状态机**：串联导航、双模视觉伺服、4 轴抓取、抓空有界重试、放置释放与 `FAULT_STOP / ESTOP_LOCKED` |
| `cube_yaw_estimator.py` | **方案三 3D 方块偏航估计（严格只读）**：8098 检测 → 轮廓点经眼在手上外参反投影到基座水平面 → 毫米级矩形拟合 → 麦轮绕角至边垂直；不开串口、不发 `$C26ARM!`/`$Car:`/舵机帧、永不寻址 `ID 4` |
| `auto_grasp_controller.py` | **全自动寻块 → 绕角 → 垂直抓取闭环控制器**：`IDLE → ARM_TO_SEARCH → SEARCH_SPIN → APPROACH_FAR → BRAKE_AND_PITCH_DOWN → FINE_ALIGN_AND_ORBIT → STOP_AND_PLAN → GRASP_EXEC → VISUAL_VERIFY → DONE`，终态锁存 `FAULT_STOP / ESTOP_LOCKED`；实机模式要求 `chassis_calibrated=True` |
| `auto_grasp_web.py` | `8099` 受监督 Web 控台：启动即 idle/locked（零串口 I/O）、默认 `dry_run`，模式 `dry_run/align_only/full_grasp`、粘滞急停（`$DST!`）；实机开始前要求 8095 已锁停 |
| `tests/` | 518 项单元测试（含 `test_hand_eye_bridge.py`、`test_mission_orchestrator.py`、`test_cold_boot_script.py`；本轮冷启动契约 +4） |

### 4.3 `c26_test_hub/` — `8100` 统一只读观察总控台
| 文件 | 作用 |
|---|---|
| `server.py` / `pages.py` / `panels.py` / `catalog.py` | 127.0.0.1:8100 统一只读 Web 总控台（严格 `motion_enabled=False`） |
| `server.py` 的 `GET /api/portal` | 首页只读端口卡片：探测 `8095 / 8099` 的 `/healthz` 并给出跳转链接；总控台仍 `motion_enabled=False`、`hardware_io=False`，不代理任何写/运动请求 |
| `hand_eye.py` / `hand_eye_page.py` | `HC070-3.75`（无聚类 `SYMMETRIC_GRID` + `IPPE/LM`）与 ChArUco 检测、只读标定观察页及已验收外参暴露 |
| `detector.py` / `detector_service.py` / `camera.py` / `arm_replay.py` / `diagnostics.py` | 检测/相机/离线回放与诊断服务 |
| `tests/` | 156 项单元测试（含本轮新增 `test_portal.py` 21 项只读门户契约） |

### 4.4 `navigation_optimization/`、`stm32_flash/`、`c26_isaac/scripts/`、`deploy/pi/`
- **`navigation_optimization/`**：`pose_guard.py`（里程计/定位跳变守卫）、`controller.py`、`clearance_guard.py`、`runtime.py`、`qualification.py`。
- **`stm32_flash/`**：`overrides/`（受控 `build5` 源码）、`y_servo.c/.h`、`build_firmware.py`、`bench_accept_build4.py` 及 10 份固件安全单测。
- **`c26_isaac/scripts/`（4 轴抓取现役训练链）**：
  - `c26_4dof_grasp_env.py`（与实机完全对齐的 4 轴环境）
  - `train_4dof_grasp_policy.py`（BC 预热 + 精确解投影监督精修）
  - `export_4dof_grasp_onnx.py`（导出 ONNX + `parity.npz` + `verify.py` + `SHA256SUMS.json`）
  - `eval_4dof_grasp_policy.py`（100 目标 ONNX vs 解析 IK 同集评测）
- **`deploy/pi/`（2026-12-12 标准化部署）**：
  - `verify-cold-boot.sh`：树莓派冷启动只读门禁，**25 项 = 22 项基线 + 本轮新增 3 类**（`cube_yaw_estimator`/`auto_grasp_controller` 导入、标定配置有效性、`8099` 的 `/healthz` 解锁/运动门；其中 8099 控台与标定配置两项在对应对象在线/存在时执行），含手眼与 4 轴 ONNX SHA256 检查；`fuser`/`lsof` 缺失时明确 FAIL，不再静默假通过。
  - `c26-arm-hand-eye.service`：`8095` 受监督手眼台，仅回环（`--host 127.0.0.1 --port 8095 --hardware`），启动即锁定；`--hardware` 只选真实串口工厂，不解除锁定、冷启动不写串口。
  - `c26-auto-grasp.service`：`8099` 自动抓取控台，仅回环，启动即 idle/locked，显式使用 `/home/zh3/c26_deploy/visual_servo_config_calibrated.json`（仓库模板 `calibrated=false` 不得用于运动）；与 `c26-test-chassis.service` 的 `8099` 占用互斥，二者绝不能同时运行。
  - `sync_to_pi.py`：本轮标准化同步脚本，默认 dry-run、SHA256 清单、远端备份目录、重启+校验命令；凭据只经参数/环境变量，无明文密码。
  - `c26-test-hub.service`、`install-c26-test-hub.sh`：安装脚本只 enable `c26-test-hub`，并显式 disable `c26-test-chassis` 等子服务，避免 `8099` 冲突。

---

### 4.5 执行胶水模块（2026-12-09 新增，全部只读/干跑可验证）

| 文件 | 作用 |
|---|---|
| `visual_servo_nav/arm_executor.py` | `ArmExecutor` 实现 `MissionOrchestrator.arm.execute_step()`：持久单串口、每帧复验 `@C26:ARMED:1!`、≥100 ms 帧间隔 + 零轮速保活、软限位 `[900,2100]`、`ID 4` 结构性拦截、异常即 `$DST!` 锁存；`build_servo_config()` 从持久化标定生成 MotionLink 通道表。`motion_enabled=False` 时零字节写入 |
| `visual_servo_nav/nav_adapter.py` | `NavAdapter`：目标点 `(x,y,yaw)` + 实时位姿 + `navigation_optimization.pose_guard.PoseJumpGuard` 防跳变 + 360° `ObstacleGuard` 门控；无扫描/无位姿一律判"禁止运动"而非"畅通" |
| `visual_servo_nav/detection_stream.py` | `LiveDetectionStream` 包装 `8098 /detect`，输出编排器帧；帧过期丢弃、重复 `frame_id` 丢弃、捕获时间不回退、超时退出 |
| `visual_servo_nav/live_producers.py` | 新增 `Ros2ScanProducer`（`/scan` 订阅或注入源，无 rclpy 时优雅降级并保持 fail-closed）；原有 `DiagWheelFeedbackProducer` 读取 `$C26DIAG!` 实测轮速 |

用法要点：
- 编排器新增 `run_full_mission(..., nav_adapter=...)`，不传时保持原有固定速度桩路径（向后兼容）。
- `MissionConfig.zone_xy_mm` 指定 `NAV_TO_ZONE` 目标点（毫米），`drop_zone_xy_mm` 为投放点。
- CLI 支持 `--scan ros2:///scan`（实时扫描）与 `--feedback live://wheel`（实时轮速）；两者都必须通过 `live_producer_availability()` 的真实能力探测，回放文件永远不能授权运动。
- `hand_eye_bridge` 的 `summary` / `plan_4axis_grasp` / `compare_solvers` 新增 `gripper_calibrated` 与 `gripper_source`（`calibrated` / `default_fallback`），不再把默认夹爪参数伪装成已标定。

## 5. 仿真资产、数据集、训练模型与验收证据索引

### 5.1 Isaac Sim 仿真与历史训练资产（位于本仓库，供参考/仿真研究）
| 路径 | 内容 | 使用说明 |
|---|---|---|
| `assets/usd/c26.usd`、`c26_isaac/assets/{urdf,usd}/` | C26 机器人 USD / URDF 3D 物理模型 | Isaac Sim 仿真用 |
| `c26_isaac/env/` | `parallel_nav_env.py`、`hierarchical_nav_env.py`、`combined_nav_grasp_env.py`、`visual_grasp_env.py` 等 | 早期 GPU 并行导航与联合抓取仿真环境 |
| `c26_isaac/navigation/` | `astar_planner.py`、`global_navigator.py`、`waypoint_tracker.py` | 2D 栅格 A* 与航点跟踪 |
| `c26_isaac/models/` | `lidar_nav_models.py`、`hierarchical_models.py`、`visual_arm_models.py` | 仿真 RL 网络结构定义 |
| `checkpoints_isaac/` | 历史 PPO 导航权重（`c26_ppo_*.pt/.onnx`、`manager_ppo_*.pt`）及旧 5 轴机械臂权重（`arm_actor_v2~v5.pt`、`grasp_actor_*.onnx`） | **仅作历史参考；旧 5 轴权重依赖已坏 ID 4，严禁直接上现役 4 轴真机** |
| `models/LocateAnything-3B/` | 历史 VLM 检测模型 | 早期桌面端实验，树莓派实机未采用 |
| `graphify-out/` | 早期代码知识图谱（`GRAPH_REPORT.md` / `graph.json`） | 主要覆盖旧 `c26_isaac/` 仿真层，不含近期 `visual_servo_nav/` 与 `calibration/` 新增模块 |

### 5.2 现役数据集、已验收模型与证据（`D:/c26_isaac/.validation/visual-servo-nav-dsh-20261122/`）
| 路径 | 内容与关键产物 |
|---|---|
| `dataset-20261125/` | 实拍 OpenMV 640×480 方块数据集（`vga640_20261125.tar.gz`、`raw/`、`prepared/`、`prepared_320/`）、`search640_model/`、`grasp320_model/`（`model_grasp_320.onnx`, sha256 `62a01ed9...1e9d`） |
| `arm-4dof-grasp-20261208/` | 已验收 4 轴抓取模型包：`s2_ff_target_4dof.onnx`（sha256 `5b1d349c...2d3d`）、`parity.npz`、`verify.py`、`model-card.json`、`SHA256SUMS.json`、`eval_100_targets.py`、`checkpoints/best.pt`、`REPORT.md` |
| `chassis-calib-20261209/` | 底盘方向符号垫空核对证据：`chassis-calib-evidence.json`（`build5` 实测轮速、`verified_signs` 全 +1、`search/align` 姿态 PWM、8095 `unlocked:false` 探测）与 `visual_servo_config_calibrated.json`（`calibrated: true`，Pi 部署路径 `/home/zh3/c26_deploy/visual_servo_config_calibrated.json`） |
| `e2e-grasp-integration-20261208/` | 端到端集成验收证据：`REPORT.md`、`acceptance-summary.json`、`eval/e2e-offline-regression.json`、`eval/pi-dryrun-report.json`、`logs/` |
| `optimizations-20261126/` | 实机全盘优化报告：`PI_ONBOARD_INVENTORY_20261126.md`、`detector_head_to_head_20261126.json`、`stm32_build5_flash_and_readonly_20261126.json`、`pi_arm64_nav_replay_20261126.json` |
| `test-hub/tools/pi_ssh.py` | 树莓派 SSH / SFTP 自动化运维工具（校验 `known_hosts`） |

### 5.3 历史遗留 / 勿混用清单
以下目录和文件属于早期调试留痕，**新 Agent 请勿引用、修改或纳入现役链路**：
- 根目录散落脚本与日志：`fix_*_rpi.py`、`exec_main_rpi*.py`、`test_frame*.jpg`、`debug_*.txt`、`arm_training_*.log`、`grasp_training*.log`、`c26_isaac/train_*.log`（含 4.2 GB 的 `train_phase1.log`）
- 旧固件原厂备份：`stm32_complete_project/`、`stm32_complete_project.zip`、`C26 V5.zip`
- 旧实验目录：`recovery_experiment/`、`visual_alignment/`、`chassis_power_web/`、`deployment/`（历史打包/演练工具集，保留兼容测试即可）

---

## 6. 树莓派实机部署拓扑（`zh3@100.97.4.90`）

- **代码目录**：`/home/zh3/c26_test_bench`
- **Python 虚拟环境**：`/home/zh3/c26_deploy/.venv/bin/python`
- **模型与标定目录**：
  - 视觉模型：`/home/zh3/c26_deploy/{grasp320, search640, releases/readiness-v12-r5-20261021}`
  - 4 轴抓取模型：`/home/zh3/c26_deploy/validation/arm-4dof-grasp-20261208-r1/s2_ff_target_4dof.onnx`
  - 眼在手上标定：`/home/zh3/c26_deploy/test-hub/hand_eye_arm/latest_eye_in_hand_result.json`
  - 底盘视觉伺服标定（只读真值）：`/home/zh3/c26_deploy/visual_servo_config_calibrated.json`（`calibrated: true`、`signs` 全 `+1`）
- **核心本机回环服务（全部仅绑定 `127.0.0.1`，通过本机 SSH 隧道访问）**：
  - `8092`：OpenMV 相机流桥接（`/dev/ttyACM1`）
  - `8098`：视觉检测服务（`grasp320` / `search640`）
  - `8095`：`c26-arm-hand-eye.service`（标准化 unit；受监督 4 轴调姿、手眼标定与分步试抓台，启动即 `unlocked: false`）
  - `8099`：`c26-auto-grasp.service`（本轮标准化 unit；受监督全自动寻块/绕角/垂直抓取控台，启动即 idle/locked）。**旧 `c26-test-chassis.service`（`chassis_power_web` 假串口后端）同样绑定 `8099`，二者互斥、绝不能同时运行**
  - `8100`：`c26-test-hub.service`（无动力统一观察总控台，`motion_enabled: false`；首页 `GET /api/portal` 只读探测 `8095/8099` 并给跳转链接）
  - `8097 / 8101 / 8102`：底层观测与压力辅助服务

---

## 7. 常用验证与回归命令（所有 Agent 提交前必跑）

> Windows PowerShell 5.1 请用 `; if ($LASTEXITCODE -eq 0) { ... }`，不要使用 `&&`。

```powershell
# 在工作树根目录 D:\c26_isaac\.worktrees\codex\visual-servo-nav-20261122 执行：

# 1. 前端 JS 语法检查（8095 页面）
python -B -c "import sys, re, subprocess, tempfile; sys.path.insert(0, '.'); from calibration.arm_hand_eye_web import render_page; m = re.search(r'<script>(.*)</script>', render_page(), re.S); p = tempfile.NamedTemporaryFile('w', suffix='.js', delete=False, encoding='utf-8'); p.write(m.group(1)); p.close(); r = subprocess.run(['node', '--check', p.name]); sys.exit(r.returncode)"

# 2. 全仓五套核心回归，一条命令跑完（根目录 pytest.ini 用 --import-mode=importlib
#    解决多个 test_cli.py 同名冲突；2026-12-12 实测五套全绿 1,106 passed，exit 0：
#    calibration 55 + c26_test_hub 156 + visual_servo_nav/tests 518
#    + navigation_optimization/tests 334 + stm32_flash 43。
#    相对 1,077 基线（51/135/514/334/43）：Track-3 新增 8100 门户 21 项 + 冷启动契约 4 项，
#    另 4 项来自并发校准台单元测试；deploy/pi/tests 59 passed exit 0 单列，不并入五套）
python -B -m pytest -q -p no:cacheprovider calibration/ c26_test_hub/ visual_servo_nav/tests navigation_optimization/tests stm32_flash/

# 3. 冷启动门禁语法检查（Windows 可用 Git Bash/WSL；缺失 fuser/lsof 时会 FAIL 而不是假通过）
bash -n deploy/pi/verify-cold-boot.sh

# 4. 4 轴 ONNX 离线校验与 100 目标评测
python -B D:\c26_isaac\.validation\visual-servo-nav-dsh-20261122\arm-4dof-grasp-20261208\verify.py

# 5. 树莓派冷启动只读门禁（25 项 = 22 项基线 + 3 类新增：导入 / 标定配置 / 8099 锁定；
#    后两项在对应对象在线/存在时执行；需树莓派在线）
python -B D:\c26_isaac\.validation\visual-servo-nav-dsh-20261122\test-hub\tools\pi_ssh.py --command "bash /home/zh3/c26_test_bench/deploy/pi/verify-cold-boot.sh"

# 6. deploy/pi 部署脚本单元测试（本轮新增，59 项；单列，不计入五套）
#    sync_to_pi.py 默认 dry-run，也接受显式 --dry-run（与 --execute 互斥）
python -B -m pytest -q -p no:cacheprovider deploy/pi/tests
```

---

## 8. 其他 Agent 可直接认领的后续任务清单

### A. 可完全离线 / 远程完成的任务（无需人在实验室）
1. **底盘视觉伺服参数标定向导工具**：新增安全微步（0.2 s 低速）核对 `vx/vy/omega` 符号、一键保存当前机械臂为 `arm_cruise_pwm`、自动采集 `cx_target / y_bottom_target` 并生成通过 `visual_servo_nav.config.parse_config()` 严格校验的配置文件（保留原 `visual_servo_config.json` 模板契约）。**进展（2026-12-09）**：方向符号已垫空四轮核对并持久化（`signs` 全 `+1`），接近/对准参数仍待现场；向导工具本身仍待补。
2. ~~**真实导航节点接入 `MissionOrchestrator` 适配器**~~：✅ 已交付离线实现（`visual_servo_nav/nav_adapter.py`，见 §4.5）。**仍待现场**：把位姿/`/scan` 真正接到 ROS 2 节点上并在实车验证（`rclpy` 订阅路径尚未在真机跑过）。
3. ✅ **方案三 3D 方块偏航估计（离线）**：`visual_servo_nav/cube_yaw_estimator.py` 已交付（反投影 + 毫米矩形拟合 + 麦轮绕角，严格只读）；仍待现场确认绕角收敛与视觉测量重复性。
4. ✅ **全自动寻块→绕角→垂直抓取控台（离线）**：`visual_servo_nav/auto_grasp_controller.py` + `auto_grasp_web.py`（`8099`，启动即 idle/locked、默认 `dry_run`、粘滞急停）；仍待现场 supervised 首跑（不属于离线交付）。
5. ✅ **`deploy/pi/` 标准化部署（离线）**：`c26-arm-hand-eye.service`、`c26-auto-grasp.service`、`sync_to_pi.py`（默认 dry-run）、`verify-cold-boot.sh` 新增 3 类检查；仍待树莓派在线跑冷启动门禁。
6. **工作树清理与合并准备**：梳理分支 `codex/visual-servo-nav-20261122` 相对 `master` 的干净变更集、补齐最终验收文档与发布清单（合并前需人工确认，勿自动 `git push`）。

### B. 必须操作员在实验室现场监护完成的任务
1. **机械臂真机悬停与分步实抓验收（`8095`）**：点击方块 → `+50 mm` 悬停肉眼核对 → 实测并保存夹爪 `ID 5` `open_pwm / close_pwm / tip_z_offset_mm` → 连续 5–10 次静态实抓（先 `analytic_ik`，再对比 `onnx_4dof`）。
2. **底盘视觉伺服接近参数实测**：符号已核对（全 `+1`），仍需地面低速标定 `arm_cruise_pwm`、`search640 → grasp320` 对准停车精度与 `target` 参数。
3. **`8099` 全自动控台首次现场 supervised 跑**：确认 `8095` 已锁停、`c26-test-chassis.service` 未运行（`8099` 互斥）、`/dev/ttyUSB0` 无占用后，先 `dry_run`，再 `align_only`，最后 `full_grasp`；急停由第二人守物理断电。
4. **整车端到端闭环演练**：连续跑通 3–5 次「导航 → 搜块对准 → 4 轴抓取 → 运送放下」真机闭环并归档实机验收证据。