# C26 项目 Agent 协作入口

> **新接入的 Agent 请先完整阅读 [PROJECT_ONBOARDING.md](PROJECT_ONBOARDING.md)**！
> 该手册汇总了当前唯一活跃分支、现役生产代码地图、Isaac Sim 仿真与 `.validation/` 数据/模型资产、实机标定真值、树莓派部署拓扑、安全红线与待办任务。

## 快速定位（当前真相摘要 · 2026-12-12）

- **活跃工作树 / 分支**：`D:/c26_isaac/.worktrees/codex/visual-servo-nav-20261122`（分支 `codex/visual-servo-nav-20261122`，最新核心基线 `c749c24`）；不要在旧 `master` 上修改，严禁删改未跟踪文件 `yolo26n.pt`。
- **现役核心目录**：
  - `calibration/`：640×480 内参、已 PASS 的眼在手上外参（`eye_in_hand_c26_20261208.json`，`1.302 mm` 中位 / `< 1 mm` 独立实测）、`EyeInHandKinematics`（4 轴解析 IK：180° 垂直优先 + 指尖轴向 `tip` 补偿）、`8095` 受监督调姿/悬停/分步试抓台（`arm_hand_eye_web.py`，启动即 `unlocked=false`）。
  - `visual_servo_nav/`：`search640/grasp320` 双模视觉伺服、`hand_eye_bridge.py`（解析 IK + `s2_ff_target_4dof.onnx` 4 轴策略）、`mission_orchestrator.py`（端到端状态机）。
    - 方案三 3D 方块偏航估计：`visual_servo_nav/cube_yaw_estimator.py`（轮廓点经眼在手上外参反投影到基座水平面 → 毫米级矩形拟合 → 麦轮绕角至边垂直，严格只读）。
    - 全自动抓取：`visual_servo_nav/auto_grasp_controller.py` + `auto_grasp_web.py` → `8099` 受监督控台（启动即 idle/locked、默认 `dry_run`、模式 `dry_run/align_only/full_grasp`、粘滞急停）。
  - `c26_test_hub/`：`8100` 统一观察总控台（严格 `motion_enabled=False, hardware_io=False`）；首页新增只读 `GET /api/portal` 端口卡片（探测 `8095/8099` 的 `/healthz` + 跳转链接），绝不代理写/运动请求。
  - `navigation_optimization/`：导航与位姿防跳变守卫（`pose_guard.py`）。
  - `stm32_flash/`：已烧录验收的 STM32 `build5` 受控安全固件（只读，勿改）；`$C26DIAG!` 只读能力探测已验证（`c26_isaac/control_link.py`、`calibration/arm_hand_eye_web.py`、`stm32_flash/test_diag_*.py`）。
  - `c26_isaac/scripts/*4dof*`：4 轴抓取训练/导出脚本（`c26_4dof_grasp_env.py`、`train_4dof_grasp_policy.py`、`export_4dof_grasp_onnx.py`、`eval_4dof_grasp_policy.py`）。
  - `deploy/pi/`：本轮标准化部署 — `c26-arm-hand-eye.service`（8095，仅回环，`--hardware` 启动即锁定）与 `c26-auto-grasp.service`（8099，仅回环，启动即 idle/locked）、`sync_to_pi.py`（默认 dry-run、SHA256 清单、远端备份目录、重启+校验命令、凭据只经参数/环境变量，无明文密码）、`verify-cold-boot.sh`（**25 项只读门禁 = 22 项基线 + 3 类新增**：导入 / 标定配置 / 8099 锁定；其中 8099 控台与标定配置两项在对应对象在线/存在时执行；`fuser`/`lsof` 缺失时明确 FAIL，不再静默假通过）。
- **硬件硬约束与安全红线**：
  - 机械臂实机为 **4 轴有效（`ID 0~3` 270° = `7.407 μs/°`，方向 `(+1,-1,+1,-1)`，软限位 `[900,2100]`）+ `ID 5` 夹爪**；**`ID 4 (wrist_roll)` 硬件损坏已禁用，严禁发送 `#004` 指令**。
  - 未经现场操作员明确授权，**严禁向 STM32 发 `$C26ARM!` 或任何真实运动指令**；不得破坏 `visual_servo_config.json` 契约及只读标定真值。
  - `8099` 端口互斥：旧 `c26-test-chassis.service`（`chassis_power_web` 假串口后端）与本轮 `c26-auto-grasp.service` 都绑定 `8099`，**两者绝不能同时运行**；标准化部署后 `8099` 归自动抓取控台，chassis 不再启用。`8095` 未使用时必须保持 `unlocked=false`。
- **底盘方向符号真值**：`signs = {"vx":1,"vy":1,"omega":1}` 已垫空四轮核对并持久化到树莓派 `/home/zh3/c26_deploy/visual_servo_config_calibrated.json`（`calibrated: true`；证据 `.validation/visual-servo-nav-dsh-20261122/chassis-calib-20261209/chassis-calib-evidence.json`）；仓库模板 `visual_servo_config.json` 保持 `calibrated: false` 保护态，schema 契约 `signs.vx/vy/omega ∈ {1,-1}`（`visual_servo_nav/config.py`）不变。
- **回归验收基准（2026-12-12 实测，一条命令，五套全绿）**：五套 **1,106 passed，exit 0**（`calibration/` 55 + `c26_test_hub/` 156 + `visual_servo_nav/tests/` 518 + `navigation_optimization/tests/` 334 + `stm32_flash/` 43）；相对 1,077 基线（51/135/514/334/43）的增量 = Track-3 新增 `8100` 门户 21 项 + 冷启动契约 4 项 + 并发校准台单元测试 4 项。`c26_test_hub/ visual_servo_nav/tests/test_cold_boot_script.py` 验收子集 170 passed exit 0；`deploy/pi/tests` 59 passed exit 0（部署工具/单元契约单列，不并入五套；`sync_to_pi.py` 支持显式 `--dry-run`，默认即 dry-run，与 `--execute` 互斥）。根目录 `pytest.ini` 用 `--import-mode=importlib` 消除多个 `test_cli.py` 同名收集冲突。
- **执行胶水（2026-12-09 新增，离线可验证）**：`visual_servo_nav/arm_executor.py`（`ArmExecutor`：持久串口、复验 `@C26:ARMED:1!`、≥100 ms 限速 + 零轮速保活、软限位、`ID 4` 结构性拦截、异常 `$DST!` 锁存）、`nav_adapter.py`（`NavAdapter`：目标点 + 位姿 + `pose_guard` + 360° 门禁）、`detection_stream.py`（`LiveDetectionStream`：8098 帧过期/去重/超时）、`live_producers.Ros2ScanProducer`（无 `rclpy` 优雅降级）。默认 `motion_enabled=False`，`hardware_qualified` 仍为 `false`。
- **Pi 4 轴 ONNX 延迟真值**：中位 `0.0902 ms`、P95 `0.1111 ms`（`eval/verify-pi.json`）；旧文档的 `0.097 ms` 是笔误。
- **本轮验证边界**：方案三偏航估计、`8099` 控台、`8100` 门户与 `deploy/pi/` 标准化部署只完成离线测试与冷启动门禁层，**未做任何真机运动验收**，`hardware_qualified` 仍为 `false`；冷启动门禁为只读检查，不构成硬件验收。

---

# C26 Isaac Sim — Code Knowledge Graph (历史仿真层参考)

graphify 已扫描整个项目并构建了知识图谱，位于 `graphify-out/`。

## Graphs

| 文件 | 用途 |
|------|------|
| `graphify-out/GRAPH_REPORT.md` | 完整报告（社区、边缘节点、知识盲区） |
| `graphify-out/graph.json` | 完整图谱（1830 节点 / 2903 边） |
| `graphify-out/.graphify_analysis.json` | 分析元数据 |

## 核心抽象（God Nodes — 最高度连接的概念）

1. `ParallelNavEnv` (57 边) — 核心并行导航环境（GPU LIDAR/Articulation），跨 13 个社区的桥梁
2. `LidarNavActor` (47 边) — LIDAR 导航 Actor 网络
3. `Qwen2Config` (27 边) — LocateAnything 模型配置
4. `HierarchicalNavEnv` (26 边) — Manager-Worker 分层导航环境
5. `AStarPlanner` (26 边) — 2D 栅格地图 A* 路径规划
6. `WebNavHandler` (20 边) — Web 导航控制
7. `CombinedNavGraspEnv` (20 边) — 导航+抓取联合环境
8. `GlobalNavigator` (19 边) — A* + Waypoint + Worker 全局导航
9. `LocateAnythingForConditionalGeneration` (19 边) — VLM 检测模型
10. `VisualGraspEnv` (18 边) — 视觉机械臂抓取环境

## 主要模块（从社区导出）

- **导航系统**: `env/` (ParallelNavEnv, HierarchicalNavEnv, IsaacNavEnv)
- **路径规划**: `navigation/` (AStarPlanner, GlobalNavigator, WaypointTracker)
- **强化学习**: `models/` (LidarNavActor, ManagerActorGRU, ArmActor/Critic 系列)
- **模型导出**: `export_manager_onnx.py`, `export_onnx.py`
- **机器人控制**: `desktop/` (VILA 检测、Web 控制、相机流)
- **训练脚本**: `scripts/` (train_*.py, test_*.py)
- **OpenMV 视觉**: `openmv/` (摄像头流、颜色检测)

## 查询命令

```bash
# 解释一个概念及其连接
graphify explain "<name>" --graph graphify-out/graph.json

# 追溯两个事物之间的路径
graphify path "<A>" "<B>" --graph graphify-out/graph.json

# 自然语言查询
graphify query "<问题>" --graph graphify-out/graph.json

# 查看被某个变更影响的节点
graphify affected "<name>" --graph graphify-out/graph.json
```