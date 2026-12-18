# C26 Isaac Sim Project — Code Graph

> 最后更新: 2026-06-10

---

## 项目总览

C26 是一个 6-DOF 机械臂 + 麦轮底盘的移动抓取机器人，使用 Isaac Sim 仿真训练，部署到树莓派5 实物运行。

```
┌─────────────────────────────────────────────────────────────────────┐
│                        C26 Isaac Sim Project                        │
├──────────────┬──────────────┬───────────────┬───────────────────────┤
│   仿真训练    │   模型导出    │   树莓派部署   │    视觉检测           │
│  Isaac Sim   │  PyTorch→    │  ONNX 推理    │  LocateAnything-3B   │
│  SAC/PPO     │  ONNX/JIT    │  ROS2 + 串口  │  TCP 服务             │
└──────────────┴──────────────┴───────────────┴───────────────────────┘
```

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      台式机 (RTX 4070 SUPER)                 │
│                                                              │
│  ┌──────────────────┐    TCP:5555    ┌────────────────────┐  │
│  │ LocateAnything-3B │◄─────────────│  vila_detector_     │  │
│  │ (bfloat16 GPU)    │─────────────►│  server.py          │  │
│  └──────────────────┘    JSON       └────────────────────┘  │
│                                                              │
│  ┌──────────────────┐    Isaac Sim   ┌────────────────────┐  │
│  │ Checkpoints       │               │  train_*.py         │  │
│  │ checkpoints_isaac/│◄──────────────│  (SAC/PPO 训练)     │  │
│  └──────────────────┘               └────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
           │ Tailscale 100.120.49.70
           │
┌──────────▼──────────────────────────────────────────────────┐
│                   树莓派5 (ARM64, Ubuntu)                     │
│                   zh3xu3@100.74.244.29                       │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              c26_full_pipeline.py                      │   │
│  │                                                       │   │
│  │  SEARCH ──► NAVIGATE ──► APPROACH ──► GRASP ──► RETURN│   │
│  │    │           │            │           │         │    │   │
│  │  OpenMV    nav ONNX     bbox→接近   grasp ONNX  nav   │   │
│  │  + TCP     69D→3D       视觉伺服    24D→7D     ONNX  │   │
│  └───┬──────────┬────────────┬───────────┬─────────┬────┘   │
│      │          │            │           │         │        │
│  /dev/ttyACM1  /cmd_vel   /cmd_vel  /dev/ttyACM0 /cmd_vel  │
│      │          │            │           │         │        │
│  ┌───▼───┐  ┌──▼────┐    ┌──▼────┐  ┌───▼───┐             │
│  │OpenMV │  │cmd_vel│    │cmd_vel│  │SSC-32 │             │
│  │Camera │  │bridge │    │bridge │  │串口   │             │
│  └───────┘  └──┬────┘    └──┬────┘  └───┬───┘             │
│                │            │           │                  │
│            /dev/ttyUSB0 (STM32)    /dev/ttyACM0            │
│                │                        │                  │
│           ┌────▼────┐              ┌────▼────┐             │
│           │STM32    │              │机械臂   │             │
│           │麦轮底盘  │              │6DOF+夹爪│             │
│           └─────────┘              └─────────┘             │
└─────────────────────────────────────────────────────────────┘
```

---

## 目录结构

```
D:/c26_isaac/
├── checkpoints_isaac/          # 模型权重 (训练产出)
│   ├── e2e_curriculum.pt       # 导航 skrl checkpoint
│   ├── c26_ppo_final.onnx      # 导航 ONNX (RPi 部署)
│   ├── grasp_actor_best.pt     # 抓取 JIT checkpoint
│   ├── grasp_actor.onnx        # 抓取 ONNX (RPi 部署)
│   └── arm_actor_v*.pt         # 臂模型迭代版本
│
├── models/                     # 预训练大模型
│   └── LocateAnything-3B/      # NVIDIA 视觉定位模型
│
└── c26_isaac/                  # 主代码目录
    ├── __init__.py
    │
    ├── assets/                 # 机器人模型文件
    │   ├── urdf/c26_flat.urdf  # URDF (碰撞/运动学)
    │   └── usd/c26.usd         # USD (Isaac Sim 渲染)
    │
    ├── env/                    # 仿真环境
    ├── models/                 # 神经网络模型定义
    ├── scripts/                # 训练/部署/测试脚本
    ├── desktop/                # 台式机端脚本
    ├── navigation/             # 全局导航算法
    ├── controllers/            # PID/混合控制器
    ├── utils/                  # 工具函数
    ├── openmv/                 # OpenMV 固件脚本
    └── pi_code/                # 树莓派旧版代码
```

---

## 核心文件详解

### 1. 仿真环境 (`env/`)

```
env/
├── parallel_nav_env.py         # 端到端导航环境 (SAC 训练)
│   ├── obs: 70D [60 lidar + 10 proprio]
│   ├── act: 3D [vx, vy, omega]
│   └── reward: 距离+朝向+碰撞
│
├── combined_nav_grasp_env.py   # 导航+抓取联合环境
│   ├── Phase 1 (nav):  lidar 70D → 3D cmd_vel
│   ├── Phase 2 (grasp): arm 24D → 7D joint_delta
│   └── 切换: dist_to_obj < 0.4m
│
├── isaac_nav_env.py            # Isaac Sim 导航环境 (旧版)
├── hierarchical_nav_env.py     # 分层导航环境 (Manager-Worker)
├── visual_arm_env.py           # 视觉臂环境
└── visual_grasp_env.py         # 视觉抓取环境
```

### 2. 神经网络模型 (`models/`)

```
models/
├── lidar_nav_models.py         # 导航网络
│   ├── LidarEncoder:  60 rays → 128D
│   ├── ProprioEncoder: 10D → 64D
│   └── LidarNavActor:  concat → 256 → 3D action
│
├── hierarchical_models.py      # 分层模型 (Manager-Worker)
│   ├── Manager: goal → subgoal
│   └── Worker:  lidar+subgoal → action
│
├── visual_arm_models.py        # 视觉臂模型
└── reference_models.py         # 参考模型
```

### 3. 训练脚本 (`scripts/train_*.py`)

```
训练脚本 (按时间顺序):
│
├── train_nav.py                # 导航 SAC 训练 (旧版)
├── train_ppo.py                # Worker PPO 训练
├── train_manager.py            # Manager 训练 (已废弃)
├── train_e2e.py                # 端到端 SAC 训练 ✅ 最终导航
│   └── 输出: e2e_curriculum.pt (28阶段, 100%)
│
├── train_arm_basic.py          # 臂基础训练
├── train_arm_fk.py             # 臂 FK 训练
├── train_arm_pure.py           # 纯 Python FK 环境训练
├── train_arm_v2.py ~ v5.py     # 臂迭代训练
│   └── 输出: arm_actor_v5_best.pt (92.0%)
│
├── train_grasp.py              # 抓取训练 ✅ 最终抓取
│   └── 输出: grasp_actor_best.pt (73.0% deliver)
│
├── train_bc_pretrain.py        # BC 预训练
├── train_bc_sac.py             # BC+RL 训练
├── train_curriculum_sac.py     # 课程学习 SAC
└── train_sim2real.py           # Sim2Real 训练
```

### 4. 部署脚本 (`scripts/deploy_*.py`, `scripts/c26_*.py`)

```
部署脚本:
│
├── c26_full_pipeline.py        # ★ 主管线 (完整任务链路)
│   ├── 状态机: SEARCH→NAVIGATE→APPROACH→GRASP→RETURN→PLACE
│   ├── 组件: OpenMV, DetectionClient, GraspController, ArmSerial, ROS2NavBridge
│   ├── 控制: 终端交互 + ROS2话题 + Web界面
│   └── 用法: python3 c26_full_pipeline.py --server IP:5555 --target "red cup"
│
├── c26_nav_node.py             # ROS2 导航节点 (修正版, 69D obs)
│   ├── 订阅: /scan (LaserScan)
│   ├── 发布: /cmd_vel (Twist)
│   └── 推理: ONNX 69D→3D
│
├── c26_full_pipeline.launch.py # ROS2 launch 文件
├── run_pipeline.sh             # RPi 启动脚本 (自动 source ROS2)
├── deploy_pipeline_rpi.sh      # RPi 部署脚本
├── test_pipeline_components.py # 组件逐个测试
│
├── deploy_grasp.py             # 端到端部署 (桌面版, JIT)
├── deploy_grasp_rpi.py         # RPi 抓取部署 (HSV颜色检测)
├── deploy_arm_rpi.py           # RPi 臂部署 (固定位置)
└── deploy_visual_rpi.py        # RPi 视觉臂部署
```

### 5. 台式机端 (`desktop/`)

```
desktop/
├── vila_detector_server.py     # ★ LocateAnything-3B TCP 服务器
│   ├── 加载: nvidia/LocateAnything-3B (bfloat16)
│   ├── 协议: 4B BE len + JSON {target, image_base64}
│   ├── 响应: {found, bbox, center, confidence}
│   └── GUI: tkinter 目标选择界面
│
├── vision_track_node.py        # 树莓派桥接 (OpenMV→TCP→抓取)
├── vision_web_viewer.py        # Web 实时画面查看器
├── start_pipeline_server.bat   # Windows 启动脚本
└── test_server.py              # 服务器测试
```

### 6. 全局导航 (`navigation/`)

```
navigation/
├── astar_planner.py            # A* 路径规划
├── global_navigator.py         # 全局导航器 (A* + Worker)
└── waypoint_tracker.py         # 路点跟踪器
```

### 7. 控制器 (`controllers/`)

```
controllers/
├── pid_controller.py           # PID 控制器
└── hybrid_controller.py        # 混合控制器 (PID+RL)
```

---

## 数据流

### 训练数据流

```
Isaac Sim 仿真
    │
    ▼
┌─────────────────┐     ┌─────────────────┐
│ parallel_nav_env │     │train_grasp.py   │
│ (端到端导航)      │     │(纯Python FK)    │
│                 │     │                 │
│ obs: 70D        │     │ obs: 24D        │
│ act: 3D         │     │ act: 7D         │
│ reward: 距离+朝向│     │ reward: 连续奖励 │
└────────┬────────┘     └────────┬────────┘
         │                       │
    SAC/PPO 训练            SAC 训练
         │                       │
         ▼                       ▼
  e2e_curriculum.pt       grasp_actor_best.pt
         │                       │
    export_onnx.py          export_onnx.py
         │                       │
         ▼                       ▼
  c26_ppo_final.onnx      grasp_actor.onnx
```

### 部署数据流

```
OpenMV 相机 (/dev/ttyACM1)
    │ JPEG 240×240
    ▼
c26_full_pipeline.py
    │ TCP
    ▼
vila_detector_server.py (台式机)
    │ {found, bbox, center}
    ▼
c26_full_pipeline.py
    │
    ├── 导航: nav ONNX 69D → 3D → /cmd_vel → STM32 → 麦轮
    │
    └── 抓取: grasp ONNX 24D → 7D → ArmSerial → SSC-32 → 舵机
```

---

## 模型规格

### 导航模型

| 属性 | 值 |
|------|------|
| 输入 | 69D: 60 lidar + 2 pos + 2 vel + 1 ang + 2 goal_dir + 1 goal_dist + 1 reserved |
| 输出 | 3D: [vx, vy, omega] × [1.5, 1.5, 3.0] m/s, rad/s |
| 架构 | LidarEncoder(60→128) + ProprioEncoder(9→64) → MLP(192→256→3) |
| 训练 | SAC, 28阶段课程学习, 100% success @ 4.0m |
| 格式 | skrl checkpoint (.pt) → ONNX (.onnx) |

### 抓取模型

| 属性 | 值 |
|------|------|
| 输入 | 24D: 6 joint + 1 gripper + 3 ee_pos + 3 obj_pos + 3 target + 1 gripped + 7 prev_act |
| 输出 | 7D: [joint_delta×6, gripper_delta] × [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2] |
| 架构 | MLP(24→512→512→512→7) |
| 训练 | SAC, 纯 Python FK 环境, 连续奖励, 73.0% deliver |
| 格式 | JIT (.pt) → ONNX (.onnx) |

### LocateAnything-3B

| 属性 | 值 |
|------|------|
| 模型 | nvidia/LocateAnything-3B (基于 Qwen2-VL) |
| 输入 | 图像 + 自然语言目标描述 |
| 输出 | 边界框 [x1,y1,x2,y2] (归一化 0-1000) |
| 推理 | ~0.9s (RTX 4070 SUPER, bfloat16) |
| 部署 | TCP 服务器, port 5555 |

---

## 通信协议

### OpenMV → 树莓派

```
USB VCP, 115200 baud
帧格式: [0xAA][4B LE length][JPEG data]
图像: 240×240 JPEG, ~5-15KB
```

### 树莓派 → 台式机

```
TCP socket, port 5555
请求: 4B BE length + JSON {"target": "...", "image_base64": "..."}
响应: 4B BE length + JSON {"found": bool, "bbox": [x1,y1,x2,y2], "center": [cx,cy], "confidence": float}
```

### 树莓派 → STM32 底盘

```
USB Serial, 115200 baud (/dev/ttyUSB0)
命令: $Car:A,B,C,D!  (A/B/C/D = 0-255, 128=停止)
运动学: 麦轮逆运动学 (vx, vy, omega) → 4轮速度
```

### 树莓派 → 机械臂

```
USB Serial, 115200 baud (/dev/ttyACM0)
SSC-32 协议: #xxxPyyyyTzzzz! (舵机ID, PWM 500-2500, 时间ms)
锁止: $DJR!
多舵机: {#000P1500T1000!#001P0900T1000!}
夹爪: PWM 2000=开, 1000=关
```

---

## ROS2 话题

| 话题 | 类型 | 方向 | 说明 |
|------|------|------|------|
| /scan | LaserScan | 雷达→节点 | 360° 激光扫描, 10Hz |
| /cmd_vel | Twist | 节点→底盘 | 速度指令 (vx, vy, omega) |
| /c26/command | String | 外部→管线 | 任务指令 (自然语言) |
| /c26/status | String | 管线→外部 | 任务状态 |
| /nav_debug | Float32MultiArray | 节点→调试 | 导航调试信息 |

---

## 树莓派设备映射

```
/dev/ttyACM0  →  机械臂 SSC-32 控制板 (115200)
/dev/ttyACM1  →  OpenMV 视觉相机 (115200)
/dev/ttyUSB0  →  STM32 底盘控制器 (115200) [CH340]
/dev/ttyUSB2  →  备用串口
```

---

## 关键配置

| 参数 | 值 | 文件 |
|------|------|------|
| LiDAR rays | 60 | c26_full_pipeline.py |
| LiDAR max range | 10.0m | c26_full_pipeline.py |
| 导航控制频率 | 20Hz | c26_nav_node.py |
| 导航到达阈值 | 0.25m | c26_nav_node.py |
| 路点间距 | 0.4m | c26_nav_node.py |
| 视觉接近阈值 | bbox 0.15 | c26_full_pipeline.py |
| 抓取判定距离 | 0.08m | c26_full_pipeline.py |
| 搬运判定距离 | 0.05m | c26_full_pipeline.py |
| 关节范围 | ±2.356 rad (±135°) | URDF |
| 夹爪 PWM | 2000(开) ~ 1000(关) | ArmSerial |
| 麦轮轴距 | 0.225m / 0.205m | c26_cmd_vel_bridge.py |

---

## 文件依赖图

```
c26_full_pipeline.py
├── imports: numpy, cv2, onnxruntime, serial, socket, json
├── uses: c26_ppo_final.onnx (导航)
├── uses: grasp_actor.onnx (抓取)
├── uses: grasp_calibration.npz (标定)
├── uses: /dev/ttyACM0 (机械臂)
├── uses: /dev/ttyACM1 (OpenMV)
├── connects: vila_detector_server.py (TCP:5555)
└── publishes: /cmd_vel (ROS2)

c26_nav_node.py
├── imports: numpy, onnxruntime, rclpy
├── uses: c26_ppo_final.onnx
├── subscribes: /scan
└── publishes: /cmd_vel, /nav_debug

vila_detector_server.py
├── imports: transformers, torch, PIL
├── uses: LocateAnything-3B model
└── listens: TCP:5555

c26_cmd_vel_bridge.py
├── imports: serial, rclpy
├── subscribes: /cmd_vel
└── writes: /dev/ttyUSB0 (STM32)
```

---

## 训练历史

| 模型 | 版本 | 算法 | 成功率 | 说明 |
|------|------|------|--------|------|
| 导航 | e2e_curriculum | SAC | 100% @4.0m | 28阶段课程学习 |
| 臂 | v5_best | SAC | 92.0% | 连续奖励, 512 hidden |
| 抓取 | v5_best | SAC | 73.0% deliver | 连续奖励, 86% reach |
| Manager | v9j | PPO | ~20% | 已废弃 (action被强制覆盖) |

---

## 已知 Bug 及修复

| # | Bug | 修复 |
|---|------|------|
| 1 | BatchNorm: checkpoint 加载后需 train() | 手动设置 train() |
| 2 | Worker 双重 normalize | 去掉 LidarEncoder 内部 normalize |
| 3 | PPO 默认 training=False | enable_training_mode(True) |
| 4 | collision 阈值 0.1m 太敏感 | 调大阈值 |
| 5 | goal/pos 归一化 scales 不匹配 | 统一 scale |
| 6 | Arm FK bug: ee_pos=zeros(3) | 实现 compute_fk() |
| 7 | 联合仿真 FK offsets 不一致 | 统一为 URDF 值 |
| 8 | 导航 ONNX 69D vs 训练 70D | 部署用 69D (ONNX 实际格式) |
