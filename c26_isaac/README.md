# C26 Isaac Sim 机器人导航系统

## 项目概述

基于 NVIDIA Isaac Sim 的 C26 四轮麦克纳姆轮机器人导航训练系统，采用**层级强化学习 (HRL)** 架构实现大范围自主导航。

### 核心特性
- **层级架构**: Manager (高层决策) + Worker (低层执行)
- **课程学习**: 从简单到复杂逐步提升难度
- **Isaac Sim 仿真**: 高保真物理仿真，支持 GPU 并行训练
- **全局导航**: A* 规划 + Worker 局部执行，支持 100㎡ 范围

---

## 目录结构

```
c26_isaac/
├── env/                          # 环境定义
│   ├── parallel_nav_env.py       # 基础并行导航环境 (Worker 训练用)
│   ├── hierarchical_nav_env.py   # 层级导航环境 (Manager 训练用)
│   └── isaac_nav_env.py          # Isaac Sim 环境封装
│
├── models/                       # 模型定义
│   ├── lidar_nav_models.py       # Worker 模型 (LidarEncoder + ActorCritic)
│   ├── hierarchical_models.py    # Manager 模型 (GRU-based)
│   └── reference_models.py       # 参考模型
│
├── scripts/                      # 训练和测试脚本
│   ├── train_ppo.py              # Worker 训练脚本 (PPO)
│   ├── train_manager.py          # Manager 训练脚本 (PPO)
│   ├── train_curriculum_sac.py   # 课程学习 SAC 训练
│   ├── test_hierarchical.py      # 层级系统测试
│   └── test_100sqm.py            # 100㎡ 全局导航测试
│
├── navigation/                   # 全局导航模块
│   ├── astar_planner.py          # A* 路径规划
│   ├── global_navigator.py       # 全局导航器
│   └── waypoint_tracker.py       # 路点跟踪
│
├── controllers/                  # 控制器
│   ├── pid_controller.py         # PID 控制器
│   └── hybrid_controller.py      # 混合控制器
│
├── utils/                        # 工具函数
│   ├── mecanum_ik.py             # 麦克纳姆轮逆运动学
│   └── reference_reward.py       # 参考奖励函数
│
├── pi_code/                      # 树莓派部署代码
│   ├── pi_control.py             # 树莓派控制逻辑
│   └── pi_main.py                # 树莓派主程序
│
├── checkpoints/                  # 模型权重 (不包含在导出中)
├── logs/                         # 训练日志 (不包含在导出中)
└── README.md                     # 本文件
```

---

## 核心模块说明

### 1. 环境 (`env/`)

#### `parallel_nav_env.py` - 基础导航环境
- **用途**: Worker 训练
- **观测空间**: 70 维 (60 雷达 + 6 本体感知 + 3 目标 + 1 朝向误差)
- **动作空间**: 3 维 (线速度 x, y, 角速度)
- **奖励函数**: 距离压迫 + 朝向对齐 + 到达奖励 + 碰撞惩罚

#### `hierarchical_nav_env.py` - 层级导航环境
- **用途**: Manager 训练
- **架构**: Manager 输出子目标 (dx, dy)，Worker 执行 K 步
- **关键参数**:
  - `subgoal_interval`: Worker 执行步数 (当前: 35)
  - `subgoal_scale`: 子目标缩放 (当前: 0.4m)
  - `subgoal_reached_threshold`: 子目标到达阈值 (当前: 0.30m)

### 2. 模型 (`models/`)

#### Worker 模型 (`lidar_nav_models.py`)
```
LidarEncoder: 60 雷达 → 128 特征
ProprioEncoder: 10 本体感知 → 64 特征
GoalEncoder: 3 目标 → 64 特征
Actor: 拼接 → 256 → 128 → 3 动作
Critic: 拼接 → 256 → 128 → 1 价值
```

#### Manager 模型 (`hierarchical_models.py`)
```
ManagerActorGRU:
  - LidarEncoder: 60 雷达 → 128 特征
  - GoalEncoder: 5 目标 → 64 特征 (含距离)
  - GRU: 128 隐藏单元 (时序决策)
  - Actor: 拼接 → 256 → 128 → 2 子目标

ManagerCriticGRU:
  - 结构同上，输出 1 价值
```

### 3. 训练脚本 (`scripts/`)

#### Worker 训练 (`train_ppo.py`)
```bash
python scripts/train_ppo.py
```
- **算法**: PPO (Proximal Policy Optimization)
- **课程学习**: 22 个 Stage，从 0.1m 到 1.0m
- **关键超参**:
  - learning_rate: 3e-4
  - entropy_loss_scale: 0.1
  - num_envs: 8

#### Manager 训练 (`train_manager.py`)
```bash
python scripts/train_manager.py
```
- **算法**: PPO
- **输入**: 冻结的 Worker 模型
- **关键超参** (v8c 版本):
  - learning_rate: 1e-4
  - entropy_loss_scale: 0.15
  - subgoal_interval: 35
  - subgoal_scale: 0.4

---

## 训练历史

### Worker 训练 (v7) ✅ 完成
- **Step**: 271,000
- **Success**: 100% (Stage 22, 0.35-1.00m)
- **总 Episodes**: 288,940
- **碰撞率**: 0.17%
- **训练时间**: ~5.5 小时
- **Checkpoint**: `c26_ppo_curriculum.pt`

### Manager 训练 (v8c) ⏳ 进行中
- **当前状态**: Stage 2 (0.15-0.30m)
- **Success**: 震荡 6-15%，平均 ~10%
- **SubGoalAch**: 50-87.5%
- **总 Episodes**: 100,000+

#### 版本迭代历史
| 版本 | K | subgoal_scale | lr | entropy | Stage 2 表现 |
|------|---|---------------|-----|---------|-------------|
| v7c | 20 | 0.8 | 3e-4 | 0.1 | 卡在 6.7% |
| v8 | 25 | 0.6 | 3e-4 | 0.1 | 卡在 ~7% |
| v8b | 25 | 0.6 | 1e-4 | 0.15 | 卡在 ~8% |
| v8c | 35 | 0.4 | 1e-4 | 0.15 | 卡在 ~10% |

---

## 关键 Bug 修复记录

### 1. BatchNorm Bug
- **问题**: 加载 checkpoint 后 BatchNorm 处于 eval 模式
- **修复**: 手动设置 `model.train()`

### 2. Worker 双重 Normalize Bug
- **问题**: LidarEncoder 对输入做了两次 normalize
- **修复**: 移除重复的 normalize

### 3. PPO Training Mode Bug
- **问题**: skrl PPO 默认 `training=False`
- **修复**: 调用 `enable_training_mode(True)`

### 4. v4 Collision Threshold Bug
- **问题**: collision 阈值 0.1m 太敏感，robot body 被检测为碰撞
- **修复**: 调整阈值

### 5. v4 Normalization Mismatch Bug
- **问题**: goal/pos 归一化 scales 不匹配
- **修复**: 统一 normalization

### 6. v8 Threshold Mismatch Bug
- **问题**: 奖励阈值 0.20m 与日志阈值 0.30m 不一致
- **修复**: 统一为 0.30m，提取为 `self.subgoal_reached_threshold`

---

## 快速开始

### 环境要求
- NVIDIA Isaac Sim 4.5+
- Python 3.11
- PyTorch 2.0+
- skrl (强化学习库)

### 训练 Worker
```bash
cd D:/c26_isaac/c26_isaac
python scripts/train_ppo.py
```

### 训练 Manager
```bash
cd D:/c26_isaac/c26_isaac
python scripts/train_manager.py
```

### 测试层级系统
```bash
python scripts/test_hierarchical.py
```

### 全局导航测试
```bash
python scripts/test_100sqm.py
```

---

## 部署到树莓派

1. 导出模型为 ONNX:
```bash
python export_onnx.py
```

2. 将 ONNX 模型传输到树莓派

3. 在树莓派运行:
```bash
python pi_code/pi_main.py
```

---

## 当前瓶颈与未来工作

### Stage 2 瓶颈
Manager 在 Stage 2 (0.15-0.30m) 卡在 ~10% success，无法突破 20% 阈值。

**根因分析**:
- Worker 能到达子目标 (SubGoalAch 50-87%)
- 但 Manager 规划的子目标方向不够通向最终目标

**可能解决方案**:
1. 增加 Manager 观测信息 (如全局地图)
2. 使用更强的探索策略 (Curiosity-driven)
3. 调整奖励结构 (增加方向奖励权重)
4. 使用 off-policy 算法 (SAC) 替代 PPO

### 全局导航集成
A* 规划 + Worker 局部执行已实现，需要与 Manager 系统集成测试。

---

## 联系方式

项目维护者: zzw
最后更新: 2026-06-07
