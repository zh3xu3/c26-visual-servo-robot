# C26 视觉抓取 Sim2Real 训练指南

## C26 机械臂规格

| 参数 | 值 |
|------|-----|
| 自由度 | 6 DOF (不含夹爪) |
| 舵机 | ZX15S×2 + ZX15D×3 + ZX30D×1 |
| 夹爪 | 1 DOF (左右联动 prismatic) |
| 总控制维度 | **7** (6 关节 + 1 夹爪) |
| 关节范围 | ±135° (±2.356 rad) |
| 视觉模块 | OpenMV4 H7 Plus (或 RGB 摄像头) |

## 架构概览

```
┌─────────────────────────────────────────────────────────────┐
│                     Isaac Sim 仿真                          │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │ C26 机械臂│    │ RGB 摄像头│    │ 随机物体  │              │
│  │ (6 DOF)  │    │ (夹爪末端)│    │ (随机位姿)│              │
│  └────┬─────┘    └────┬─────┘    └──────────┘              │
│       │               │                                     │
│       ▼               ▼                                     │
│  ┌──────────┐    ┌──────────┐                               │
│  │ 关节状态  │    │ 图像观测  │                               │
│  │ (12 维)  │    │(3,128,128)│                               │
│  └────┬─────┘    └────┬─────┘                               │
│       │               │                                     │
│       ▼               ▼                                     │
│  ┌──────────────────────────┐                               │
│  │    Student Actor (CNN)   │                               │
│  │  ImageEncoder + Proprio  │                               │
│  │      → 7 维动作           │                               │
│  └──────────────────────────┘                               │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                     树莓派部署                               │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐              │
│  │ RGB 摄像头│ → │ PyTorch  │ → │  STM32   │ →  舵机       │
│  │          │    │ 推理     │    │ 串口     │              │
│  └──────────┘    └──────────┘    └──────────┘              │
└─────────────────────────────────────────────────────────────┘
```

## 训练流程

### 阶段 1: Teacher 训练 (特权信息)

```bash
python train_sim2real.py --stage teacher --epochs 1000
```

**输入:**
- 关节状态 (12): 6 关节角度 + 6 关节角速度
- 物体位姿 (6): 位置 (3) + 方向 (3) ← 仿真真值

**输出:**
- 动作 (7): 6 关节增量 (±0.05 rad) + 1 夹爪 (0=开, 1=闭)

**奖励设计:**
```python
reward = (
    - 2.0 * distance_to_object    # 距离惩罚 (dense)
    + 10.0 * grasp_success        # 抓取成功 (夹爪闭合 + 距离<5cm)
    + 20.0 * lift_success         # 提起成功 (物体高度>10cm)
    - 0.01 * action_smoothness    # 动作平滑
)
```

### 阶段 2: Student 蒸馏 (视觉)

```bash
python train_sim2real.py --stage student
```

**输入:**
- RGB 图像 (3, 128, 128)
- 关节状态 (12)

**训练方法:**
- 行为克隆: `L_student = MSE(student_action, teacher_action)`
- Feature matching: `L_feat = MSE(student_features, teacher_features)`

### 阶段 3: Domain Randomization

```yaml
视觉随机化:
  - 光照强度: [0.5, 2.0]
  - 物体颜色: 随机 RGB
  - 相机噪声: σ=0.01
  - 运动模糊: 随机

物理随机化:
  - 摩擦系数: ±30%
  - 关节阻尼: ±20%
  - 物体质量: ±20%
  - 动作延迟: 0-2 步
```

### 阶段 4: 导出部署

```bash
python train_sim2real.py --stage export
```

输出: `visual_grasp_ts.pt` (TorchScript)

## 文件结构

```
c26_isaac/
├── assets/
│   ├── urdf/c26_flat.urdf    # URDF 模型 (已有)
│   └── usd/c26.usd           # USD 模型 (已有)
├── env/
│   └── visual_grasp_env.py   # 视觉抓取环境
├── models/
│   └── visual_arm_models.py  # 模型定义
└── scripts/
    ├── train_sim2real.py     # Sim2Real 训练
    ├── train_visual_bc.py    # BC 训练
    └── deploy_visual_rpi.py  # 树莓派部署
```

## 树莓派部署

### 1. 安装依赖

```bash
# 在树莓派上
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python pyserial numpy
```

### 2. 上传文件

```bash
scp visual_grasp_ts.pt pi@<raspberry-pi>:~/c26/
scp deploy_visual_rpi.py pi@<raspberry-pi>:~/c26/
```

### 3. 运行

```bash
python deploy_visual_rpi.py --model visual_grasp_ts.pt --serial /dev/ttyUSB0
```

## 关键技术点

### 1. 图像编码器 (轻量)

```python
# 适合边缘部署
Conv2d(3, 32, 5, stride=2)   # → (32, 64, 64)
Conv2d(32, 64, 3, stride=2)  # → (64, 32, 32)
Conv2d(64, 128, 3, stride=2) # → (128, 16, 16)
AdaptiveAvgPool2d(1)          # → (128)
Linear(128, 64)               # → 64 维特征
```

### 2. 多模态融合

```python
# 图像特征 + 关节特征
img_feat = image_encoder(image)    # (B, 64)
prop_feat = proprio_encoder(joints) # (B, 32)
fused = fusion(cat([img_feat, prop_feat]))  # (B, 128)
action = action_head(fused)         # (B, 7)
```

### 3. Sim2Real 技巧

1. **Teacher-Student**: 先用特权信息训练最优策略，再蒸馏到视觉
2. **Domain Randomization**: 缩小仿真-真实差距
3. **Action Smoothing**: 防止真实机器人抖动
4. **Joint Limits**: 严格限制关节范围，防止损坏

## 下一步

1. ✅ URDF/USD 模型已有
2. 🔲 完善 `visual_grasp_env.py` 的 Isaac Sim 实现
3. 🔲 运行 Teacher 训练
4. 🔲 蒸馏到 Student
5. 🔲 测试 Domain Randomization
6. 🔲 导出并部署到树莓派
```
