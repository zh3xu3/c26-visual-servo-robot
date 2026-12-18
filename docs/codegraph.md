# C26 视觉导航小车 - 代码架构图

## 项目概览

C26 是一个基于 Isaac Sim 仿真和强化学习（PPO）的视觉导航小车项目。项目包含训练、仿真、部署三个主要阶段。

---

## 模块依赖关系图

```mermaid
graph TB
    subgraph "训练阶段"
        A[train_ppo.py] --> B[models/lidar_nav_models.py]
        A --> C[env/parallel_nav_env.py]
        B --> D[skrl框架]
        C --> E[Isaac Sim API]
    end
    
    subgraph "模型导出"
        F[export_onnx.py] --> B
        F --> G[ONNX格式]
    end
    
    subgraph "部署阶段"
        H[ros2_infer_node.py] --> G
        H --> I[ROS2框架]
        H --> J[LiDAR驱动]
    end
    
    subgraph "测试脚本"
        K[scripts/test_*.py] --> C
        K --> B
    end
    
    subgraph "工具模块"
        L[utils/mecanum_ik.py]
        M[utils/reference_reward.py]
        N[controllers/pid_controller.py]
        O[controllers/hybrid_controller.py]
    end
    
    C --> M
    A --> M
```

---

## 核心数据流

```mermaid
sequenceDiagram
    participant Env as Isaac Sim环境
    participant Obs as 观测数据
    participant Model as PPO模型
    participant Action as 动作输出
    participant Robot as 机器人执行
    
    Env->>Obs: 生成观测
    Note over Obs: LiDAR(60维) + 本体感知(9维) + 目标(3维) = 72维
    
    Obs->>Model: 输入观测向量
    Model->>Model: LiDAR编码器(1D-CNN)
    Model->>Model: 本体感知编码器(MLP)
    Model->>Model: 共享层(全连接)
    Model->>Action: 输出动作(3维)
    Note over Action: [vx, vy, wz] 速度指令
    
    Action->>Robot: 执行动作
    Robot->>Env: 物理仿真步进
    Env->>Obs: 新的观测
```

---

## 文件结构与功能说明

### 核心模块

```
c26_isaac/
├── env/                          # 环境模块
│   ├── isaac_nav_env.py         # 单机器人环境 (Gymnasium接口)
│   └── parallel_nav_env.py      # 并行环境 (多机器人同时训练)
│
├── models/                       # 网络模型
│   ├── lidar_nav_models.py      # Actor-Critic网络 (1D-CNN + MLP)
│   └── reference_models.py      # 参考模型
│
├── scripts/                      # 训练和测试脚本
│   ├── train_ppo.py             # PPO训练主脚本 (课程学习)
│   ├── train_bc_pretrain.py     # 行为克隆预训练
│   ├── train_bc_sac.py          # BC + SAC混合训练
│   ├── test_*.py                # 各种测试脚本
│   └── analyze_failures.py      # 失败分析
│
├── controllers/                  # 控制器
│   ├── pid_controller.py        # PID控制器
│   └── hybrid_controller.py     # 混合控制器
│
├── utils/                        # 工具函数
│   ├── mecanum_ik.py            # 麦克纳姆轮运动学
│   └── reference_reward.py      # 参考奖励函数
│
├── export_onnx.py               # ONNX模型导出
├── ros2_infer_node.py           # ROS2推理节点
└── monitor_training.py          # 训练监控
```

---

## 网络架构详解

### Actor网络 (策略网络)

```mermaid
graph LR
    subgraph "输入层"
        A[LiDAR数据<br/>60维]
        B[本体感知<br/>9维]
    end
    
    subgraph "LiDAR编码器"
        C[Conv1D: 1→64<br/>kernel=5]
        D[Conv1D: 64→128<br/>kernel=5, stride=2]
        E[Conv1D: 128→256<br/>kernel=3, stride=2]
        F[AdaptiveAvgPool1d]
        G[Linear: 256→128]
    end
    
    subgraph "本体感知编码器"
        H[Linear: 9→64]
        I[Linear: 64→64]
    end
    
    subgraph "共享层"
        J[Linear: 192→512]
        K[Linear: 512→512]
        L[Linear: 512→256]
    end
    
    subgraph "输出层"
        M[Linear: 256→3<br/>tanh激活]
    end
    
    A --> C --> D --> E --> F --> G
    B --> H --> I
    G --> J
    I --> J
    J --> K --> L --> M
```

### Critic网络 (价值网络)

```mermaid
graph LR
    subgraph "输入层"
        A[LiDAR数据<br/>60维]
        B[本体感知<br/>9维]
        C[动作<br/>3维]
    end
    
    subgraph "编码器"
        D[LiDAR编码器<br/>同Actor]
        E[本体感知编码器<br/>同Actor]
    end
    
    subgraph "价值网络"
        F[Linear: 195→512]
        G[Linear: 512→512]
        H[Linear: 512→256]
        I[Linear: 256→1]
    end
    
    A --> D
    B --> E
    D --> F
    E --> F
    C --> F
    F --> G --> H --> I
```

---

## 训练流程

```mermaid
flowchart TD
    A[开始训练] --> B{选择阶段}
    
    B -->|阶段1| C[无障碍物<br/>距离0.15-0.25m]
    B -->|阶段2| D[1个障碍物<br/>距离0.3-0.4m]
    B -->|阶段3| E[2个障碍物<br/>距离0.3-0.8m]
    B -->|阶段4| F[3个障碍物<br/>距离0.3-0.8m]
    B -->|阶段5| G[4个障碍物<br/>距离0.3-1.0m]
    
    C --> H{成功率>80%?}
    D --> I{成功率>50%?}
    E --> J{成功率>20%?}
    F --> K{成功率>15%?}
    G --> L{成功率>20%?}
    
    H -->|是| D
    I -->|是| E
    J -->|是| F
    K -->|是| G
    L -->|是| M[训练完成]
    
    H -->|否| C
    I -->|否| D
    J -->|否| E
    K -->|否| F
    L -->|否| G
```

---

## 部署流程

```mermaid
flowchart LR
    subgraph "训练机器"
        A[训练完成] --> B[导出ONNX]
        B --> C[保存预处理器统计]
    end
    
    subgraph "树莓派"
        D[加载ONNX模型] --> E[加载预处理器]
        E --> F[ROS2推理节点]
        F --> G[订阅/scan话题]
        F --> H[订阅/nav_goal话题]
        G --> I[模型推理]
        H --> I
        I --> J[发布/cmd_vel话题]
        J --> K[电机控制]
    end
    
    C -->|SCP传输| D
```

---

## 关键参数配置

### 观测空间 (72维)
- **LiDAR数据**: 60维 (归一化到[0,1])
- **本体感知**: 9维
  - 位置 (x, y)
  - 朝向 (yaw)
  - 线速度 (vx, vy)
  - 角速度 (wz)
  - 目标距离
  - 目标角度差
  - 到达标志
- **目标信息**: 3维
  - 相对位置 (dx, dy)
  - 距离

### 动作空间 (3维)
- **vx**: 前进速度 [-1, 1] m/s
- **vy**: 横向速度 [-1, 1] m/s
- **wz**: 旋转速度 [-1, 1] rad/s

### 奖励函数
```python
reward = (
    到达奖励 * 1.0 +           # 到达目标给大奖励
    距离变化奖励 * 0.5 +        # 接近目标给正奖励
    朝向奖励 * 0.3 +            # 朝向目标给正奖励
    碰撞惩罚 * -1.0 +           # 碰撞给大惩罚
    时间惩罚 * -0.01            # 每步小惩罚
)
```

---

## 技术栈

| 组件 | 技术 |
|------|------|
| 仿真环境 | Isaac Sim (Omniverse) |
| 强化学习框架 | skrl 2.1.0 |
| 深度学习 | PyTorch |
| 机器人中间件 | ROS2 Jazzy |
| 模型部署 | ONNX Runtime |
| 编程语言 | Python 3.12 |
| 目标平台 | Raspberry Pi 5 (ARM64) |

---

## 文件依赖关系表

| 文件 | 依赖 | 被依赖 |
|------|------|--------|
| `env/isaac_nav_env.py` | Isaac Sim, gymnasium, numpy | scripts/test_*.py |
| `env/parallel_nav_env.py` | Isaac Sim, gymnasium, numpy, torch | train_ppo.py |
| `models/lidar_nav_models.py` | torch, skrl | train_ppo.py, export_onnx.py |
| `scripts/train_ppo.py` | env, models, skrl | - |
| `export_onnx.py` | models, torch | - |
| `ros2_infer_node.py` | ROS2, onnxruntime, numpy | - |
| `utils/reference_reward.py` | numpy | env/*.py |
| `controllers/pid_controller.py` | numpy | ros2_infer_node.py |
