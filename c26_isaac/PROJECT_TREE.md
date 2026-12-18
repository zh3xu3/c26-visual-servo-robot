# C26 Isaac Sim 项目结构

```
D:\c26_isaac\c26_isaac\
├── assets/                          # 资产文件
│   ├── scenes/                      # 场景文件
│   ├── urdf/                        # URDF 模型
│   │   ├── c26.urdf.xacro
│   │   └── c26_flat.urdf
│   └── usd/                         # USD 模型
│       └── c26.usd
│
├── checkpoints_isaac/               # 模型检查点
│   ├── c26_ppo_final_352k_steps_26stages.pt  # 最终 PPO 模型
│   ├── c26_ppo_actor.onnx           # ONNX 导出模型
│   ├── obs_mean.npy, obs_var.npy    # 观测归一化参数
│   └── curriculum_state.json        # Curriculum 状态
│
├── config/                          # 配置文件
│   ├── training_config.yaml         # 训练配置
│   └── auto_tune.json               # 自动调参配置
│
├── controllers/                     # 控制器
│   ├── pid_controller.py            # PID 控制器
│   └── hybrid_controller.py         # 混合控制器
│
├── conversion/                      # 转换工具
│   ├── urdf_to_usd.py              # URDF → USD
│   ├── expand_xacro.py             # Xacro 展开
│   └── add_lidar.py                # 添加 LiDAR
│
├── desktop/                         # 台式机端代码
│   ├── vila_detector_server.py      # LocateAnything 推理服务 (TCP 5555)
│   └── vision_web_viewer.py         # Web 查看器 (HTTP 8080)
│
├── env/                             # 环境
│   ├── isaac_nav_env.py             # Isaac Sim 导航环境
│   └── parallel_nav_env.py          # 并行导航环境
│
├── models/                          # 模型定义
│   ├── lidar_nav_models.py          # Actor/Critic 网络
│   └── reference_models.py          # 参考模型
│
├── scripts/                         # 训练/测试脚本
│   ├── train_ppo.py                 # PPO 训练 (26 阶段 curriculum)
│   ├── train_bc_sac.py              # SAC 训练
│   ├── train_curriculum_sac.py      # Curriculum SAC
│   ├── test_*.py                    # 各种测试脚本
│   └── analyze_failures.py          # 失败分析
│
├── utils/                           # 工具函数
│   ├── mecanum_ik.py                # 麦克纳姆轮逆运动学
│   └── reference_reward.py          # 参考奖励函数
│
├── ros2_infer_node.py               # ROS2 推理节点 (Pi 端)
├── vision_track_node.py             # 视觉跟踪节点 (Pi 端)
├── vision_goal_nav.py               # 视觉目标导航 (Pi 端)
├── cmd_vel_car_bridge.py            # cmd_vel 桥接
├── start_vila_nav.sh                # Pi 端启动脚本
├── export_onnx.py                   # ONNX 导出
└── monitor_training.py              # 训练监控
```

## 关键文件说明

### 训练相关
- `scripts/train_ppo.py` — PPO 训练，26 阶段 curriculum
- `env/parallel_nav_env.py` — 并行环境，观测归一化、奖励函数
- `models/lidar_nav_models.py` — Actor/Critic 网络

### 部署相关 (Pi 端)
- `ros2_infer_node.py` — LiDAR 导航推理，订阅 /scan, /nav_goal
- `vision_track_node.py` — 视觉跟踪，OpenMV → TCP → /nav_goal
- `cmd_vel_car_bridge.py` — cmd_vel → C26 电机指令
- `start_vila_nav.sh` — 一键启动脚本

### 部署相关 (台式机)
- `desktop/vila_detector_server.py` — LocateAnything-3B 推理服务
- `desktop/vision_web_viewer.py` — Web 查看器

### 模型文件
- `checkpoints_isaac/c26_ppo_final_352k_steps_26stages.pt` — 最终 PPO 模型
- `checkpoints_isaac/c26_ppo_actor.onnx` — ONNX 导出 (Pi 端使用)
