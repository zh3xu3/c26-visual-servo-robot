# C26 完整任务管线

搜索 → 导航 → 视觉接近 → 抓取 → 返回放置

## 架构

```
┌─────────────┐     TCP:5555      ┌──────────────────┐
│   台式机     │ ←──────────────── │    树莓派 (RPi)    │
│ LocateAnything│   {target,img}   │                  │
│     -3B      │ ──────────────→  │  c26_full_pipeline│
│ (GPU 推理)   │  {found,bbox,..}  │  (状态机)         │
└─────────────┘                   └──┬──────┬──────┬─┘
                                     │      │      │
                               /dev/ttyACM1 │  /dev/ttyACM0
                                     │      │      │
                                OpenMV 相机  │  SSC-32 舵机
                                             │      │
                                        /cmd_vel    机械臂
                                             │
                                        cmd_vel_bridge
                                             │
                                        STM32 麦轮底盘
```

## 状态机流程

```
SEARCH ──→ NAVIGATE ──→ APPROACH ──→ GRASP ──→ RETURN ──→ PLACE ──→ DONE
  │           │            │           │          │
  │  原地旋转  │  导航模型   │  视觉伺服  │  抓取模型  │  导航模型
  │  搜索目标  │  cmd_vel   │  接近物体   │  控制臂    │  回放置区
  │           │            │           │          │
  └─ 超时 ────┘            └─ 丢失 ────┘          └─ 超时 → PLACE
```

## 快速开始

### 1. 台式机: 启动检测服务器

```bash
# Windows
cd D:\c26_isaac\c26_isaac\desktop
start_pipeline_server.bat

# 或手动
python vila_detector_server.py --model D:/c26_isaac/models/LocateAnything-3B --port 5555
```

### 2. 树莓派: 同步文件

```bash
# 从台式机复制到 RPi
scp D:/c26_isaac/c26_isaac/scripts/c26_full_pipeline.py zh3xu3@100.74.244.29:~/c26_deploy/
scp D:/c26_isaac/c26_isaac/scripts/c26_nav_node.py zh3xu3@100.74.244.29:~/c26_deploy/
scp D:/c26_isaac/c26_isaac/scripts/test_pipeline_components.py zh3xu3@100.74.244.29:~/c26_deploy/
```

### 3. 树莓派: 组件测试

```bash
cd ~/c26_deploy

# 测试所有组件
python3 test_pipeline_components.py

# 单独测试
python3 test_pipeline_components.py --fk        # FK 计算
python3 test_pipeline_components.py --nav       # 导航模型
python3 test_pipeline_components.py --grasp     # 抓取模型
python3 test_pipeline_components.py --serial    # 串口 (机械臂)
python3 test_pipeline_components.py --camera    # OpenMV 相机
python3 test_pipeline_components.py --detect    # 台式机检测服务器
```

### 4. 树莓派: 标定 (首次使用)

```bash
# 在工作台上放 4+ 个标记物, 记录 arm_base 坐标
python3 c26_full_pipeline.py --calibrate
```

### 5. 树莓派: 运行完整任务

```bash
# 获取台式机 Tailscale IP
tailscale ip -4  # 在台式机上运行

# 完整任务 (交互式)
source /opt/ros/jazzy/setup.bash
cd ~/c26_deploy
python3 c26_full_pipeline.py --server 100.74.x.x:5555 --target "red cup"

# 跳过导航 (只测试抓取)
python3 c26_full_pipeline.py --skip-nav --obj-pos 0.2 0.1 0.05
```

### 6. 下指令方式

**终端输入** (运行后直接打字):
```
拿 红杯子 放 桌子上     ← 中文自然语言
red cup                 ← 英文目标
拿 blue bottle          ← 混合
stop                    ← 停止当前任务
quit                    ← 退出程序
```

**浏览器** (手机/电脑):
```
http://100.74.244.29:8080
```
输入目标描述，点执行。支持快捷按钮。

**ROS2 话题** (从其他节点):
```bash
ros2 topic pub --once /c26/command std_msgs/msg/String "data: '拿 red cup 放 table'"
ros2 topic echo /c26/status
```

## 观测格式

### 导航模型 (69D)

| 维度 | 内容 | 说明 |
|------|------|------|
| 0-59 | LiDAR 60 rays | / MAX_RANGE (10m) |
| 60 | robot_x | 世界坐标 |
| 61 | robot_y | 世界坐标 |
| 62 | vx | 线速度 |
| 63 | vy | 线速度 |
| 64 | omega | 角速度 |
| 65 | goal_dir_x | 单位向量 |
| 66 | goal_dir_y | 单位向量 |
| 67 | goal_dist | 距离 (m) |
| 68 | reserved | 0 |

### 抓取模型 (24D)

| 维度 | 内容 |
|------|------|
| 0-5 | 关节角度 (rad) |
| 6 | 夹爪状态 (-1=开, +1=关) |
| 7-9 | EE 位置 (FK, 相对 arm_base) |
| 10-12 | 物体位置 (相对 arm_base) |
| 13-15 | 目标位置 (相对 arm_base) |
| 16 | 抓取标志 (0/1) |
| 17-23 | 上一步动作 (7D) |

## 通信协议

| 链路 | 协议 | 说明 |
|------|------|------|
| OpenMV → RPi | USB VCP, 115200 | [0xAA][4B LE len][JPEG] |
| RPi → Desktop | TCP:5555 | 4B BE len + JSON |
| RPi → STM32 | USB Serial, 115200 | $Car:A,B,C,D! |
| RPi → Arm | USB Serial, 115200 | SSC-32 #xxxPyyyyTzzzz! |

## 关键文件

| 文件 | 位置 | 说明 |
|------|------|------|
| c26_full_pipeline.py | RPi ~/c26_deploy/ | 主管线脚本 |
| c26_nav_node.py | RPi ~/c26_deploy/ | ROS2 导航节点 (修正版) |
| c26_cmd_vel_bridge.py | RPi ~/c26_deploy/ | cmd_vel → STM32 桥接 |
| test_pipeline_components.py | RPi ~/c26_deploy/ | 组件测试 |
| vila_detector_server.py | Desktop | LocateAnything 服务器 |
| grasp_actor.onnx | RPi ~/c26_deploy/ | 抓取 ONNX 模型 |
| c26_ppo_final.onnx | RPi ~/c26_deploy/ | 导航 ONNX 模型 |
| grasp_calibration.npz | RPi ~/c26_deploy/ | 像素→arm 标定数据 |

## 调试

```bash
# 查看 ROS2 话题
ros2 topic list
ros2 topic echo /scan
ros2 topic echo /cmd_vel

# 查看串口设备
ls /dev/ttyACM* /dev/ttyUSB*

# 测试串口
echo '$DJR!' > /dev/ttyACM0

# 测试导航节点
python3 c26_nav_node.py --ros-args -p goal_x:=2.0 -p goal_y:=0.0
```
