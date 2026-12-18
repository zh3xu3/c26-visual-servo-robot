#!/bin/bash
# C26 RPi 全量部署脚本 —— 导航 + 机械臂 + 管线
# 用法: ./deploy_rpi.sh <pi_user@pi_host>
# 例如: ./deploy_rpi.sh zh3xu3@100.74.244.29

set -e

PI_TARGET="${1:?用法: $0 <pi_user@pi_host>}"

echo "=== C26 RPi 全量部署 ==="
echo "目标: $PI_TARGET"
echo ""

DEPLOY_DIR="/tmp/c26_deploy_$$"
mkdir -p "$DEPLOY_DIR/models"
mkdir -p "$DEPLOY_DIR/scripts"

# ======== 1. ONNX 模型 ========
echo "[1/5] 复制 ONNX 模型..."
# 统一来源: c26_isaac/checkpoints_isaac (内层, 70D 正确版本)
cp ../checkpoints_isaac/manager_ppo_actor.onnx "$DEPLOY_DIR/models/"
# 外部数据格式模型需连带 .data 文件, 否则 RPi 加载失败
if [ -f ../checkpoints_isaac/manager_ppo_actor.onnx.data ]; then
    cp ../checkpoints_isaac/manager_ppo_actor.onnx.data "$DEPLOY_DIR/models/"
fi
cp ../checkpoints_isaac/c26_ppo_actor.onnx "$DEPLOY_DIR/models/"
cp ../checkpoints_isaac/c26_ppo_final.onnx "$DEPLOY_DIR/models/"
cp ../scripts/grasp_actor_v6.onnx "$DEPLOY_DIR/models/"
ls -lh "$DEPLOY_DIR/models/"

# ======== 2. 导航 + 部署脚本 ========
echo "[2/5] 复制脚本..."
cp ../obs_definition.py "$DEPLOY_DIR/scripts/"
cp ../ros2_hierarchical_nav.py "$DEPLOY_DIR/scripts/"
cp ../ros2_infer_node.py "$DEPLOY_DIR/scripts/"
cp ./c26_nav_node.py "$DEPLOY_DIR/scripts/"
cp ./c26_cmd_vel_bridge.py "$DEPLOY_DIR/scripts/"
cp ./c26_full_pipeline.py "$DEPLOY_DIR/scripts/"
cp ./deploy_grasp_rpi.py "$DEPLOY_DIR/scripts/"
cp ./deploy_arm_rpi.py "$DEPLOY_DIR/scripts/"

# ======== 3. Launch 文件 ========
echo "[3/5] 创建 launch 文件..."
cat > "$DEPLOY_DIR/scripts/nav_bringup.launch.py" << 'LAUNCH_EOF'
import os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='c26_nav', executable='hierarchical_nav_node',
            name='hierarchical_nav', output='screen',
            parameters=[{
                'manager_model': os.path.expanduser('~/models/manager_ppo_actor.onnx'),
                'worker_model': os.path.expanduser('~/models/c26_ppo_actor.onnx'),
                'max_linear_vel': 0.5, 'max_angular_vel': 1.0,
                'arrive_dist': 0.3, 'subgoal_interval': 35,
                'subgoal_scale': 0.4, 'dynamic_goal': True,
            }],
        ),
    ])
LAUNCH_EOF

# ======== 4. 安装脚本 ========
echo "[4/5] 创建安装脚本..."
cat > "$DEPLOY_DIR/install_rpi.sh" << 'INSTALL_EOF'
#!/bin/bash
set -e

echo "=== C26 RPi 安装 ==="
mkdir -p ~/models
C26_PKG=~/c26_nav_ws/src/c26_nav
mkdir -p $C26_PKG/c26_nav

# 模型
cp /tmp/c26_deploy/models/*.onnx ~/models/
# 外部数据格式模型 (.onnx.data) 必须一并拷贝, 否则加载失败
cp /tmp/c26_deploy/models/*.onnx.data ~/models/ 2>/dev/null || true
echo "Models: $(ls ~/models/)"

# 脚本 → Python 包
cp /tmp/c26_deploy/scripts/ros2_hierarchical_nav.py $C26_PKG/c26_nav/
cp /tmp/c26_deploy/scripts/ros2_infer_node.py $C26_PKG/c26_nav/
cp /tmp/c26_deploy/scripts/obs_definition.py $C26_PKG/c26_nav/
cp /tmp/c26_deploy/scripts/nav_bringup.launch.py $C26_PKG/
touch $C26_PKG/c26_nav/__init__.py

# 脚本 → 独立部署目录 (~/c26_deploy/)
DEPLOY_DIR=~/c26_deploy
mkdir -p $DEPLOY_DIR
cp /tmp/c26_deploy/scripts/c26_nav_node.py $DEPLOY_DIR/
cp /tmp/c26_deploy/scripts/c26_cmd_vel_bridge.py $DEPLOY_DIR/
cp /tmp/c26_deploy/scripts/c26_full_pipeline.py $DEPLOY_DIR/
cp /tmp/c26_deploy/scripts/deploy_grasp_rpi.py $DEPLOY_DIR/
cp /tmp/c26_deploy/scripts/deploy_arm_rpi.py $DEPLOY_DIR/
cp /tmp/c26_deploy/scripts/obs_definition.py $DEPLOY_DIR/
cp /tmp/c26_deploy/models/*.onnx $DEPLOY_DIR/
cp /tmp/c26_deploy/models/*.onnx.data $DEPLOY_DIR/ 2>/dev/null || true

# ROS2 包
if [ ! -f $C26_PKG/package.xml ]; then
    cat > $C26_PKG/package.xml << 'PKG_EOF'
<?xml version="1.0"?>
<package format="3">
  <name>c26_nav</name>
  <version>1.0.0</version>
  <description>C26 Navigation</description>
  <maintainer email="pi@c26.local">pi</maintainer>
  <license>MIT</license>
  <exec_depend>rclpy</exec_depend>
  <exec_depend>sensor_msgs</exec_depend>
  <exec_depend>geometry_msgs</exec_depend>
  <exec_depend>nav_msgs</exec_depend>
  <exec_depend>std_msgs</exec_depend>
  <exec_depend>onnxruntime</exec_depend>
  <export><build_type>ament_python</build_type></export>
</package>
PKG_EOF

    cat > $C26_PKG/setup.py << 'SETUP_EOF'
from setuptools import setup
setup(name='c26_nav', version='1.0.0', packages=['c26_nav'],
    data_files=[('share/ament_index/resource_index/packages', ['resource/c26_nav']),
                ('share/c26_nav', ['nav_bringup.launch.py'])],
    install_requires=['setuptools'],
    entry_points={'console_scripts': [
        'hierarchical_nav_node = c26_nav.ros2_hierarchical_nav:main',
        'nav_infer_node = c26_nav.ros2_infer_node:main',
    ]})
SETUP_EOF
    mkdir -p $C26_PKG/resource && touch $C26_PKG/resource/c26_nav
fi

# 依赖
pip install onnxruntime pyserial opencv-python

# 编译
cd ~/c26_nav_ws && colcon build --packages-select c26_nav 2>/dev/null || echo "colcon build skipped (not critical)"

echo ""
echo "=== 安装完成 ==="
echo ""
echo "--- ROS2 导航 ---"
echo "  ros2 run c26_nav hierarchical_nav_node"
echo ""
echo "--- 完整管线 ---"
echo "  cd ~/c26_deploy"
echo "  python3 c26_full_pipeline.py --server PC_IP:5555 --target 'red cup'"
echo ""
echo "--- 组件测试 ---"
echo "  python3 c26_nav_node.py"
echo "  python3 c26_cmd_vel_bridge.py --port /dev/ttyACM0"
echo "  python3 deploy_grasp_rpi.py"
echo ""
INSTALL_EOF
chmod +x "$DEPLOY_DIR/install_rpi.sh"

# ======== 5. 传输 ========
echo "[5/5] 传输到 $PI_TARGET ..."
tar czf /tmp/c26_deploy.tar.gz -C /tmp "c26_deploy_$$"
scp /tmp/c26_deploy.tar.gz "$PI_TARGET:/tmp/"
ssh "$PI_TARGET" "cd /tmp && tar xzf c26_deploy.tar.gz && cd c26_deploy_$$ && bash install_rpi.sh"
rm -rf "$DEPLOY_DIR" /tmp/c26_deploy.tar.gz

echo ""
echo "=== 部署完成 ==="
