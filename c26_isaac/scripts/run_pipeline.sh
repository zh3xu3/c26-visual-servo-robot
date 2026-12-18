#!/bin/bash
# C26 Full Pipeline 启动脚本
# 自动 source ROS2 环境

source /opt/ros/jazzy/setup.bash
cd ~/c26_deploy

# 默认参数
SERVER="${SERVER:-100.120.49.70:5555}"
TARGET="${TARGET:-red cup}"

echo "=========================================="
echo " C26 Full Pipeline"
echo " Server: $SERVER"
echo " Target: $TARGET"
echo "=========================================="

python3 c26_full_pipeline.py \
    --server "$SERVER" \
    --target "$TARGET" \
    "$@"
