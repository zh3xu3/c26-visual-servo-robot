#!/bin/bash
# C26 树莓派控制服务重启脚本
# 在树莓派上运行此脚本

echo "============================================"
echo "  C26 Control Service Restart"
echo "============================================"

# 停止旧服务
echo "[1/3] Stopping old service..."
pkill -f c26_nav_control_server
sleep 2

# 检查是否停止成功
if pgrep -f c26_nav_control_server > /dev/null; then
    echo "Warning: Service still running, force killing..."
    pkill -9 -f c26_nav_control_server
    sleep 1
fi

# 进入目录
cd ~/c26_deploy

# 启动新服务
echo "[2/3] Starting new service with 921600 baud..."
nohup python3 c26_nav_control_server.py --port 8081 --cam-port /dev/ttyACM1 > server.log 2>&1 &

# 等待启动
sleep 3

# 检查是否启动成功
if pgrep -f c26_nav_control_server > /dev/null; then
    echo "[3/3] Service started successfully!"
    echo ""
    echo "============================================"
    echo "  Service Status:"
    echo "  - Port: 8081"
    echo "  - Camera: /dev/ttyACM1 @ 921600 baud"
    echo "  - Log: ~/c26_deploy/server.log"
    echo "============================================"
    echo ""
    echo "Now refresh browser: http://localhost:8080"
else
    echo "[ERROR] Service failed to start!"
    echo "Check log: cat ~/c26_deploy/server.log"
fi
