#!/bin/bash
# C26 Full Pipeline — 树莓派一键部署
#
# 用法:
#   ./deploy_pipeline_rpi.sh                    # 默认搜索 "red cup"
#   ./deploy_pipeline_rpi.sh "blue bottle"      # 搜索指定目标
#   ./deploy_pipeline_rpi.sh --skip-nav         # 跳过导航测试
#   ./deploy_pipeline_rpi.sh --calibrate        # 标定模式

set -e

DEPLOY_DIR="$HOME/c26_deploy"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 同步文件到树莓派部署目录
echo "[DEPLOY] 同步文件..."
cp "$SCRIPT_DIR/c26_full_pipeline.py" "$DEPLOY_DIR/"
cp "$SCRIPT_DIR/c26_nav_node.py" "$DEPLOY_DIR/"
cp "$SCRIPT_DIR/c26_full_pipeline.launch.py" "$DEPLOY_DIR/"

cd "$DEPLOY_DIR"

# 检查依赖
echo "[DEPLOY] 检查依赖..."
python3 -c "import onnxruntime, cv2, numpy, serial" 2>/dev/null || {
    echo "缺少依赖, 安装中..."
    pip3 install onnxruntime opencv-python-headless numpy pyserial
}

# 检查模型
for model in c26_ppo_final.onnx grasp_actor.onnx; do
    if [ ! -f "$model" ]; then
        echo "[ERROR] 模型不存在: $model"
        echo "请从台式机复制: scp D:/c26_isaac/c26_isaac/checkpoints_isaac/c26_ppo_final.onnx zh3xu3@100.74.244.29:~/c26_deploy/"
        echo "             scp D:/c26_isaac/c26_isaac/scripts/grasp_actor_v6.onnx zh3xu3@100.74.244.29:~/c26_deploy/grasp_actor.onnx"
        exit 1
    fi
done

# 启动
echo "[DEPLOY] 启动管线..."
if [ "$1" = "--calibrate" ]; then
    python3 c26_full_pipeline.py --calibrate
elif [ "$1" = "--skip-nav" ]; then
    shift
    python3 c26_full_pipeline.py --skip-nav --obj-pos 0.2 0.1 0.05 "$@"
else
    TARGET="${1:-red cup}"
    shift 2>/dev/null || true
    python3 c26_full_pipeline.py --target "$TARGET" "$@"
fi
