@echo off
REM C26 Pipeline — 台式机启动脚本
REM 启动 LocateAnything-3B 检测服务器
REM
REM 用法: 双击运行, 或在命令行执行
REM   start_pipeline_server.bat
REM   start_pipeline_server.bat --port 5555 --no-gui

echo ============================================
echo  C26 LocateAnything Detection Server
echo ============================================
echo.

cd /d D:\c26_isaac\c26_isaac\desktop

REM 检查模型路径
set MODEL_PATH=D:\c26_isaac\models\LocateAnything-3B
if not exist "%MODEL_PATH%" (
    echo [WARN] 模型路径不存在: %MODEL_PATH%
    echo [WARN] 尝试使用 HuggingFace Hub 自动下载
    set MODEL_PATH=nvidia/LocateAnything-3B
)

echo 模型: %MODEL_PATH%
echo 端口: 5555
echo.
echo 树莓派连接方式:
echo   python3 c26_full_pipeline.py --server %COMPUTERNAME%:5555 --target "red cup"
echo.
echo 获取台式机 Tailscale IP:
echo   tailscale ip -4
echo.

python vila_detector_server.py --model "%MODEL_PATH%" --port 5555 %*

pause
