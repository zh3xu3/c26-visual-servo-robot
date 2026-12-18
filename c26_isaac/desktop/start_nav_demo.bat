@echo off
REM C26 导航演示启动脚本
REM 启动 LocateAnything 服务器 + Web 导航控制台

echo ============================================
echo   C26 视觉导航演示系统
echo ============================================
echo.

cd /d D:\c26_isaac\c26_isaac\desktop

REM 检查 LocateAnything 服务器
echo [1/2] 启动 LocateAnything 视觉服务器...
set MODEL_PATH=D:\c26_isaac\models\LocateAnything-3B

REM 检查端口是否已占用
netstat -ano | findstr :5555 >nul
if %errorlevel%==0 (
    echo [OK] 视觉服务器已在运行 (端口 5555)
) else (
    echo 启动视觉服务器...
    start /B python vila_detector_server.py --model "%MODEL_PATH%" --port 5555 --no-gui
    timeout /t 3 /nobreak >nul
    echo [OK] 视觉服务器已启动
)

echo.
echo [2/2] 启动 Web 导航控制台...
echo.
echo ============================================
echo   访问地址: http://localhost:8080
echo.
echo   功能:
echo   - 点击摄像头画面选择导航目标
echo   - 调整机械臂视角（右侧面板）
echo   - 设置检测目标描述
echo.
echo   树莓派需要运行:
echo   python3 c26_nav_control_server.py
echo ============================================
echo.

python web_nav_control.py --port 8080 --rpi-host 100.74.244.29

pause
