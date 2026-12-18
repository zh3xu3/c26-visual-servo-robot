@echo off
echo Stopping all Python processes...
taskkill /F /IM python.exe 2>nul
timeout /t 2 /nobreak >nul

echo Starting Web Control Console...
cd /d D:\c26_isaac\c26_isaac\desktop
start /B python web_nav_control.py --port 8080 --rpi-host 100.74.244.29 --rpi-port 8081

echo.
echo Web Console started at http://localhost:8080
echo.
pause
