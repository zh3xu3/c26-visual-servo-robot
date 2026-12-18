@echo off
rem C26 Raspberry Pi unified test bench - double-click entry point.
rem Forwards only port 8100 and opens the page after the health check passes.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
  pwsh -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-C26-TestHub.ps1" %*
) else (
  powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-C26-TestHub.ps1" %*
)
set EXITCODE=%ERRORLEVEL%
if not %EXITCODE%==0 (
  echo.
  echo Startup failed with exit code %EXITCODE%. See the message above.
  pause
)
exit /b %EXITCODE%
