@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到独立环境 .venv，请先双击运行 setup_env.bat
    pause
    exit /b 1
)
echo 正在启动本地审校台 http://127.0.0.1:8765 （关闭本窗口即停止服务）...
".venv\Scripts\python.exe" -m src.cli review --port 8765
pause
