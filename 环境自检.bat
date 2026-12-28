@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到独立环境 .venv，请先双击运行 setup_env.bat
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m src.cli selfcheck
echo.
echo 如需同时测试 API Key 是否可用，请运行：.venv\Scripts\python.exe -m src.cli selfcheck --api
pause
