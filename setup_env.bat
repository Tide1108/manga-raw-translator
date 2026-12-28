@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在创建独立 Python 环境并下载模型（首次约需数分钟到十几分钟）...
where py >nul 2>nul && set "BOOTSTRAP_PY=py -3"
if "%BOOTSTRAP_PY%"=="" set "BOOTSTRAP_PY=python"
%BOOTSTRAP_PY% setup_env.py %*
if errorlevel 1 (
    echo.
    echo [失败] 安装未完成，请查看 setup_log.txt 获取详细日志。
    pause
    exit /b 1
)
pause
