@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到独立环境 .venv，请先双击运行 setup_env.bat
    pause
    exit /b 1
)
set "WORK=%~1"
if "%WORK%"=="" set "WORK=example"
if not "%~2"=="" goto HAVE_CH
set /p CH=请输入话数（例如 1 或 12）：
goto ASK_SRC
:HAVE_CH
set "CH=%~2"
:ASK_SRC
set /p SRC=请输入本地原图目录或 zip 路径（例如 sources\%WORK%\ch%CH%）：
if "%SRC%"=="" set "SRC=sources\%WORK%\ch%CH%"
set /p TITLE=请输入本话中文标题（可留空自动解析）：

if "%TITLE%"=="" (
    ".venv\Scripts\python.exe" -m src.cli auto --work "%WORK%" --ch "%CH%" --src "%SRC%"
) else (
    ".venv\Scripts\python.exe" -m src.cli auto --work "%WORK%" --ch "%CH%" --src "%SRC%" --title "%TITLE%"
)
echo.
echo 运行结束，PDF 默认在 output\pdf\ 下（可在 config.json 修改 out_dir）。
pause
