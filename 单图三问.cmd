@echo off
chcp 936 >nul
cd /d "%~dp0"
title MiniCPM-V 单图三问

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

if "%~1"=="" (
  set "IMG=eval\crops\win08_w1.jpg"
  echo [提示] 未拖入图片，使用默认样例 eval\crops\win08_w1.jpg
  echo [提示] 也可以把任意 jpg/png 拖到本文件图标上再运行
) else (
  set "IMG=%~1"
)

echo.
echo ============================================================
echo   MiniCPM-V 单图三问: 是不是窗户 / 开还是关 / 有没有反光
echo   图片: %IMG%
echo ============================================================
echo.

"%PY%" scripts\demo_inspect.py "%IMG%" --open

echo.
echo 说明图已保存在 eval\demo_out\ 目录下。
echo 若提示运行失败，请先确认 Ollama 已启动（命令行执行 ollama serve）。
echo.
pause
