@echo off
chcp 936 >nul
cd /d "%~dp0"
title 完整评测

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

echo 第 1 步: 跑评测...
"%PY%" -u eval\run_eval.py --mode open
if errorlevel 1 goto fail
echo.
echo 第 2 步: 生成报告...
"%PY%" eval\make_report.py
if errorlevel 1 goto fail
echo.
echo 第 3 步: 生成插图...
"%PY%" eval\make_figures.py
echo.
echo 完成。报告在 eval 目录。
explorer "%CD%\eval"
pause
exit /b 0

:fail
echo.
echo [错误] 评测失败，请检查 Ollama 是否启动。
pause
exit /b 1