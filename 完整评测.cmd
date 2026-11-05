@echo off
chcp 936 >nul
cd /d "%~dp0"
title MiniCPM-V 完整评测

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

echo ============================================================
echo   MiniCPM-V 完整评测
echo   第 1 步: 在自有数据上跑评测（开放描述模式）
echo   第 2 步: 自动生成 markdown 报告
echo   第 3 步: 生成汇报插图
echo ============================================================
echo.

"%PY%" -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:11434/api/tags',timeout=3);print('[ok] Ollama 已就绪')"
if errorlevel 1 (
  echo [警告] Ollama 未响应，尝试启动...
  start "" /min ollama serve
  timeout /t 6 >nul
)

echo.
echo ---------- 第 1 步: 跑评测 ----------
"%PY%" -u eval\run_eval.py --mode open
if errorlevel 1 goto fail

echo.
echo ---------- 第 2 步: 生成报告 ----------
"%PY%" eval\make_report.py
if errorlevel 1 goto fail

echo.
echo ---------- 第 3 步: 生成插图 ----------
"%PY%" eval\make_figures.py

echo.
echo ============================================================
echo   完成。报告在 eval 目录（report_*.md），插图在 eval\figures
echo ============================================================
explorer "%CD%\eval"
pause
exit /b 0

:fail
echo.
echo [错误] 评测失败，请看上面的报错信息。
echo   常见原因: Ollama 未启动 / 模型未下载 / Python 环境不对
pause
exit /b 1
