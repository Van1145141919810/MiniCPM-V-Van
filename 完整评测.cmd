@echo off
chcp 936 >nul
cd /d "%~dp0"
title MiniCPM-V 评测

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

echo ============================================================
echo   MiniCPM-V 评测（算指标，不是演示）
echo ============================================================
echo   这个程序会真的跑模型，得到准确率 / 误报率 / 漏报率。
echo   要"给领导看效果"，请双击 模型演示.cmd（15 秒出图）。
echo.
echo   请选择跑哪一组：
echo.
echo     1 = 快速自检     自有 38 条      约 1 分钟
echo     2 = 标准         自有 + 手机 42   约 3 分钟
echo     3 = 完整         再加 CMP 200 条  约 15 分钟
echo.
set /p MODE=输入 1 / 2 / 3 后回车（直接回车 = 1）:

if "%MODE%"=="" set MODE=1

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

if "%MODE%"=="2" (
  echo.
  echo --- 追加：手机实拍 42 条 ---
  "%PY%" -u eval\run_eval.py --mode open --labels eval\labels_shot.csv
)

if "%MODE%"=="3" (
  echo.
  echo --- 追加：CMP 客观真值 200 条 ---
  "%PY%" -u eval\run_eval.py --mode open --labels eval\labels_clean.csv
)

echo.
echo ---------- 第 2 步: 生成报告 ----------
"%PY%" eval\make_report.py
if errorlevel 1 goto fail

echo.
echo ---------- 第 3 步: 打印汇总 ----------
"%PY%" eval\show_summary.py

echo.
echo 报告在 eval 目录（report_*.md）
echo.
set /p OPEN=要打开 eval 目录吗？(y/n):
if /i "%OPEN%"=="y" explorer "%CD%\eval"
pause
exit /b 0

:fail
echo.
echo [错误] 评测失败，请检查 Ollama 是否启动、模型是否已下载。
pause
exit /b 1