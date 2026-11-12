@echo off
chcp 936 >nul
cd /d "%~dp0"
title MiniCPM-V 全量提问演示

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

echo ============================================================
echo   全量提问演示（8 张图 x 11 项）
echo ============================================================
echo   场景 6 项: 概述 / 楼层 / 窗数 / 开合 / 遮挡 / 清晰度
echo   建筑 5 项: 类型 / 外墙 / 排列 / 附着物 / 照度
echo.
echo   每张约 15-20 秒，8 张共约 2.5 分钟。
echo.

"%PY%" scripts\demo_full_qa.py --open

echo.
echo 演示图已保存到 eval\demo_out\full_qa_demo.jpg
echo 若失败，请先确认 Ollama 已启动（命令行执行 ollama serve）。
echo.
pause