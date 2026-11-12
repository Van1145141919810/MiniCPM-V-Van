@echo off
chcp 936 >nul
cd /d "%~dp0"
title MiniCPM-V 场景描述演示（10 张）

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

echo ============================================================
echo   整图场景描述演示（文档 §3.1 要求的粒度）
echo   每张图回答四件事：几层楼 / 多少扇窗 / 开还是关 / 有没有遮挡
echo ============================================================
echo.
echo   共 10 张，覆盖：远距 / 中距 / 树遮挡 / 近距 / 超近距
echo                       夜景 / 负例（塔、室内）/ 手机实拍
echo.
echo   首次推理约 6 秒/张，全程约 1 分钟。
echo.

"%PY%" scripts\demo_scene_10.py --open

echo.
echo 演示图已保存到 eval\demo_out\scene_demo_10.jpg
echo 若失败，请先确认 Ollama 已启动（命令行执行 ollama serve）。
echo.
pause