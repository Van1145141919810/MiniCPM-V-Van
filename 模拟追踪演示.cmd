@echo off
chcp 936 >nul
cd /d "%~dp0"
title 红点追踪模拟演示

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

echo ============================================================
echo   红点追踪 全流程模拟（不需要飞机）
echo ============================================================
echo   用真实立面图模拟红点从 50 m 变大到 10 m，
echo   跑完整状态机：ACQUIRE - TRACK - APPROACH - HANDOFF
echo.
echo   操作：
echo     鼠标单击   选中候选
echo     回车       确认目标
echo     W A S D    模拟手动接管
echo     T          恢复自动追踪
echo     空格       软暂停 / 继续
echo     X 或 Esc   退出
echo.
echo   想看全自动流程请选 2。
echo ============================================================
echo.
echo   1 = 交互模式（自己点点看）
echo   2 = 全自动（演示用，17 秒跑完并录视频）
echo.
set /p MODE=输入 1 或 2 后回车（直接回车 = 1）:
if "%MODE%"=="" set MODE=1

if "%MODE%"=="2" (
  "%PY%" scripts\demo_track_sim.py --auto --record eval\demo_out\track_sim.mp4 --duration 17
) else (
  "%PY%" scripts\demo_track_sim.py
)

echo.
echo 结果：eval\demo_out\track_sim.mp4 （视频） + track_sim_*.json （状态转移日志）
pause