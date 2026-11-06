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
echo   按物理公式让红点从 50 m 变大到 10 m，跑完整状态机。
echo   检测链路与真机一致：每帧 JPEG 压缩后跑 HSV 阈值。
echo.
echo   操作：
echo     鼠标单击   选中候选
echo     回车       确认目标
echo     W A S D    模拟手动接管
echo     T          恢复自动追踪
echo     空格       软暂停 / 继续
echo     O          模拟遮挡 1.5 秒（验证重捕获）
echo     X 或 Esc   退出
echo.
echo   1 = 交互模式（自己点点看，按 O 试遮挡）
echo   2 = 全自动 + 自动遮挡（演示用，录制视频）
echo   3 = 纯自动（不遮挡，看顺畅流程）
echo.
set /p MODE=输入 1 / 2 / 3 后回车（直接回车 = 1）:
if "%MODE%"=="" set MODE=1

if "%MODE%"=="2" (
  "%PY%" scripts\demo_track_sim.py --auto --occlude-at 8 --record eval\demo_out\track_sim_occl.mp4 --duration 22
) else if "%MODE%"=="3" (
  "%PY%" scripts\demo_track_sim.py --auto --record eval\demo_out\track_sim.mp4 --duration 19
) else (
  "%PY%" scripts\demo_track_sim.py
)

echo.
echo 结果在 eval\demo_out\ 下（mp4 视频 + track_sim_*.json 状态日志）
pause