@echo off
chcp 936 >nul
cd /d "%~dp0"
title 起飞助手 - 文豪 S14 穿环/破窗

set "KEY=%USERPROFILE%\.ssh\dsh_drone"
set "DRONE=visbot@192.168.2.20"
set "FS=~/cpmvbyhuang/free_setpoints.sh"
set "S14=~/program/UAV/src/uav_test/scripts/detect_track/s14"
set "SSH=ssh -i "%KEY%" -o StrictHostKeyChecking=no -o ConnectTimeout=8 %DRONE%"

echo ============================================================
echo   起飞助手（文豪的 S14 飞控 + 黄圣鑫的视觉增强）
echo ============================================================
echo   1 = 环境检查（只读：谁在发设定点 / 谁在跑控制节点）
echo   2 = 准备飞行（关抢占栈 + 起视觉 + 起监控网页）
echo   3 = dry-run（只打印生效参数，不飞，不需要 ROS）
echo   4 = 起飞（新开一个终端窗口跑 fly.sh）
echo   5 = 收尾（停视觉、停监控网页）
echo   6 = 流程演练（sim 假数据跑完整步骤链，不需要飞机/ROS，不飞）
echo.
set /p M=输入 1-6 回车(默认 1):
if "%M%"=="" set M=1

if "%M%"=="1" goto check
if "%M%"=="2" goto prep
if "%M%"=="3" goto dryrun
if "%M%"=="4" goto fly
if "%M%"=="5" goto stop
if "%M%"=="6" goto rehearse
echo 输入无效 & pause & exit /b 1

:check
echo.
echo ---------- 1. 连通性 ----------
ping -n 1 -w 1500 192.168.2.20 | findstr /C:"TTL" || (echo   ? ping 不通 & pause & exit /b 1)
echo   ? ping 通
%SSH% "echo SSH_OK"
echo.
echo ---------- 2. 谁在发设定点（只读） ----------
%SSH% "bash %FS% --status"
echo.
echo 判读：出现 geometric_controller / ego_planner / traj_server 等 = 会抢设定点
echo       要关就再运行本脚本选 2（会用 free_setpoints.sh 关掉，保留 VINS）
echo.
pause & exit /b 0

:prep
echo.
echo ---------- 1. 关掉抢占设定点的栈（保留 VINS） ----------
%SSH% "bash %FS%"
echo.
echo ---------- 2. 起视觉（机上检测，红点，能驱动飞机） ----------
echo   如果改用地面检测：run_vision.py gate_gcs --target reddot --gcs ^<笔记本IP^>
%SSH% "cd %S14% && pkill -f vision_bridge.py; nohup python3 run_vision.py gate --target reddot --drive > /tmp/vision.log 2>&1 & sleep 3; tail -12 /tmp/vision.log"
echo.
echo ---------- 3. 起监控网页 ----------
%SSH% "cd %S14% && pkill -f flight_monitor.py; nohup python3 flight_monitor.py > /tmp/monitor.log 2>&1 & sleep 3; head -25 /tmp/monitor.log"
echo.
echo 上面如果打印了浏览器地址，用那个地址打开；打开后：
echo   · 先看机况检查是不是全绿（geometric_controller 必须显示"未运行"）
echo   · 再调参数/档案，点"生成 fly.sh"
echo.
pause & exit /b 0

:dryrun
echo.
echo ---------- dry-run：只打印生效参数包络，不飞 ----------
echo   可以带档案：--site ^<档案名^>（不填就用默认）
set /p SITE=档案名(直接回车=默认):
if "%SITE%"=="" (
  %SSH% "cd %S14% && python3 stage14_mission.py --dry-run 2>&1 | tail -40"
) else (
  %SSH% "cd %S14% && python3 stage14_mission.py --site %SITE% --dry-run 2>&1 | tail -40"
)
echo.
echo 看完重点：TARGET_KIND 是不是 reddot；min_d_px 是不是 5；dot_d 是不是 0.20
echo.
pause & exit /b 0

:fly
echo.
echo ---------- 起飞：新开终端窗口跑 fly.sh ----------
echo   前提：已经在监控网页里点过"生成 fly.sh"（60 秒内有效）
echo   新窗口里会要你输入 yes 确认，然后飞机起飞到 1.5 m
echo.
start "飞行 - 按 T 交接 / 1-5 选点 / G 冲刺" cmd /k ssh -t -i "%KEY%" -o StrictHostKeyChecking=no %DRONE% "bash ~/fly.sh"
echo   已弹出新窗口。也可以自己开普通 SSH 终端手敲： bash ~/fly.sh
echo.
pause & exit /b 0

:rehearse
echo.
echo ---------- 流程演练：用他的 sim 跑完整状态机（不飞） ----------
echo   1 = dock_reddot  停靠：Detect -^> ApproachDock -^> Refine -^> Hold
echo   2 = dash_reddot  冲刺：Detect -^> ApproachDash -^> Refine -^> PlanLocked -^> CommitTrack -^> Dash
set /p S=选 1 或 2(默认 2):
if "%S%"=="1" (set SC=dock_reddot) else (set SC=dash_reddot)
echo   演练场景: %SC%
%SSH% "cd %S14% && timeout 180 python3 sim/run_sim.py %SC% 2>&1 | tail -60"
echo.
echo 演练看什么：Detect 有没有选对点、Approach 有没有抵近、Refine 有没有锁定、有没有走到 Dash
echo.
pause & exit /b 0
:stop
echo.
echo ---------- 收尾 ----------
%SSH% "pkill -f vision_bridge.py; pkill -f run_vision.py; pkill -f flight_monitor.py; echo 已停"
echo   注意：飞机此时应该已经降落或在悬停；控制权请确认回 POSCTL/手动
echo.
pause & exit /b 0