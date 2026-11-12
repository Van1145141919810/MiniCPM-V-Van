@echo off
chcp 936 >nul
cd /d "%~dp0"
title 起飞助手 - 文豪 S14 穿环/破窗

set "KEY=%USERPROFILE%\.ssh\dsh_drone"
set "DRONE=visbot@192.168.2.20"
set "FS=~/cpmvbyhuang/free_setpoints.sh"
set "SSH=ssh -i "%KEY%" -o StrictHostKeyChecking=no -o ConnectTimeout=8 %DRONE%"

:menu
cls
echo ============================================================
echo   起飞助手（文豪的 S14 飞控 + 黄圣鑫的视觉参数）
echo ============================================================
echo   1 = 环境检查（只读：谁在发设定点 / 控制节点）
echo   2 = 准备飞行（关抢占栈 + 起视觉 + 起监控，tmux 托管）
echo   3 = dry-run（只打印生效参数，不飞）
echo   4 = 起飞（新开终端窗口跑 fly.sh）
echo   5 = 收尾（停视觉/监控/关 tmux 会话）
echo   6 = 流程演练（sim 假数据跑完整步骤链，不飞）
echo   7 = 看监控网页（开 SSH 隧道 + 浏览器）
echo   8 = 看视觉日志（最近 20 行）
echo   0 = 退出本菜单
echo.
set /p M=输入 0-8 回车(默认 1):
if "%M%"=="" set M=1

if "%M%"=="0" goto bye
if "%M%"=="1" goto check
if "%M%"=="2" goto prep
if "%M%"=="3" goto dryrun
if "%M%"=="4" goto fly
if "%M%"=="5" goto stop
if "%M%"=="6" goto rehearse
if "%M%"=="7" goto web
if "%M%"=="8" goto vlog
echo 输入无效 & pause & goto menu

:check
echo.
echo ---------- 1. 连通性 ----------
ping -n 1 -w 1500 192.168.2.20 | findstr /C:"TTL" >nul || (echo   x ping 不通 & pause & goto menu)
echo   OK ping 通
%SSH% "echo   OK SSH 通"
echo.
echo ---------- 2. 谁在发设定点（只读） ----------
%SSH% "bash %FS% --status"
echo.
echo 判读：出现 geometric_controller / ego_planner / traj_server = 会抢设定点
echo       处理：选 2（会用 free_setpoints.sh 关掉，保留 VINS）
echo.
pause & goto menu

:prep
echo.
echo ---------- 1. 关掉抢占设定点的栈（保留 VINS） ----------
%SSH% "bash %FS%"
echo.
echo ---------- 2. 起视觉（tmux 托管，红点，能驱动飞机） ----------
%SSH% "bash ~/cpmvbyhuang/start_vision.sh drive"
echo.
echo ---------- 3. 起监控网页（tmux 托管） ----------
%SSH% "bash ~/cpmvbyhuang/start_monitor.sh"
echo.
echo 下一步：选 7 看网页，确认机况全绿（geometric_controller 必须显示未运行）
echo         然后在网页里选档案「演示优化」、点"生成 fly.sh"
echo.
pause & goto menu

:dryrun
echo.
set /p SITE=档案名(直接回车=演示优化):
if "%SITE%"=="" set SITE=演示优化
echo ---------- dry-run：%SITE% 的生效参数包络（不飞） ----------
%SSH% "cd ~/program/UAV/src/uav_test/scripts/detect_track/s14 && python3 stage14_mission.py --site %SITE% --dry-run 2>&1 | tail -26"
echo.
pause & goto menu

:fly
echo.
echo ---------- 起飞：新开终端窗口跑 fly.sh ----------
echo   前提：已在网页里点过"生成 fly.sh"（60 秒内有效）
echo   新窗口里输入 yes 确认，然后飞机起飞到 1.5 m
echo.
start "飞行 - 按 T 交接 / 1-5 选点 / G 冲刺" cmd /k ssh -t -i "%KEY%" -o StrictHostKeyChecking=no %DRONE% "bash ~/fly.sh"
echo   已弹出新窗口。
echo.
pause & goto menu

:stop
echo.
echo ---------- 收尾 ----------
%SSH% "pkill -f vision_bridge.py 2>/dev/null; pkill -f run_vision.py 2>/dev/null; pkill -f flight_monitor.py 2>/dev/null; tmux kill-session -t vision 2>/dev/null; tmux kill-session -t monitor 2>/dev/null; echo   已停 vision / monitor / tmux"
echo   注意：确认飞机已落地或已回手动
echo.
pause & goto menu

:rehearse
echo.
echo ---------- 流程演练（他的 sim，假数据，不飞） ----------
echo   1 = dock_reddot（停靠：Detect -^> Approach -^> Refine -^> Hold）
echo   2 = dash_reddot（冲刺：... -^> CommitTrack -^> Dash）
set /p S=选 1 或 2(默认 1):
if "%S%"=="2" (set SC=dash_reddot) else (set SC=dock_reddot)
echo   场景: %SC%
echo   （约 45 秒，停靠悬停已缩到 3 秒；会一直滚日志，别中断）
%SSH% "cd ~/program/UAV/src/uav_test/scripts/detect_track/s14 && timeout 200 python3 -u sim/run_sim.py %SC% --set GATE_DOCK_HOLD_S=3.0 --set GATE_REFINE_WAIT_S=0.5 2>&1"
echo.
pause & goto menu

:web
echo.
echo ---------- 开 SSH 隧道看监控网页 ----------
echo   隧道: 本机 8080 -^> 飞机 127.0.0.1:8080（会弹一个最小化的 ssh 窗口）
echo   浏览器会打开 http://127.0.0.1:8080
echo   那个 ssh 窗口【别关】，关了隧道就断；看完关掉它即可。
echo.
start "" /min ssh -i "%KEY%" -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes -N -L 8080:127.0.0.1:8080 %DRONE%
timeout /t 3 /nobreak >nul
start "" http://127.0.0.1:8080
echo.
pause & goto menu

:vlog
echo.
echo ---------- 视觉日志（最近 20 行） ----------
%SSH% "tail -20 /tmp/vision.log 2>/dev/null | grep -vE '^$'"
echo.
echo ---------- tmux 会话 ----------
%SSH% "tmux ls 2>/dev/null || echo   没有 tmux 会话"
echo.
pause & goto menu

:bye
echo 退出。
exit /b 0