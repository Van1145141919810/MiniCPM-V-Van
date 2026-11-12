@echo off
chcp 936 <nul >nul 2>&1
cd /d "%~dp0"
title 起飞助手 - S14 地面检测模式（gate_gcs）

set "KEY=%USERPROFILE%\.ssh\dsh_drone"
set "DRONE=visbot@192.168.2.20"
set "PY=C:\miniforge3\envs\mcpv\python.exe"
set "S14L=%~dp0..\_ref\s14"
set "SSH=ssh -i "%KEY%" -o StrictHostKeyChecking=no -o ConnectTimeout=8 %DRONE%"

rem 笔记本 IP：默认 192.168.2.179，可用同目录 gcs_ip.txt 覆盖
set "GCSIP="
set "GCSIP=192.168.2.179"
if exist "%~dp0gcs_ip.txt" for /f "usebackq delims=" %%i in ("%~dp0gcs_ip.txt") do set "GCSIP=%%i"
if "%GCSIP%"=="" set "GCSIP=192.168.2.179"

:menu
cls
echo ============================================================
echo   起飞助手  ——  gate_gcs（地面检测，笔记本跑检测 + 大模型）
echo   笔记本 IP: %GCSIP%      飞机: 192.168.2.20
echo ============================================================
echo   1 = 环境检查（谁在发设定点 / 控制节点）
echo   2 = 准备飞行（关抢占栈 + 飞机桥 + 笔记本检测 + 监控 + 隧道）
echo   3 = dry-run（只打印生效参数，不飞）
echo   4 = 起飞（新终端跑 fly.sh）
echo   5 = 收尾（停飞机 tmux + 笔记本检测 + 隧道）
echo   6 = 流程演练（sim，不飞）
echo   7 = 看监控网页（隧道 + 浏览器）
echo   8 = 看状态（视觉日志 + 回包 Hz + 候选）
echo   9 = VLM 第二意见（实时建议，只打印不发指令）
echo   0 = 退出
echo.
set /p M=输入 0-9 回车(默认 1):
if "%M%"=="" set M=1
if "%M%"=="0" goto bye
if "%M%"=="1" goto check
if "%M%"=="2" goto prep
if "%M%"=="3" goto dryrun
if "%M%"=="4" goto fly
if "%M%"=="5" goto stop
if "%M%"=="6" goto rehearse
if "%M%"=="7" goto web
if "%M%"=="8" goto status
if "%M%"=="9" goto vlm
echo 输入无效 & pause & goto menu

:check
echo.
echo ---------- 1. 连通性 ----------
ping -n 1 -w 1500 192.168.2.20 | findstr /C:"TTL" >nul || (echo   x ping 不通 & pause & goto menu)
echo   OK ping 通   (%GCSIP% -^> 192.168.2.20)
%SSH% "echo   OK SSH 通"
echo.
echo ---------- 2. 谁在发设定点 ----------
%SSH% "bash ~/cpmvbyhuang/free_setpoints.sh --status"
echo.
echo 期望：Publishers: None
echo 有人抢就跑选项 2（会关掉，保留 VINS）
echo.
pause & goto menu

:prep
echo.
echo ---------- 1. 关掉抢占设定点的栈 ----------
%SSH% "bash ~/cpmvbyhuang/free_setpoints.sh"
echo.
echo ---------- 2. 飞机桥切到 gate_gcs，回包发给 %GCSIP% ----------
%SSH% "bash ~/cpmvbyhuang/start_vision_gcs.sh %GCSIP%"
echo.
echo   1 = 只检测不驱动（SIM，练手/看画面）
echo   2 = 驱动飞机（REAL，真飞用这个）
set /p MODE=选 1 或 2(默认 1):
if "%MODE%"=="2" (set GMODE=2) else (set GMODE=1)
echo   地面模式: --mode %GMODE%
echo ---------- 3. 笔记本起地面检测（gcs_gate --scale 1.0，每目 1920x1080，--mode 1 不驱动）----------
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" ^| Where-Object { $_.CommandLine -like '*gcs_gate*' } ^| ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
if not exist "%S14L%\gcs_gate.py" (echo   x 找不到 %S14L%\gcs_gate.py & pause & goto menu)
start "笔记本检测 - 别关" /min "%~dp0start_gcs.bat" %GMODE%
echo   已启动（最小化窗口，别关它）
timeout /t 8 /nobreak >nul
echo.
echo ---------- 4. 飞机监控网页 ----------
%SSH% "bash ~/cpmvbyhuang/start_monitor.sh"
echo.
echo ---------- 5. 打开网页 ----------
call :openweb
echo.
echo 检查顺序：
echo   1. 网页「机况检查」全绿（geometric_controller 未运行）
echo   2. 「识别画面」有图（笔记本 8091）
echo   3. 「起飞配置」选档案「演示优化」
echo   4. 跑选项 8 看回包 Hz，应为 10~15
echo.
pause & goto menu

:dryrun
echo.
set /p SITE=档案名(直接回车=演示优化):
if "%SITE%"=="" set SITE=演示优化
%SSH% "cd ~/program/UAV/src/uav_test/scripts/detect_track/s14 && python3 stage14_mission.py --site %SITE% --dry-run 2>&1 | tail -26"
echo.
pause & goto menu

:fly
echo.
echo ---------- 起飞 ----------
echo   前提：网页里点过"生成 fly.sh"（60 秒内有效）
echo   新窗口里输入 yes 确认
echo.
start "飞行 - 按 T 交接 / 1-5 选点 / G 冲刺" cmd /k ssh -t -i "%KEY%" -o StrictHostKeyChecking=no %DRONE% "bash ~/fly.sh"
echo   已弹出新窗口。
echo.
pause & goto menu

:stop
echo.
echo ---------- 收尾 ----------
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" ^| Where-Object { $_.CommandLine -like '*vlm_bridge*' } ^| ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
echo   VLM 建议桥已停（如果没有在跑会忽略）
%SSH% "pkill -f vision_bridge.py 2>/dev/null; pkill -f run_vision.py 2>/dev/null; pkill -f flight_monitor.py 2>/dev/null; tmux kill-session -t vision 2>/dev/null; tmux kill-session -t monitor 2>/dev/null; echo   飞机端已停"
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" ^| Where-Object { $_.CommandLine -like '*gcs_gate*' } ^| ForEach-Object { Stop-Process -Id $_.ProcessId -Force; '  笔记本检测已停 PID ' + $_.ProcessId }" 2>nul
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='ssh.exe'\" ^| Where-Object { $_.CommandLine -like '*-L 8080*' } ^| ForEach-Object { Stop-Process -Id $_.ProcessId -Force; '  隧道已关 PID ' + $_.ProcessId }" 2>nul
echo   完成
echo.
pause & goto menu

:rehearse
echo.
echo ---------- 流程演练（sim，不飞，约 45 秒）----------
echo   1 = dock_reddot    2 = dash_reddot
set /p S=选 1 或 2(默认 1):
if "%S%"=="2" (set SC=dash_reddot) else (set SC=dock_reddot)
echo   场景: %SC%   （会一直滚日志，别中断）
%SSH% "cd ~/program/UAV/src/uav_test/scripts/detect_track/s14 && timeout 200 python3 -u sim/run_sim.py %SC% --set GATE_DOCK_HOLD_S=3.0 --set GATE_REFINE_WAIT_S=0.5 2>&1"
echo.
pause & goto menu

:web
echo.
echo ---------- 监控网页 ----------
call :openweb
echo.
pause & goto menu

:status
echo.
echo ---------- 飞机桥日志（看 上行 / 回包 Hz）----------
%SSH% "tail -4 /tmp/vision_gcs.log 2>/dev/null || tail -4 /tmp/vision.log 2>/dev/null"
echo.
echo ---------- 笔记本检测（最后 3 条统计）----------
if exist "%TEMP%\gcs_gate.log" (
  powershell -NoProfile -Command "Get-Content -Path '%TEMP%\gcs_gate.log' -Encoding Default -Tail 12 ^| Where-Object { $_ -match 'fps=|found=' } ^| Select-Object -Last 3"
) else (
  echo   没有日志（笔记本检测没起？）
)
echo.
echo ---------- tmux ----------
%SSH% "tmux ls 2>/dev/null || echo   没有"
echo.
pause & goto menu

:vlm
echo.
echo ---------- VLM 第二意见（只打印建议，不发指令）----------
echo   用 MiniCPM-V 把候选并排对比，把建议画到「识别画面」上
echo   ★ 一次性设置：网页「识别画面」右边的 [地址] 填
echo       http://127.0.0.1:8092/snapshot.jpg
echo     之后画面顶部会有一条绿字 VLM SUGGEST: #N
echo   你看着按数字 + T 即可；它说错了不采纳就行
echo.
if not exist "%~dp0scripts\vlm_bridge.py" (echo   x 找不到 scripts\vlm_bridge.py & pause & goto menu)
start "VLM 建议服务" /min "%~dp0start_vlm.bat"
echo   已在后台启动（最小化窗口，可关）。建议看网页，不看这个窗口。
echo.
pause & goto menu

:openweb
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='ssh.exe'\" ^| Where-Object { $_.CommandLine -like '*-L 8080*' } ^| ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
start "" /min ssh -i "%KEY%" -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes -N -L 8080:127.0.0.1:8080 %DRONE%
timeout /t 3 /nobreak >nul
start "" http://127.0.0.1:8080
echo   隧道已开（那个最小化 ssh 窗口别关），浏览器已打开 127.0.0.1:8080
exit /b 0

:bye
echo 退出。
exit /b 0