@echo off
chcp 936 <nul >nul 2>&1
cd /d "%~dp0"
title 起飞助手 - 窗户检测 / MicoVIO（UAV_window）
setlocal EnableExtensions

set "KEY=%USERPROFILE%\.ssh\dsh_drone"
set "DRONE=visbot@192.168.2.20"
set "PY=C:\miniforge3\envs\mcpv\python.exe"
set "PYW=C:\miniforge3\envs\dinov2\python.exe"
set "PYV=%~dp0venv_yolo\Scripts\python.exe"
set "HF_HOME=%~dp0.hf"
set "HF_ENDPOINT=https://hf-mirror.com"
set "WINL=%~dp0..\_ref\UAV_window"
set "KIT=%~dp0..\window_plugin_e51"
set "S14L=%~dp0..\_ref\s14"
set "SSH=ssh -i "%KEY%" -o StrictHostKeyChecking=no -o ConnectTimeout=8 %DRONE%"
set "ADV_PORT=8093"

rem 笔记本 IP：默认 192.168.2.179，可用同目录 gcs_ip.txt 覆盖
set "GCSIP=192.168.2.179"
if exist "%~dp0gcs_ip.txt" for /f "usebackq delims=" %%i in ("%~dp0gcs_ip.txt") do set "GCSIP=%%i"
if "%GCSIP%"=="" set "GCSIP=192.168.2.179"

rem ============================================================
rem  菜单
rem ============================================================
:menu
cls
call :probe
echo.
echo  ============================================================
echo    起飞助手   窗户检测 / MicoVIO（UAV_window 6732663a，窗户链路 8d09c340）
echo  ============================================================
echo     笔记本 %GCSIP%        飞机 192.168.2.20
echo     现在在跑： 网页隧道 %P8080%   检测隧道 %P5568%   远距图 %P8091%   远距YOLO %P8098%
echo  ============================================================
echo   【一、准备】
echo     1  环境检查      ping / SSH / 两端 UAV_window 版本 / 本地插件
echo     2  准备飞行      隧道(8080+5568) + 飞机 start_all(窗户/MicoVIO) + GPU 地面端(文豪B + 旧远距独立窗口) + 远距 YOLO
echo.
echo   【二、飞之前】
echo     3  静态自检      本地插件预热 + 机载 dry-run（不解锁、不发设定点）
echo.
echo   【三、飞】
echo     4  起飞          1 普通 A 终端 / 2 远距控制台（新协议 p + , / .）/ 3 旧自动对准（已废弃，等同 2）
echo.
echo   【四、看】
echo     C  纯查看       只开识别（不跑 ~/fly.sh、不解锁、不发设定点）：OLD FAR 独立窗口=我的远距框，B 窗口=文豪近端框/点选
echo     D  文豪手持     只读手持验证：约50m远距跟踪→~12m双目交接→4m试算（先停 C；不飞）
echo     8  看状态        tmux / 端口 / GCS 进程
echo     7  看监控网页    重开隧道(8080+5568) + 浏览器 127.0.0.1:8080
echo.
echo   【五、收尾】
echo     5  收尾          停笔记本 GCS/隧道 + 飞机 tmux 会话 uav
echo.
echo   【旧红点/旧 VLM（新窗户流程不用）】
echo     6  旧红点演练    旧 stage14 sim/run_sim.py
echo     9  编号建议      旧 VLM（仅旧红点 GCS）
echo     A  方向顾问      旧 VLM（仅旧红点 GCS）
echo     B  老模型服务    仅 --legacy 回退用
echo  ============================================================
echo     0  退出
echo.
set "M="
set /p M=  请输入编号后回车（默认 1）:
if not defined M set "M=1"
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
if /i "%M%"=="A" goto adv
if /i "%M%"=="B" goto winseg
if /i "%M%"=="C" goto viewonly
if /i "%M%"=="D" goto handheld
echo.
echo   输入「%M%」不认识。请按上面列出的编号/字母。
ping -n 3 127.0.0.1 >nul
goto menu

rem ============================================================
rem  1. 环境检查
rem ============================================================
:check
echo.
echo  ========== 1. 连通性 ==========
ping -n 1 -w 1500 192.168.2.20 | findstr /C:"TTL" >nul
if errorlevel 1 goto noping
echo    OK  ping 通（本机 %GCSIP% --^> 飞机 192.168.2.20）
%SSH% "echo    OK SSH 通"
if errorlevel 1 goto nossh
echo.
echo  ========== 2. 飞机端 UAV_window ==========
%SSH% "if [ -d ~/UAV_micovio ]; then cd ~/UAV_micovio && echo    OK ~/UAV_micovio && git rev-parse --short HEAD 2>/dev/null && git log -1 --oneline 2>/dev/null && ls window_live.py stage14_mission.py scripts/start_all.sh 2>&1; else echo    x 找不到 ~/UAV_micovio（需与笔记本同为 6732663a）; fi"
echo    期望版本：6732663a（feat/window-localization；窗户链路指纹 8d09c340d1b5f2ef）
echo    注意：新流程用 MicoVIO 做 XYZ；准备时 start_all 会自动停止原生 VINS 和旧控制节点，不再检查 VINS / free_setpoints。
echo.
echo  ========== 3. 本地 UAV_window / 插件 / Python ==========
if exist "%WINL%\window_live.py" (echo    OK %WINL%\window_live.py) else (echo    x 找不到 %WINL%\window_live.py)
if exist "%WINL%\gcs_gate.py" (echo    OK %WINL%\gcs_gate.py) else (echo    x 找不到 %WINL%\gcs_gate.py)
if exist "%KIT%\inspection.py" (echo    OK %KIT%\inspection.py) else (echo    x 找不到 %KIT%\inspection.py)
if exist "%KIT%\quad_extract.py" (echo    OK %KIT%\quad_extract.py) else (echo    x 找不到 %KIT%\quad_extract.py)
if exist "%KIT%\onnx_detect.py" (echo    OK %KIT%\onnx_detect.py) else (echo    x 找不到 %KIT%\onnx_detect.py)
if exist "%KIT%\yolo26_dsE1280.pt" (echo    OK %KIT%\yolo26_dsE1280.pt) else (echo    x 找不到 %KIT%\yolo26_dsE1280.pt)
if exist "%PYV%" (echo    OK GPU GCS Python %PYV%) else (echo    x 找不到 venv_yolo Python %PYV%)
"%PYV%" -c "import torch; print('   GPU torch cuda=', torch.cuda.is_available())" 2>nul
if exist "%~dp0scripts\window_gcs_far.py" (echo    OK scripts\window_gcs_far.py（远距快照桥）) else (echo    x 找不到 scripts\window_gcs_far.py)
echo    插件版本：e51caf38（首轮基线；含 lsd_box_to_quad，宿主默认 GLASS_LSD_REFIT=0）
echo.
echo  ========== 4. 当前 tmux ==========
%SSH% "tmux ls 2>/dev/null || echo    没有"
echo.
pause & goto menu

:noping
echo.
echo    x  ping 不通 192.168.2.20
echo.
echo    按顺序检查：
echo      1) 笔记本 WiFi 是否连上同一台飞机热点（不是校园网 / 不是手机热点）
echo      2) 飞机的电源和网卡是否已上电
echo      3) 本机 IP 是不是 %GCSIP%（不是就用记事本改 gcs_ip.txt）
echo.
pause & goto menu

:nossh
echo.
echo    x  SSH 连不上（ping 通但 SSH 不通）
echo.
echo      1) 先按 5 收尾，再重试
echo      2) 还不行就 ssh -i "%KEY%" %DRONE% 手动试一次，看报什么
echo.
pause & goto menu

rem ============================================================
rem  2. 准备飞行（新流程）
rem ============================================================
:prep
echo.
echo  ============================================================
echo   准备飞行：窗户检测 / MicoVIO（新流程）
echo  ============================================================
echo.
echo  [1/4] 飞机端拉起 UAV_window（窗户 + micovio）
echo        会停止原生 VINS 和竞争的原厂规划控制节点；不改飞控参数。
%SSH% "cd ~/UAV_micovio && bash scripts/start_all.sh --gcs %GCSIP% --target window --localization micovio -y"
if errorlevel 1 (
  echo    x 机载 start_all.sh 失败：看上面的报错（先确认 ~/UAV_micovio 版本 6732663a、UART2=921600）
  pause & goto menu
)
echo.
echo  [2/4] 笔记本 SSH 隧道（网页 8080 + 检测 5568）
call :tunnel
echo.
echo  [3/4] 笔记本窗户 GCS + 远距 YOLO 8098（I/U/O 用）
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*gcs_gate*' -or $_.CommandLine -like '*window_live*' -or $_.CommandLine -like '*window_gcs_far*' -or $_.CommandLine -like '*window_handheld*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
if not exist "%~dp0start_gcs_window.bat" (echo    x 找不到 start_gcs_window.bat & pause & goto menu)
start "笔记本窗户检测 - 文豪B + 旧远距" /min cmd /c "%~dp0start_gcs_window.bat"
echo    已启动（GPU venv_yolo）：B 窗口「Window inspection - LIVE」= 文豪近端框/鼠标点选；
echo                       独立窗口「OLD FAR - my window (tracking)」= 你的旧远距框/实时跟踪（网页 8080 仍作备份）。
call "%~dp0start_yolo.bat"
echo    远距 YOLO 8098 已起/复用；8091 给 YOLO/KLT 提供 /raw.jpg 无叠框校正左目 + 帧号/采集时间/帧龄。
echo    （/snapshot.jpg 仍是给人看的合成画面，网页 8080 用；两者取自同一帧快照）
timeout /t 5 /nobreak >nul
echo.
echo  [4/4] 打开网页
call :openweb_no_tunnel
echo.
echo  ============================================================
echo   起好了。按顺序做：
echo     1. 网页「起飞配置」选「窗户」、定位源「micovio」、模式先选 check（拆桨联调）
echo        或核对后切 drive；核对 4 m 停靠/高度/限制，预览并生成 ~/fly.sh。
echo     2. 回到本菜单按 4：check 用 2（控制台看到「[仅联调]」后 O 只发 p/,/./ 预览，不发设定点）；
echo        真飞用 2，先确认 ~/fly.sh 的 WINDOW_LIVE=drive 并输入大写 FLY。3 已废弃，等同 2。
echo     3. 远距：I 检测(top20) -^> 选号(1-9，0=#10，Shift+1..9=#11-19，Shift+0=#20)
echo        -^> O：新帧确认后发一次 p + 首个方向，之后每拍只发 ,左前 / /正前 / .右前（约20 Hz）；
echo        不再补 W / QE / RF；U 在窗户模式停用。到单窗宽约 276px≈8.5m 停发并空格（只是估算，现场看垂距）。
echo     4. O 中按 T 只打断远距（发一次空格，不发 t）；停稳回显出现后再按 T，才单独发 t；看到
echo        「[gate] * T -^> 开始找窗...」后才清远距选择。失败保留选择、不自动恢复前进。
echo     5. 交接后：B 窗口 SELECT 用鼠标点单格（数字 1.. 为备用，绑定所见帧 seq；对不上会提示重选），
echo        回 A 等 READY -^> 按 K 后 1.5 秒内回车；M/空格/WASD 接管；J 降落，L 紧急降落，X 停桨。
echo     6. 飞手独立遥控接管；飞完落地后按 5 收尾。
echo     （OLD FAR 独立窗口=旧远距框；B 窗口=文豪近端画面；网页为备份；O 最长 300s，真飞/纯查看一致）
echo  ============================================================
echo.
pause & goto menu

rem ============================================================
rem  C. 纯查看（只识别、不动）
rem ============================================================
:viewonly
echo.
echo  ============================================================
echo   纯查看：只识别窗户，不执行 ~/fly.sh、不解锁、不发设定点
echo  ============================================================
echo.
echo  [1/5] 飞机端：窗户桥 + 网页监控（没在跑才起）
%SSH% "source /opt/ros/noetic/setup.bash; source /home/visbot/ros_ws/devel/setup.bash 2>/dev/null; export ROS_MASTER_URI=http://127.0.0.1:11311; pkill -f '^python3 .*window_handheld.py' 2>/dev/null; cd ~/UAV_micovio; if pgrep -f '^python3 .*window_live.py air --live' >/dev/null 2>&1; then echo    OK 窗户桥已在跑（复用）; else nohup python3 -u window_live.py air --live > /tmp/window_view.log 2>&1 & sleep 2; echo    已起窗户桥（后台等待 5568）; fi; if pgrep -f '^python3 .*flight_monitor.py' >/dev/null 2>&1; then echo    OK 网页监控已在跑（复用）; else nohup python3 -u flight_monitor.py > /tmp/flight_monitor_view.log 2>&1 & sleep 2; echo    已起网页监控（8080）; fi"
echo.
echo  [2/5] 停旧的本机 GCS（避免 tunnel 重启时把它打断）
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*window_gcs_far*' -or $_.CommandLine -like '*window_handheld*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
echo.
echo  [3/5] 笔记本 SSH 隧道（8080 网页 + 5568 检测）
call :tunnel
echo.
echo  [4/5] 笔记本 GPU 地面端（B 窗口=文豪近端框/点选；OLD FAR 独立窗口=我的旧远距跟踪）+ 远距 YOLO 8098
if not exist "%~dp0start_gcs_window.bat" (echo    x 找不到 start_gcs_window.bat & pause & goto menu)
start "笔记本窗户检测 - 纯查看（不飞）" /min cmd /c "%~dp0start_gcs_window.bat"
call "%~dp0start_yolo.bat"
timeout /t 3 /nobreak >nul
echo.
echo  [5/5] 旧远距控制台纯查看（--live，不加 --allow-move：不跑 ~/fly.sh、不注入）
start "远距 I/U/O 纯查看（不飞）" cmd /k "%PY%" scripts\fly_console.py --live
echo.
echo  打开网页 8080
call :openweb_no_tunnel
echo.
echo  ============================================================
echo   已起。怎么看：
echo     - 独立窗口「OLD FAR - my window (tracking)」= 你的旧远距框：按 I 出候选（top20）；选号后其它候选消失，只留绿色跟踪框；按 O 才持续更新（纯查看不发控制键；绿/橙/红）；T 后清空
echo     - 笔记本新起的 B 窗口「Window inspection - LIVE」= 文豪近端框/编号和虚线；SELECT 时鼠标点目标窗格
echo     - 网页 8080「识别画面」仍显示同一旧远距层（备份；可改 ≤10 张/秒）；H 可选把文豪画面叠到网页（默认关）
echo     - 纯查看不解锁、不发设定点；O 只跟踪显示（最长 300s），按单窗宽约 276px≈8.5m 停；重复按 O 不打断
echo       （8.5m/276px 仅是单窗宽估算；合框/联排窗需现场核对，停靠前由机载双目复核）
echo     - L/X 立即透传（不等取图/推理）；O 中按其它接管键先撤销自动输出再转发，之后不补发旧方向
echo     - 选号：1-9=#1-9，0=#10，Shift+1..9=#11-19，Shift+0=#20；请选干净、较大、无遮挡的窗
echo     - 要演示 T→SELECT→K 或真飞：先按 5 收尾，切 MANUAL 按 2（start_all）→
echo       网页生成 check 版 ~/fly.sh → 按 4 选 2（控制台，见到 [仅联调] 才本地 O）；
echo       交接后在 B 窗口 SELECT 鼠标点目标窗格（或按数字 1/2..），READY 后 K + 回车。
echo  ============================================================
echo.
pause & goto menu

rem ============================================================
rem  D. 文豪手持（只读：约 50m → 12m → 4m 试算）
rem ============================================================
:handheld
echo.
echo  ============================================================
echo   文豪手持（只读）：手持选窗 + 左右双目对照 + 50m→12m→4m 试算
echo  ============================================================
echo   会先停掉当前 C 纯查看（本地 GCS/控制台/隧道 + 飞机 window_live/flight_monitor）
echo   不启动飞控任务、不 arm、不发控制指令；请先拆桨、保持未解锁。
echo.
echo  [1/5] 检查飞机端手持文件与是否有飞行任务
%SSH% "cd ~/UAV_micovio && test -f window_handheld.py && test -f tools/window_handheld_ui.py && test -f tools/window_far.py && test -f scripts/start_window_handheld.sh || { echo     x 飞机端缺少手持文件（window_handheld.py/tools/window_handheld_ui.py/tools/window_far.py/scripts/start_window_handheld.sh）; exit 3; }; if tmux has-session -t uav 2>/dev/null; then echo     x tmux 会话 uav 还在：请先按 5 收尾; exit 4; fi; if pgrep -f '^python3 .*stage14_mission.py' >/dev/null 2>&1; then echo     x 检测到飞行任务在跑：请先落地并按 5 收尾; exit 5; fi; echo     OK 手持文件齐全，无飞行任务"
if errorlevel 1 (
  echo    x 检查失败：按上面提示处理
  pause & goto menu
)
set "HH=%~dp0..\_ref\UAV_window_handheld"
set "PLUG=%~dp0..\window_plugin_e51\inspection.py"
if not exist "%HH%\window_handheld.py" (echo    x 找不到 %HH%\window_handheld.py & pause & goto menu)
if not exist "%PLUG%" (echo    x 找不到巡检插件 %PLUG% & pause & goto menu)
if not exist "%~dp0..\MiniCPM-V\src\mcpv\tracker_adv.py" (echo    x 找不到 WINDOW_FAR_SRC 的 tracker_adv.py & pause & goto menu)
echo  [1b] 同步本机慢机兼容的 window_handheld.py 到飞机（保持双端版本一致）
scp -i "%KEY%" -o StrictHostKeyChecking=no -o ConnectTimeout=8 "%HH%\window_handheld.py" visbot@192.168.2.20:~/UAV_micovio/window_handheld.py
if errorlevel 1 (echo    x 同步 window_handheld.py 失败（飞机 SSH 不通？） & pause & goto menu)
echo.
echo  [2/5] 停当前纯查看（本地 GCS/控制台/隧道 + 飞机旧图传/网页监控）
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*window_gcs_far*' -or $_.CommandLine -like '*fly_console*' -or $_.CommandLine -like '*window_handheld*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='cmd.exe'\" | Where-Object { $_.CommandLine -like '*fly_console.py*' -or $_.CommandLine -like '*window_handheld.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='ssh.exe'\" | Where-Object { $_.CommandLine -like '*-L 8080*' -or $_.CommandLine -like '*-L 5568*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
%SSH% "pkill -f '^python3 .*window_live.py' 2>/dev/null; pkill -f '^python3 .*flight_monitor.py' 2>/dev/null; pkill -f '^python3 .*window_handheld.py' 2>/dev/null; echo     飞机端旧图传/监控/旧手持已停"
timeout /t 2 /nobreak >nul
echo.
echo  [3/5] 5568 隧道 + 机载采集（只读；新窗口 A）
start "" /min ssh -i "%KEY%" -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes -N -L 127.0.0.1:5568:127.0.0.1:5568 %DRONE%
timeout /t 2 /nobreak >nul
start "文豪手持 - 机载采集(只读)" cmd /k ssh -t -i "%KEY%" -o StrictHostKeyChecking=no -o ConnectTimeout=8 %DRONE% "source /opt/ros/noetic/setup.bash; source /home/visbot/ros_ws/devel/setup.bash 2>/dev/null; export ROS_MASTER_URI=http://127.0.0.1:11311; cd ~/UAV_micovio && bash scripts/start_window_handheld.sh air --live"
echo     机载采集窗口已弹出；等它显示「等候笔记本连接」...
timeout /t 7 /nobreak >nul
echo.
echo  [4/5] 笔记本：文豪手持地面端（venv_yolo GPU；--full 全程；新窗口 B；慢机兼容已设）
set "GLASS_ENGINE=torch"
set "GLASS_OVERLAP=1"
set "GLASS_WEIGHT=%~dp0..\window_plugin_e51\yolo26_dsE1280.pt"
set "GLASS_LSD_REFIT=0"
rem 慢机兼容（本机 plugin+trial 约 0.6~0.8s/帧）：放宽他 0.5s 帧间隔/1.2s 统计窗；只用于本机流程验证
set "WINDOW_HANDHELD_SLOW=1"
rem 只保留巡检组能用的分数(≥0.10)：HIGH≥0.20、LOW 0.10~0.20；丢弃极低分噪声，减少宿主处理量
set "GLASS_CONF_FLOOR=0.10"
set "PYTHONPATH=%HH%"
set "WINDOW_FAR_SRC=%~dp0..\MiniCPM-V\src\mcpv"
start "文豪手持 - 选窗/双目/试算(只读)" /D "%HH%" cmd /k %PYV% window_handheld.py ground --live --full --window-width 1.5 --plugin %PLUG%
echo.
echo  [5/5] 已启动；怎么看：
echo     - 笔记本窗口标题 "Window inspection - HANDHELD / NO CONTROL"；左图点黄色框（约 50m 开始）
echo     - 远段看 HIGH / LOW / COAST / 丢失；走到约 12m 停稳等自动交双目（连续两次测距）
echo     - 看到「抵近试算」后继续走近，观察 4m 到位；C 清空重选，Esc 关笔记本窗口
echo     - 机载采集窗口最后按 Ctrl+C 结束；回到纯查看按 C（会自动停手持）；按 5 可全部收尾
echo     - 只读：不 arm、不发控制指令；飞机仍为未解锁状态
echo     - 若地面窗口报握手/连接失败：等机载窗口出现「等候笔记本连接」后再按 D 重试
echo  ============================================================
pause & goto menu

rem ============================================================
rem  3. 静态自检
rem ============================================================
:dryrun
echo.
echo  静态自检（不解锁、不发飞行设定点）
echo.
if not exist "%WINL%\window_live.py" (echo    x 找不到 %WINL%\window_live.py & pause & goto menu)
if not exist "%KIT%\inspection.py" (echo    x 找不到 %KIT%\inspection.py & pause & goto menu)
set "GLASS_ENGINE=torch"
set "GLASS_OVERLAP=1"
set "GLASS_WEIGHT=%KIT%\yolo26_dsE1280.pt"
set "PYTHONIOENCODING=gbk:replace"
pushd "%WINL%"
"%PYV%" window_live.py ground --plugin "%KIT%\inspection.py" --dry-run --check-plugin
popd
echo.
echo  ========== 机载静态检查 ==========
%SSH% "cd ~/UAV_micovio && python3 window_live.py air --dry-run && python3 stage14_mission.py --sites-dir config --site window_4m --window-live check --micovio --dry-run"
echo.
echo  说明：这里只验证插件预热/推理和机载参数；UART2 与融合实物检查在准备/起飞预检里做。
pause & goto menu

rem ============================================================
rem  4. 起飞（远距 I/U/O + 新窗户）
rem ============================================================
:fly
echo.
echo  ============================================================
echo   起飞：新 host 窗户 + 远距 I/U/O（旧 fly_console）
echo  ============================================================
echo    前提（缺一步都不行）：
echo      1) 已在网页选「窗户」+ 定位源 micovio + check/drive，并生成 ~/fly.sh
echo      2) 真飞前先拆桨联调通过（check）；真飞在网页切 drive 重新生成
echo      3) 手上有独立遥控器，随时能接管
echo      4) 飞手确认场地净空；实飞不要在 tmux/后台/重定向里跑
echo.
echo    1 = 普通 A 终端：进入后自己输入 ~/fly.sh；check 拆桨联调用它。
echo    2 = 远距控制台：fly_console.py --live --allow-move，跑新 ~/fly.sh；
echo        独立窗口「OLD FAR」显示旧远距框/实时跟踪（光流兜底、ROI 检测、top20）；
echo        I 单帧检测(top20) / 选号(1-9,0,#Shift) / B 合并 / U（窗户模式停用）/ O 连续跟踪。
echo        选号后其它候选消失，只留绿色跟踪框；按 O 才每帧持续更新；不按 O 框不动。
echo        O：先用新帧确认目标，发一次 p + 首个方向，之后 20 Hz 只发 , / .（左前/正前/右前）；
echo        不再发 W/QE/RF，也不在丢跟踪后盲走。只在 drive「[窗户] 手动」或 check「[仅联调]」生效。
echo        停止/危险：L/X 立即透传；空格/M/WASD 等先撤销自动方向再转发；T 处理见上。
echo        检测输入用 8091 /raw.jpg（无叠框左图+帧号+帧龄），不再用合成 /snapshot.jpg；旧 YOLO 8098。
echo    3 = 已废弃的旧自动对准入口，等同 2；新协议由机载负责保持高度/航向和平滑切向。
echo        L/X 随时生效：O 注入时任何按键先停注入再转发；不要拔 SSH 或关控制台。
echo    A 终端端口转发已在菜单 2 的后台隧道里；实飞不要在 tmux/后台/重定向里跑。
echo  ============================================================
echo    1 = 普通 A 终端（check/近端；进入后自己输入 ~/fly.sh）
echo    2 = 远距控制台（真飞：新协议 p+ , / .；需确认 ~/fly.sh 是 drive 并输入大写 FLY）
echo    3 = 旧自动对准入口（已废弃，等同 2；不再发 Q/E/R/F）
echo  ============================================================
set "DM="
set /p DM=  选 1 / 2 / 3（直接回车 = 1）:
if not defined DM set "DM=1"
if "%DM%"=="2" goto fly_move
if "%DM%"=="3" goto fly_move_center
start "起飞 A 终端 - 输入 ~/fly.sh" cmd /k ssh -t -i "%KEY%" -o StrictHostKeyChecking=no -o ConnectTimeout=8 %DRONE%
echo.
echo    新窗口已弹出（A 终端）。这个菜单窗口留着别关，飞完按 5 收尾。
echo.
pause & goto menu

:fly_move
call :stack_check
call :check_fly
start "起飞 - 远距 I/U/O（新 host）" cmd /k "%PY%" scripts\fly_console.py --live --allow-move
echo.
echo    远距控制台已弹出（内部跑新 ~/fly.sh）；按提示输入大写 FLY。
echo    OLD FAR 看框/跟踪；I 候选 top20 -^> 选号 -^> O：p+, / .（约20Hz、最长300s、约8.5m停发）；
echo    O 中 T 只打断（发空格），停稳后再按 T 才单发 t；看到宿主接受行后才清选择。
echo    交接后在 B 窗口 SELECT 鼠标点目标窗格 → READY 后 K+回车；K/回车/M/J/L/X 都透传。
echo.
pause & goto menu

:fly_move_center
call :stack_check
call :check_fly
start "起飞 - 远距控制台（兼容入口）" cmd /k "%PY%" scripts\fly_console.py --live --allow-move
echo.
echo    远距控制台（旧自动对准入口，已废弃）已弹出；行为同 2，按提示输入大写 FLY。
echo    新协议由机载按 , / . 保持高度/航向和平滑切向；控制台不再补发 Q/E/R/F。
echo.
pause & goto menu

rem ============================================================
rem  5. 收尾
rem ============================================================
:stop
echo.
echo  ============================================================
echo   收尾：落地上锁后再停
echo  ============================================================
echo.
echo  [1/4] 停笔记本 GCS/窗户 + 旧回退服务
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*gcs_gate*' -or $_.CommandLine -like '*window_live*' -or $_.CommandLine -like '*window_gcs_far*' -or $_.CommandLine -like '*window_handheld*' -or $_.CommandLine -like '*fly_console*' -or $_.CommandLine -like '*winseg_worker*' -or $_.CommandLine -like '*yolo_worker*' -or $_.CommandLine -like '*vlm_bridge*' -or $_.CommandLine -like '*vlm_advisor*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='cmd.exe'\" | Where-Object { $_.CommandLine -like '*fly_console.py*' -or $_.CommandLine -like '*window_handheld.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
echo    已停（本来没在跑就忽略）
echo.
echo  [2/4] 停隧道 8080/5568
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='ssh.exe'\" | Where-Object { $_.CommandLine -like '*-L 8080*' -or $_.CommandLine -like '*-L 5568*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
echo.
echo  [3/4] 停飞机端 tmux uav 及相关进程
%SSH% "tmux kill-session -t uav 2>/dev/null; tmux kill-session -t vision 2>/dev/null; tmux kill-session -t monitor 2>/dev/null; pkill -f '^python3 .*window_live.py' 2>/dev/null; pkill -f '^python3 .*window_handheld.py' 2>/dev/null; pkill -f '^python3 .*flight_monitor.py' 2>/dev/null; pkill -f '^python3 .*run_vision.py' 2>/dev/null; pkill -f '^python3 .*stage14_mission.py' 2>/dev/null; pkill -f '^python3 .*micovio.py' 2>/dev/null; echo    飞机端已停"
echo.
echo  [4/4] 状态
call :probe
echo  ============================================================
echo   现在还在跑： 网页隧道 %P8080%   检测隧道 %P5568%
echo   （都是「·」就干净了）
echo  ============================================================
echo.
pause & goto menu

rem ============================================================
rem  6. 旧红点演练（旧仓库）
rem ============================================================
:rehearse
echo.
echo  旧红点流程演练：旧 stage14 sim/run_sim.py（不接真实飞机）
echo.
echo    1 = dock_reddot   2 = dash_reddot   3 = 桌面演练（旧 fly_console，仅旧红点）
echo.
set "S="
set /p S=  选 1 / 2 / 3（直接回车 = 1）:
if not defined S set "S=1"
if "%S%"=="3" goto rehearse_off
if "%S%"=="2" (set SC=dash_reddot) else (set SC=dock_reddot)
echo.
%SSH% "cd ~/program/UAV/src/uav_test/scripts/detect_track/UAV_vision && timeout 200 python3 -u sim/run_sim.py %SC% --set GATE_DOCK_HOLD_S=3.0 --set GATE_REFINE_WAIT_S=0.5 2>&1"
echo.
pause & goto menu

:rehearse_off
"%PY%" scripts\fly_console.py
echo.
pause & goto menu

rem ============================================================
rem  7. 看监控网页
rem ============================================================
:web
echo.
echo  重开监控网页（隧道 8080 + 5568）
echo.
call :openweb
echo.
pause & goto menu

rem ============================================================
rem  8. 看状态
rem ============================================================
:status
echo.
echo  ========== 飞机端 tmux / 版本 ==========
%SSH% "echo 版本:; cd ~/UAV_micovio 2>/dev/null && git rev-parse --short HEAD 2>/dev/null; echo tmux:; tmux ls 2>/dev/null || echo    没有; echo 状态:; source /opt/ros/noetic/setup.bash 2>/dev/null; export ROS_MASTER_URI=http://127.0.0.1:11311; timeout 4 rostopic echo -n1 /mavros/state 2>/dev/null | grep -E 'connected|armed|mode'"
echo.
echo  ========== 笔记本端口/进程 ==========
netstat -an | findstr /C:"LISTENING" | findstr /C:":8080 " 
netstat -an | findstr /C:"LISTENING" | findstr /C:":5568 "
netstat -an | findstr /C:"LISTENING" | findstr /C:":8091 " 
netstat -an | findstr /C:"LISTENING" | findstr /C:":8098 " 
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*gcs_gate*' -or $_.CommandLine -like '*window_live*' -or $_.CommandLine -like '*window_gcs_far*' -or $_.CommandLine -like '*fly_console*' -or $_.CommandLine -like '*yolo_worker*' } | ForEach-Object { 'PID ' + $_.ProcessId + '  ' + $_.CommandLine }" 2>nul
echo.
echo  怎么看：
echo    隧道 8080/5568 都应显示 LISTENING
echo    新 GCS/远距 8091/8098/控制台进程应显示在下面
echo    飞机端应有 tmux 会话 uav（main/mavros/bridge/web/tfmini_plus）
echo.
pause & goto menu

rem ============================================================
rem  9. 编号建议（旧版 VLM，仅旧红点）
rem ============================================================
:vlm
echo.
echo  编号建议（旧版 VLM：仅旧红点 GCS；新窗户流程不用）
echo.
if not exist "%~dp0scripts\vlm_bridge.py" (echo    x 找不到 scripts\vlm_bridge.py & pause & goto menu)
start "VLM 编号建议" /min "%~dp0start_vlm.bat"
echo    已在后台启动（最小化窗口，可关）。
echo.
pause & goto menu

rem ============================================================
rem  A. 方向顾问（旧版 VLM，仅旧红点）
rem ============================================================
:adv
echo.
echo  方向顾问（旧版 VLM：仅旧红点 GCS；新窗户流程不用）
echo.
if not exist "%~dp0scripts\vlm_advisor.py" (echo    x 找不到 scripts\vlm_advisor.py & pause & goto menu)
start "VLM 方向顾问" /min "%~dp0start_advisor.bat" %ADV_PORT%
echo    已在后台启动（最小化窗口，可关）。
echo.
pause & goto menu

rem ============================================================
rem  B. 老模型服务（旧红点回退）
rem ============================================================
:winseg
echo.
echo  老模型服务（SegFormer + GroundingDINO，127.0.0.1:8099）
echo  仅旧红点 --legacy 回退用；新窗户流程不用。
echo.
call "%~dp0start_winseg.bat"
pause & goto menu

rem ============================================================
rem  子过程
rem ============================================================
:stack_check
netstat -an | findstr /C:"LISTENING" | findstr /C:":5568 " >nul || goto stack_bad
netstat -an | findstr /C:"LISTENING" | findstr /C:":8091 " >nul || goto stack_bad
netstat -an | findstr /C:"LISTENING" | findstr /C:":8098 " >nul || goto stack_bad
%SSH% "tmux has-session -t uav 2>/dev/null" >nul 2>&1 || goto stack_bad
%SSH% "pgrep -f '^python3 .*window_live.py air --live' >/dev/null 2>&1" || goto stack_bad
%SSH% "pgrep -f '^python3 .*stage14_mission.py' >/dev/null 2>&1 && exit 6; exit 0"
if errorlevel 1 (echo    x 飞机上已有飞行任务在跑：先落地并按 5 收尾 & pause & goto menu)
exit /b 0

:stack_bad
echo.
echo    x 起飞前栈检查未通过：请先按 2 准备飞行（飞机 tmux uav + window_live + 本机 5568/8091/8098）
echo      （并确认 B 窗口和 OLD FAR 窗口已弹出；若在 C 纯查看或 D 手持状态，先按 5 收尾再按 2）
pause & goto menu

:check_fly
echo.
%SSH% "if [ -f ~/fly.sh ]; then echo    === 当前飞机 ~/fly.sh ===; grep -E '^(TARGET|LOCALIZATION|WINDOW_LIVE|GEN_TS|SITE)=' ~/fly.sh; else echo    x 找不到 ~/fly.sh; exit 7; fi"
if errorlevel 1 (echo    x 请先到菜单 2 的网页生成 ~/fly.sh & pause & goto menu)
%SSH% "grep -q '^WINDOW_LIVE=drive' ~/fly.sh"
if not errorlevel 1 goto check_fly_ok
echo    注意：当前 ~/fly.sh 的 WINDOW_LIVE 不是 drive（可能是 check 或旧脚本）！
echo       真飞请先在网页切 drive 重新生成 ~/fly.sh；若只是拆桨 check 联调可以继续。
set "GOC="
set /p GOC=  继续启动控制台？(y/N):
if /i not "%GOC%"=="y" goto menu
:check_fly_ok
exit /b 0

:tunnel
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='ssh.exe'\" | Where-Object { $_.CommandLine -like '*-L 8080*' -or $_.CommandLine -like '*-L 5568*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" 2>nul
start "" /min ssh -i "%KEY%" -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes -N -L 8080:127.0.0.1:8080 -L 5568:127.0.0.1:5568 %DRONE%
timeout /t 2 /nobreak >nul
exit /b 0

:openweb_no_tunnel
start "" http://127.0.0.1:8080
echo    浏览器已打开 127.0.0.1:8080
exit /b 0

:openweb
call :tunnel
start "" http://127.0.0.1:8080
echo    隧道已开（8080 + 5568，那个最小化 ssh 窗口别关），浏览器已打开 127.0.0.1:8080
exit /b 0

:probe
set "P8080=·"
set "P5568=·"
set "P8091=·"
set "P8098=·"
netstat -an | findstr /C:"LISTENING" | findstr /C:":8080 " >nul 2>&1 && set "P8080=在"
netstat -an | findstr /C:"LISTENING" | findstr /C:":5568 " >nul 2>&1 && set "P5568=在"
netstat -an | findstr /C:"LISTENING" | findstr /C:":8091 " >nul 2>&1 && set "P8091=在"
netstat -an | findstr /C:"LISTENING" | findstr /C:":8098 " >nul 2>&1 && set "P8098=在"
exit /b 0

:bye
call :probe
echo.
if "%P8080%%P5568%%P8091%%P8098%"=="····" (
  echo   已经全部停了，可以关窗口。
) else (
  echo   注意：还有东西在跑（上面标「在」的项），建议先按 5 收尾再关。
)
echo.
exit /b 0
