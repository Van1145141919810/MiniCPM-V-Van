@echo off
rem ============================================================================
rem  start_winseg.bat —— 常驻模型服务（SegFormer + GroundingDINO）
rem
rem  为什么要有这个：
rem    fly_console 每次启动都要加载两个模型（20~60 秒），而按 4 的时候你只能干等。
rem    这个服务在「准备飞行」(按 2) 时就把模型加载好并常驻在 127.0.0.1:8099，
rem    之后每次按 4，控制台连上就能用，**几乎秒开**。
rem
rem  用完怎么关：
rem    菜单按 5（收尾）会自动杀掉；或者直接关掉标着「模型服务」的那个窗口。
rem ============================================================================
setlocal
cd /d "%~dp0"

rem 已经在跑就别再起一个（两个会抢 CPU/内存）
netstat -an | findstr /C:"LISTENING" | findstr /C:":8099 " >nul 2>&1
if not errorlevel 1 (
    echo   模型服务已在运行 ^(127.0.0.1:8099^)
    exit /b 0
)

set "HF_HOME=%~dp0.hf"
set "HF_ENDPOINT=https://hf-mirror.com"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
set "TRANSFORMERS_VERBOSITY=error"

if not exist "%~dp0venv_det\Scripts\python.exe" (
    echo   x 找不到 venv_det\Scripts\python.exe —— 跳过模型服务
    exit /b 1
)

echo   启动模型服务（首次加载约 20~60 秒，之后一直常驻）...
start "模型服务 - 别关" /min cmd /c ""%~dp0venv_det\Scripts\python.exe" "%~dp0scripts\winseg_worker.py" --listen 8099 > "%~dp0winseg_server.log" 2>&1"

rem 等它就绪（最多 90 秒），顺便打印结果
set /a _i=0
:wait
if %_i% geq 45 goto :timeout
netstat -an | findstr /C:"LISTENING" | findstr /C:":8099 " >nul 2>&1
if not errorlevel 1 goto :ok
ping -n 3 127.0.0.1 >nul 2>&1
set /a _i+=1
goto :wait

:ok
echo   模型服务已就绪 ^(127.0.0.1:8099, 用时约 %_i% x2 秒^)
exit /b 0

:timeout
echo   ! 模型服务 90 秒内没就绪 —— 看 winseg_server.log
exit /b 1
