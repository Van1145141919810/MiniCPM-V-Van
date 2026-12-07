@echo off
rem ============================================================================
rem  start_yolo.bat —— 常驻 YOLO 模型服务（新版窗户检测，127.0.0.1:8098）
rem
rem  为什么要有这个：
rem    fly_console 的新交互（I 检测 / 数字选 / O 自动接近）用的是 YOLO26，
rem    它跑在 venv_yolo 里。若等服务第一次被调用才加载，要等 5~13 秒；
rem    这个脚本在「准备飞行」(按 2) 时就把它拉起来，之后按 4 秒开。
rem
rem  启动方式：
rem    用 PowerShell 的 Start-Process -WindowStyle Hidden 拉起（**不用 start /min**：
rem    在无桌面/最小化终端里 start 建窗口会失败，子进程继承管道导致父批处理卡住）。
rem
rem  用完怎么关：
rem    菜单按 5（收尾）会自动杀掉；也可以直接 Stop-Process 对应进程。
rem
rem  回滚：
rem    新版不可用时，按 4 起飞前用 --legacy 启动 fly_console（走老的
rem    SegFormer+GroundingDINO，8099 由 start_winseg.bat 负责，不受影响）。
rem ============================================================================
setlocal
cd /d "%~dp0"

rem 已经在跑就别再起一个
netstat -an | findstr /C:"LISTENING" | findstr /C:":8098 " >nul 2>&1
if not errorlevel 1 (
    echo   YOLO 服务已在运行 ^(127.0.0.1:8098^)
    exit /b 0
)

if not exist "%~dp0venv_yolo\Scripts\python.exe" (
    echo   x 找不到 venv_yolo\Scripts\python.exe —— 跳过 YOLO 服务
    exit /b 1
)
if not exist "%~dp0eval\wlab\weights\yolo26_dsE1280.pt" (
    echo   x 找不到权重 eval\wlab\weights\yolo26_dsE1280.pt —— 跳过 YOLO 服务
    exit /b 1
)

echo   启动 YOLO 服务（首次加载约 5~13 秒，之后一直常驻）...
powershell -NoProfile -Command "Start-Process -WindowStyle Hidden -FilePath '%~dp0venv_yolo\Scripts\python.exe' -ArgumentList '%~dp0scripts\yolo_worker.py','--listen','8098','--weights','%~dp0eval\wlab\weights\yolo26_dsE1280.pt' -RedirectStandardOutput '%~dp0yolo_server.log' -RedirectStandardError '%~dp0yolo_server.err'" >nul 2>&1

rem 等它就绪（最多 60 秒）
set /a _i=0
:wait
if %_i% geq 30 goto :timeout
netstat -an | findstr /C:"LISTENING" | findstr /C:":8098 " >nul 2>&1
if not errorlevel 1 goto :ok
ping -n 3 127.0.0.1 >nul 2>&1
set /a _i+=1
goto :wait

:ok
echo   YOLO 服务已就绪 ^(127.0.0.1:8098, 用时约 %_i% x2 秒^)
exit /b 0

:timeout
echo   ! YOLO 服务 60 秒内没就绪 —— 看 yolo_server.log / yolo_server.err
exit /b 1
