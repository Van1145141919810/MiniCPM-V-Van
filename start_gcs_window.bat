@echo off
chcp 936 <nul >nul 2>&1
cd /d "%~dp0..\_ref\UAV_window" || (echo 找不到 _ref\UAV_window & pause & exit /b 1)

set "KIT=%~dp0..\window_plugin_e51"
rem 2026-12-30：地面端改用 venv_yolo（torch cu126 + CUDA）；dinov2 是 CPU 版 torch，插件约 0.3s/帧太慢
set "PY=%~dp0venv_yolo\Scripts\python.exe"

if not exist "%PY%" (echo 找不到 GCS Python: "%PY%" & pause & exit /b 1)
if not exist "gcs_gate.py" (echo 找不到 gcs_gate.py & pause & exit /b 1)
set "FAR=%~dp0..\MiniCPM-V\scripts\window_gcs_far.py"
if not exist "%FAR%" (echo 找不到 %FAR% & pause & exit /b 1)
if not exist "%KIT%\inspection.py" (echo 找不到 %KIT%\inspection.py & pause & exit /b 1)
if not exist "%KIT%\yolo26_dsE1280.pt" (echo 找不到 %KIT%\yolo26_dsE1280.pt & pause & exit /b 1)

rem 新宿主默认 corner_refit=selected 并对插件子进程设 GLASS_LSD_REFIT=0；
rem 这里显式对齐，避免 e51caf38 默认全图扩框在搜索阶段选成邻格。
set "GLASS_ENGINE=torch"
set "GLASS_OVERLAP=1"
set "GLASS_WEIGHT=%KIT%\yolo26_dsE1280.pt"
set "GLASS_LSD_REFIT=0"
set "PYTHONPATH=%CD%"
set "PYTHONIOENCODING=utf-8"

echo 窗户 GCS：会弹 B 窗口「Window inspection - LIVE」= 文豪近端框/鼠标点选；网页 8080 = 旧远距框
echo 插件：%KIT%\inspection.py
echo 仓库：%CD%  隧道：localhost:5568 / 8080
echo 远距快照：http://127.0.0.1:8091/snapshot.jpg（旧 fly_console I/U/O 用）
"%PY%" -u "%FAR%" --plugin "%KIT%\inspection.py"
if errorlevel 1 (
  echo.
  echo GCS 退出，错误码 %errorlevel%。检查上面报错、隧道 8080/5568 和飞机 tmux uav。
  pause
)
