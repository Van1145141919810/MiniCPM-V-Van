@echo off
rem start_gcs.bat —— 起笔记本地面检测（gcs_gate）。参数 1 = 模式(1=SIM 2=REAL)
cd /d "%~dp0..\_ref\s14" || (echo 找不到 _ref\s14 & exit /b 1)
set "PYTHONIOENCODING=gbk:replace"
if "%~1"=="" (set GMODE=1) else (set GMODE=%~1)
if not exist gcs_gate.py (echo 找不到 gcs_gate.py & exit /b 1)
rem 锁定叠加层路径: gcs_gate 的查找顺序里 CPMV_ADV_DIR 排第一,
rem 避免以后 _ref\s14 同步出仓库里那份旧版 advice_overlay.py 顶掉新版.
set "CPMV_ADV_DIR=%~dp0scripts"
"C:\miniforge3\envs\mcpv\python.exe" -u gcs_gate.py --drone 192.168.2.20 --mode %GMODE% --target reddot --headless --scale 1.0 --preview-width 1920 --advice > "%TEMP%\gcs_gate.log" 2>&1
