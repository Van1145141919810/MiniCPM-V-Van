@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem cpmv far-range click-to-fly: asks live or dryrun at startup
set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src
"%PY%" scripts\demo_fly.py
pause
