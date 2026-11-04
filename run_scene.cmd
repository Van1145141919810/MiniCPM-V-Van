@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem prefer the mcpv env; fall back to python on PATH
set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src
"%PY%" scripts\demo_scene.py
pause
