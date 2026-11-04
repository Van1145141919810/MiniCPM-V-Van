@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONPATH=%CD%\src
python scripts\demo_scene.py
if errorlevel 1 pause
pause
