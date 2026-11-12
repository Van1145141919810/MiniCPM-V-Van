@echo off
chcp 936 >nul
cd /d "%~dp0"
title MiniCPM-V 场景描述

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

if "%~1"=="" (
  set "IMG=data\samples\win06.jpg"
  echo [提示] 未拖入图片，使用默认样例 data\samples\win06.jpg
  echo [提示] 可以把任意建筑照片拖到本文件图标上
) else (
  set "IMG=%~1"
)

echo.
echo ============================================================
echo   整图场景描述（文档要求的粒度）
echo   问四件事：几层楼 / 多少扇窗 / 开还是关 / 有没有遮挡
echo ============================================================
echo.

"%PY%" scripts\describe_scene.py "%IMG%"

echo.
echo 文字结果存在 eval\demo_out\ 下（同名 .txt）
echo.
pause