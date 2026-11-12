@echo off
chcp 936 >nul
cd /d "%~dp0"
title MiniCPM-V 模型演示

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

set "IMGS=eval\crops\win08_w1.jpg eval\crops\win05_w1.jpg eval\crops\test3_w2.jpg eval\crops\test2_w2.jpg eval\crops\test1_w2.jpg"
if not "%~1"=="" set "IMGS=%~1"
if not "%~2"=="" set "IMGS=%IMGS% %~2"
if not "%~3"=="" set "IMGS=%IMGS% %~3"
if not "%~4"=="" set "IMGS=%IMGS% %~4"
if not "%~5"=="" set "IMGS=%IMGS% %~5"

echo.
echo ============================================================
echo   MiniCPM-V 模型演示（5 张图 x 4 个问题）
echo   问题：整体描述 / 是不是窗户 / 开还是关 / 有没有反光
echo ============================================================
echo.
echo   待演示图片：
echo     %IMGS%
echo.
echo   提示：可以把 1~5 张图片拖到本文件图标上，演示自己的图
echo ============================================================
echo.
echo   首次运行需加载模型（约 5 秒），之后每张约 1 秒。
echo.

"%PY%" scripts\demo_inspect.py %IMGS% --open

echo.
echo 结果图已保存到 eval\demo_out\ 目录。
echo 若运行失败，请先确认 Ollama 已启动（命令行执行 ollama serve）。
echo.
pause