@echo off
chcp 936 >nul
cd /d "%~dp0"
title 窗框标注工具

set "PY=C:\miniforge3\envs\mcpv\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONPATH=%CD%\src

echo ============================================================
echo   窗框标注工具
echo ============================================================
echo   拖鼠标左键 = 画框（把一扇窗整个框进去）
echo   右键       = 删掉鼠标下那个框
echo   a          = 载入机器预猜框（青色），再逐个删/补
echo   z = 撤销   c = 清空   s = 保存
echo   n = 下一张（自动保存）   p = 上一张   q = 退出
echo.
echo   口径：玻璃整个框进去；空调外机不框；墙面/门/楼梯不框；
echo         被树叶挡掉的窗仍然框。
echo ============================================================
echo.

"%PY%" eval\label_windows.py
echo.
echo 标注已存到 eval\labels_boxes\
pause