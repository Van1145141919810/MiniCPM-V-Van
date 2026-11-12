@echo off
rem start_vlm.bat —— 起 VLM 第二意见桥（只打印建议）
cd /d "%~dp0"
"C:\miniforge3\envs\mcpv\python.exe" -u scripts\vlm_bridge.py
