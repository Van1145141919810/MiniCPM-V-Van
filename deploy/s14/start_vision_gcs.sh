#!/bin/bash
# start_vision_gcs.sh —— 机上桥用【地面检测】模式，上行全分辨率，回包发给笔记本
#   2026-11-12: 加 _tx_max_w:=3840 —— 默认 1920 是"并排图宽度"，等于每目只有 960，
#   远处 20cm 红点只剩 4 px，实测远处召回 79%；改成 3840 后每目 1920，
#   实测 0% 丢包 / 26Mbit/s / 9.4Hz，远处召回回到 99%。
S14=/home/visbot/program/UAV/src/uav_test/scripts/detect_track/s14
GCS="${1:-192.168.2.179}"
TXW="${2:-3840}"
set +u
source /opt/ros/noetic/setup.bash 2>/dev/null
source /home/visbot/ros_ws/devel/setup.bash 2>/dev/null
pkill -f vision_bridge.py 2>/dev/null
tmux kill-session -t vision 2>/dev/null
sleep 1
tmux new -d -s vision -c "$S14" "python3 run_vision.py gate_gcs --target reddot --gcs $GCS _tx_max_w:=$TXW > /tmp/vision_gcs.log 2>&1"
sleep 8
echo "--- 地面站 $GCS   上行宽度 $TXW ---"
grep -E '生效参数|上行 bind|下行 connect' /tmp/vision_gcs.log | head -3