# -*- coding: utf-8 -*-
"""_test_console_loop.py —— 端到端跑 fly_console.run_yolo_loop()，覆盖所有按键分支。

不连飞机：live=False / moving=False（dry-run），离线素材取 v1 视频的帧。
用"定时按键"模拟人手：每 (秒, 键) 到点就喂一个。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]      # …/MiniCPM-V
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fly_console as FC          # noqa: E402
from mcpv.yolo_finder import YoloFinder   # noqa: E402


class TimedKeys(object):
    """按 (t, key) 定时返回按键；其余时间返回 None。"""

    def __init__(self, script):
        self.t0 = time.time()
        self.script = list(script)
        self.log = []

    def get(self):
        el = time.time() - self.t0
        if self.script and el >= self.script[0][0]:
            t, k = self.script.pop(0)
            self.log.append((round(el, 2), k))
            return k
        return None


class FakeFlight(object):
    def __init__(self):
        self.stage = "manual"
        self.manual_ok = True
        self.sent = []

    def send(self, ch):
        self.sent.append(ch)

    def burst(self, key, seconds, hz=20, keypoll=None):
        self.sent.append(("burst", key, seconds))
        return "done", None

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="v1")
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--start", type=float, default=0.45)
    a = ap.parse_args()
    video = FC.__dict__.get("_VIDEOS", {}).get(a.video) if False else None
    vids = {
        "v1": r"D:\Desktop\MiniCPM-V-第一阶段评测汇报\演示录像_红点跟踪到交接.mp4",
        "v2": r"D:\Van Dark Simple\Documents\xwechat_files\wxid_ovki3jnjh0cp22_ab45"
              r"\msg\video\2026-12\0e50d472654b29ad67386d2e159340b3.mp4",
    }
    video = vids.get(a.video, a.video)

    frames, fps = FC._yolo_offline_frames(video, start=a.start, step=a.step)
    print("离线帧数:", len(frames))
    yf = YoloFinder()
    args = SimpleNamespace(yolo_conf=0.20, merge_gap=0.15, no_merge=False,
                           yolo_weights=None, offline_video=video,
                           offline_step=a.step)
    # 覆盖：数字(过期/有效/越界)、J、U、O、N/P、透传、Esc
    script = [
        (0.2, "9"),      # 没有候选时按数字 → 应透传(离线不发)不崩
        (0.5, "i"),      # 检测
        (2.0, "9"),      # 越界编号
        (2.3, "1"),      # 选中
        (2.6, "u"),      # dry-run 前进
        (2.9, "j"),      # 切换合并（重新检测）
        (5.2, "1"),      # 重新选
        (5.5, "o"),      # 自动接近（dry-run，逐帧推进）
        (12.0, "w"),     # 透传键
        (12.3, "t"),     # 透传键（跟踪红点）
        (12.6, "n"),     # 离线换帧
        (12.9, "p"),
        (13.2, "\x1b"),  # 退出
    ]
    keys = TimedKeys(script)
    flight = FakeFlight()
    t0 = time.time()
    try:
        FC.run_yolo_loop(args, False, False, flight, keys, yf, frames, fps)
    finally:
        yf.close()
    print("\n=== 结果 ===")
    print("耗时 %.1f s；喂进去的键：%s" % (time.time() - t0, keys.log))
    print("出站（dry-run 应为空）：%s" % (flight.sent[:10],))


if __name__ == "__main__":
    main()
