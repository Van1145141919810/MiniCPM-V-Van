# -*- coding: utf-8 -*-
"""_test_antidrift.py —— 验证"防漂移"：v1 摇镜头时能提前停，v2 直线接近能到交接距离。

模拟连飞机：grab_frame 每调用一次推进一帧（按视频顺序），Flight 用假的。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fly_console as FC                      # noqa: E402
from mcpv.yolo_finder import YoloFinder       # noqa: E402

VIDS = {
    "v1": r"D:\Desktop\MiniCPM-V-第一阶段评测汇报\演示录像_红点跟踪到交接.mp4",
    "v2": r"D:\Van Dark Simple\Documents\xwechat_files\wxid_ovki3jnjh0cp22_ab45"
          r"\msg\video\2026-12\0e50d472654b29ad67386d2e159340b3.mp4",
}


class TimedKeys(object):
    def __init__(self, script):
        self.t0 = time.time()
        self.script = list(script)

    def get(self):
        el = time.time() - self.t0
        if self.script and el >= self.script[0][0]:
            return self.script.pop(0)[1]
        return None


class FakeFlight(object):
    stage = "manual"
    manual_ok = True

    def __init__(self):
        self.sent = []

    def send(self, ch):
        self.sent.append(ch)

    def burst(self, *a, **k):
        return "done", None

    def close(self):
        pass


def run(tag, video, start, step, end_frac, script, max_s=45):
    frames, fps = FC._yolo_offline_frames(video, start=start, step=step)
    yf = YoloFinder()
    args = SimpleNamespace(yolo_conf=0.20, merge_gap=0.15, no_merge=False,
                           yolo_weights=None, offline_video=None, offline_step=step)
    cursor = {"i": 0}

    def fake_grab(live, of, idx):
        k, f = frames[cursor["i"] % len(frames)]
        cursor["i"] += 1
        return f["clean"], "帧%d" % k
    FC.grab_frame = fake_grab
    print("\n========== %s（%d 帧素材）==========" % (tag, len(frames)))
    t0 = time.time()
    FC.run_yolo_loop(args, True, True, FakeFlight(), TimedKeys(script), yf, frames, fps)
    print("—— %s 用时 %.1f s" % (tag, time.time() - t0))
    yf.close()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("v1", "both"):
        run("v1 摇镜头（合并组）", VIDS["v1"], 0.45, 1, 1.0,
            [(0.2, "i"), (1.5, "1"), (2.0, "o"), (40.0, "\x1b")])
    if which in ("v2", "both"):
        run("v2 直线接近（合并组）", VIDS["v2"], 0.70, 1, 1.0,
            [(0.2, "i"), (1.5, "1"), (2.0, "o"), (40.0, "\x1b")])
