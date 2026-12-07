# -*- coding: utf-8 -*-
"""_test_console_live_sim.py —— 模拟"连飞机"路径（不真的连）覆盖 live=True 分支。

做法：把 fly_console.grab_frame 换成"从离线帧取图"，Flight 用假的（记录所有注入），
moving=True / manual_ok=True → 会走 burst('w') / flight.send 这些真机分支。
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

import fly_console as FC                     # noqa: E402
from mcpv.yolo_finder import YoloFinder      # noqa: E402

VIDS = {
    "v1": r"D:\Desktop\MiniCPM-V-第一阶段评测汇报\演示录像_红点跟踪到交接.mp4",
    "v2": r"D:\Van Dark Simple\Documents\xwechat_files\wxid_ovki3jnjh0cp22_ab45"
          r"\msg\video\2026-12\0e50d472654b29ad67386d2e159340b3.mp4",
}


class TimedKeys(object):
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
    def __init__(self, manual_ok=True):
        self.stage = "manual"
        self.manual_ok = manual_ok
        self.sent = []

    def send(self, ch):
        self.sent.append(ch)

    def burst(self, key, seconds, hz=20, keypoll=None):
        self.sent.append("burst:%s:%.2f" % (key, seconds))
        # 模拟"注入期间按了 X" —— 验证中断/转发分支
        return "key", "x"

    def close(self):
        pass


def main():
    vid = VIDS[sys.argv[1] if len(sys.argv) > 1 else "v1"]
    frames, fps = FC._yolo_offline_frames(vid, start=0.6, step=2)
    yf = YoloFinder()
    args = SimpleNamespace(yolo_conf=0.20, merge_gap=0.15, no_merge=False,
                           yolo_weights=None, offline_video=vid, offline_step=2)

    # 把取图换成离线帧（模拟 8091 快照）
    def fake_grab(live, offline_frames, idx):
        return frames[int(time.time() * 3) % len(frames)][1]["clean"], "fake8091"
    FC.grab_frame = fake_grab

    # live=True → 数字过期要透传；U 要 burst；O 要 send('w')
    script = [
        (0.2, "i"),       # 检测
        (1.5, "1"),       # 锁定
        (1.8, "u"),       # burst（会被 x 打断 → 转发 x）
        (2.2, "x"),       # 透传安全键
        (2.5, "o"),       # 自动接近（live：有看门狗）
        (9.0, "m"),       # 透传（返回）
        (9.3, "\x1b"),    # 退出
    ]
    keys = TimedKeys(script)
    flight = FakeFlight()
    try:
        FC.run_yolo_loop(args, True, True, flight, keys, yf, frames, fps)
    finally:
        yf.close()
    print("\n=== 结果 ===")
    print("喂键:", keys.log)
    print("注入记录:", flight.sent[:20])


if __name__ == "__main__":
    main()
