# -*- coding: utf-8 -*-
"""eval_tracker_v2.py —— 在真实接近视频上比较"基线跟踪 vs 业界组合(KF+ByteTrack两段关联)"。

视频：v2（直线走向楼，最后 2 秒特写本来会丢）
做法：从帧 F0 用检测结果锁定目标，然后逐帧：
    - 检测一遍（conf=0.05，拿到高分框 + 低分框）
    - 两个跟踪器分别吃同一批框（基线只吃高分框；Adv 吃高分+低分）
    - 记录每一步的框宽（单窗宽）、来源、丢失情况
输出：
    - 各自"撑到第几帧""到过多宽""低分框救回来几次""丢在哪"
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from mcpv.yolo_finder import YoloFinder, CandidateList, TargetTracker   # noqa: E402
from mcpv.tracker_adv import AdvTracker                                  # noqa: E402

VID = (r"D:\Van Dark Simple\Documents\xwechat_files\wxid_ovki3jnjh0cp22_ab45"
       r"\msg\video\2026-12\0e50d472654b29ad67386d2e159340b3.mp4")
F0, F1 = 660, 1063
STOP_PX = 168


def main():
    yf = YoloFinder()
    cap = cv2.VideoCapture(VID)
    cap.set(cv2.CAP_PROP_POS_FRAMES, F0)
    ok, first = cap.read()
    if not ok:
        raise SystemExit("读不到首帧")
    r = yf.detect(first, conf=0.05, merge=True)
    cl = CandidateList(r, merge=True, topk=9)
    c = cl.cands[0]
    print("锁定 #1：单窗宽 %.0f px，估距 %.1f m（候选 %d 个）"
          % (c.window_width_px(), c.window_width_px() and 1566.1488 * 1.5 / c.window_width_px(),
             len(cl.cands)))

    base = TargetTracker(c.box, c.member_widths)
    adv = AdvTracker(c.box, win_ratio=(c.window_width_px() / max(1.0, c.box[2] - c.box[0])))

    rows = []
    for i in range(F0 + 1, F1 + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        r = yf.detect(f, conf=0.05, merge=True)
        high = [b for b in r["boxes"] if b[4] >= 0.20]
        low = [b for b in r["boxes"] if 0.05 <= b[4] < 0.20]
        b_ok = base.update(high)
        a_ok, a_src = adv.update(high, low)
        rows.append((i, base.window_width_px(), b_ok, base.lost,
                     adv.window_width_px(), a_ok, a_src, adv.lost))
        if base.lost and adv.lost:
            break

    def summarize(name, idx_w, idx_ok, idx_lost):
        w0 = rows[0][idx_w]
        wmax = max(r[idx_w] for r in rows)
        last_ok = None
        for k, r in enumerate(rows):
            if r[idx_ok]:
                last_ok = r[0]
        lost_at = next((r[0] for r in rows if r[idx_lost]), None)
        # 连续丢帧最长
        gap = mx = 0
        for r in rows:
            if r[idx_ok]:
                gap = 0
            else:
                gap += 1
                mx = max(mx, gap)
        print("%-6s 帧数%3d  首宽%5.0f → 最大%5.0f px  最近有效帧%s  判丢帧%s  最长连续丢帧 %d"
              % (name, len(rows), w0, wmax, last_ok, lost_at, mx))
        return wmax, last_ok, lost_at, mx

    print("\n=== 结果（v2 帧 %d~%d）===" % (F0, F1))
    summarize("基线", 1, 2, 3)
    summarize("AdvKF", 4, 5, 7)
    low_updates = sum(1 for r in rows if r[6] == "low")
    coast = sum(1 for r in rows if r[6] == "coast")
    print("AdvKF：低分框更新 %d 次；预测保持 %d 帧；最后单窗宽 %.0f px（估距 %.1f m）"
          % (low_updates, coast, adv.window_width_px(),
             1566.1488 * 1.5 / max(1.0, adv.window_width_px())))
    print("基线最后单窗宽 %.0f px（估距 %.1f m）"
          % (base.window_width_px(), 1566.1488 * 1.5 / max(1.0, base.window_width_px())))
    # 打印关键帧轨迹
    print("\n帧  基线宽  基线丢 | Adv宽  Adv来源 Adv丢")
    for r in rows[::20]:
        print("%4d %7.0f %6s | %6.0f %7s %5s" % (r[0], r[1], r[3], r[4], r[6], r[7]))
    yf.close(); cap.release()


if __name__ == "__main__":
    main()
