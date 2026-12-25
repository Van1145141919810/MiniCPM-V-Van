# -*- coding: utf-8 -*-
"""glass_sequence_test.py —— 连续帧自测（①）：拿 90 对静态图做「缩放接近」序列，
逐帧喂 inspection.observe，看跨帧 track_id 稳定、有效更新率、时长、空帧/串号。

做法：对每张 960×540 原图，取中心裁剪 [1.0, .95, .90, ... .55] → resize 回 960×540，
模拟相机逐渐靠近（窗变大）。序列是合成的、静止光；不是真实飞行视频 → 只测插件自身的连续性逻辑。
运行： venv_yolo\\Scripts\\python.exe eval\\wlab\\glass_sequence_test.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import cv2

WLAB = Path(__file__).resolve().parent
ROOT = WLAB / "data" / "glass_daylight" / "extracted"
INSPECT = WLAB.parents[1] / "glass_window" / "inspection.py"
OUT = WLAB / "out"

SRCS = ["balcony/soft-50", "small/soft-50", "open/soft-50", "grid/soft-50",
        "corner/soft-50", "lobby/soft-50"]
SCALES = [1.0, .95, .90, .85, .80, .75, .70, .65, .60, .55]


def load_plugin():
    spec = importlib.util.spec_from_file_location("_inspection_provider", str(INSPECT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def poly_iou(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    inter = cv2.intersectConvexConvex(a, b)[0]
    if inter <= 0:
        return 0.0
    ua = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / ua) if ua > 0 else 0.0


def zoom(img, s):
    h, w = img.shape[:2]
    cw, ch = int(round(w * s)), int(round(h * s))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop = img[y0:y0 + ch, x0:x0 + cw]
    return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)


def main():
    mod = load_plugin()
    all_rows = []
    con_switch = 0; con_links = 0; total_frames = 0; empty = 0; times = []
    for src in SRCS:
        mod.start(dict(v=1, task_id="seq", attempt_id="a"))
        img = cv2.imdecode(np.fromfile(str(ROOT / (src + "-left.png")), dtype=np.uint8), cv2.IMREAD_COLOR)
        prev = None
        seq_ids = []
        for i, s in enumerate(SCALES):
            fr = zoom(img, s)
            meta = dict(v=1, task_id="seq", attempt_id="a", calib_id="c1", seq=i + 1,
                        t_cap=100.0 + i * 0.1, size=[960, 540], view="left_rect", four_corners=True)
            t0 = time.perf_counter()
            items = mod.observe(fr, meta)
            dt = (time.perf_counter() - t0) * 1000
            times.append(dt); total_frames += 1
            if not items:
                empty += 1
            # 与上一帧的同一目标：polygon IoU 最大者 ≥0.4 视为同一个窗
            links = 0; switches = 0
            if prev is not None:
                for it in items:
                    best = None
                    for jt in prev:
                        v = poly_iou(it["polygon"], jt["polygon"])
                        if best is None or v > best[0]:
                            best = (v, jt["track_id"])
                    if best is not None and best[0] >= 0.4:
                        links += 1
                        if best[1] != it["track_id"]:
                            switches += 1
                        else:
                            con_switch += 0
                con_links += links; con_switch += switches
            prev = items
            seq_ids.append((round(s, 2), len(items), sorted({it["track_id"] for it in items})))
        all_rows.append(dict(src=src, frames=seq_ids))
        print("%-16s frames=%s" % (src, " ".join("%d" % r[1] for r in seq_ids)))
        print("   ids frame-by-frame:")
        for s, n, ids in seq_ids:
            print("     scale %.2f  n=%d  ids=%s" % (s, n, ",".join(ids)))

    t = np.array(times)
    print("\n== summary ==")
    print("frames %d, empty-frame %d; observe ms: median %.1f p95 %.1f max %.1f (first-frame cold %.0f)" % (
        total_frames, empty, np.median(t[1:]), np.percentile(t[1:], 95), t[1:].max(), t[0]))
    print("consecutive same-target links (poly IoU>=0.4): %d, of which track_id switched: %d" % (con_links, con_switch))
    (OUT / "glass_sequence_test.json").write_text(json.dumps(dict(rows=all_rows, times_ms=[round(float(x), 1) for x in t],
                                                                  links=con_links, switches=con_switch), ensure_ascii=False), encoding="utf-8")
    print("saved:", OUT / "glass_sequence_test.json")


if __name__ == "__main__":
    main()
