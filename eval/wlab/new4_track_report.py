# -*- coding: utf-8 -*-
"""new4_track_report.py —— 在用户新拍的"靠近窗户"视频上验证当前权重 + 跟踪方法。

流程（每段视频）：
    第 1 遍（稀疏）：每 15 帧检测一次，把"像窗的组(40~320 px)"按 中心距/尺度 连成链，
                     选**最长且宽度在增长**的那条链 = "无人机正在接近的那扇窗"（模拟操作员选目标）
    第 2 遍（逐帧）：从该链第一帧锁定，用 AdvTracker（Kalman + ByteTrack 两段关联）跟踪，
                     渲染带框 + 中文 HUD 的 mp4，并统计

输出：
    eval/wlab/out/new4/new4_1.mp4 … new4_4.mp4
    eval/wlab/out/new4/new4_stats.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "eval" / "wlab"))

from mcpv.yolo_finder import YoloFinder, F_PX, WIN_M          # noqa: E402
from mcpv.tracker_adv import AdvTracker                        # noqa: E402
from advice_overlay import _put_cn                             # noqa: E402

OUT = ROOT / "eval" / "wlab" / "out" / "new4"
VIDEOS = [
    r"D:\Van Dark Simple\Documents\xwechat_files\wxid_ovki3jnjh0cp22_ab45\msg\video\2026-12\51bedc8b27ba24c4e962ffaec82f83ab.mp4",
    r"D:\Van Dark Simple\Documents\xwechat_files\wxid_ovki3jnjh0cp22_ab45\msg\video\2026-12\3c4e2601ac1aed508919b26fb0840136.mp4",
    r"D:\Van Dark Simple\Documents\xwechat_files\wxid_ovki3jnjh0cp22_ab45\msg\video\2026-12\05432044749a52b9823e10040635a22c.mp4",
    r"D:\Van Dark Simple\Documents\xwechat_files\wxid_ovki3jnjh0cp22_ab45\msg\video\2026-12\dfdb6a542e4da8dd08cbcf569a642fce.mp4",
]
STOP_PX = 168          # ≈14 m 交接阈值（f=1566、窗 1.5 m）
RELOCK_GAP = 10 ** 9   # ★关闭自动重锁：真实流程是操作员按数字锁定，跟踪器不能自己换目标
PRED_FREEZE = 8        # 连续预测超过这么多帧 → 冻结框（不再外推），提示"跟丢，请按 I 重选"
W_MIN, W_MAX = 40, 320


def _center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def scan_target(path, yf, stride=15):
    """选目标：模拟"操作员盯着画面中央那扇窗"。

    规则：在 12%~35% 时间段内，找**单扇窗**（成员≤2）、宽 50~170 px、分数≥0.30、
    离画面中心最近的那个组；锁定它的第一帧。
    返回 (lock_frame, box4, member_widths, 备注)
    """
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    best = None
    for i in range(int(n * 0.12), int(n * 0.35), stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        r = yf.detect(f, conf=0.20, merge=True)
        for g in (r.get("groups") or []):
            w = g[2] - g[0]
            if not (50 <= w <= 170) or g[5] < 0.30:
                continue
            if len(g[4]) > 2:            # 只要单扇窗，不要整樘门
                continue
            cx = (g[0] + g[2]) / 2.0
            cen = abs(cx - W / 2.0) / (W / 2.0)        # 0=正中
            score = float(g[5]) - 0.6 * cen
            if best is None or score > best[0]:
                mw = [r["boxes"][k][2] - r["boxes"][k][0] for k in g[4] if k < len(r["boxes"])]
                best = (score, i, g[:4], mw, w, cen)
        if best is not None and i - best[1] > int(n * 0.10):
            break
    cap.release()
    if best is None:
        return None
    _, i0, box, mw, w, cen = best
    return i0, box, mw, "单窗 %.0fpx 偏心 %.2f" % (w, cen)

def draw_hud(img, lines, bar_lines):
    H, W = img.shape[:2]
    size = max(15, int(H * 0.021))
    lh = int(size * 1.45)
    pad = 10
    bh = lh * len(lines) + pad
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (int(W * 0.72), bh), (20, 20, 20), -1)
    img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
    items = [(txt, (pad, pad // 2 + k * lh), size, col) for k, (txt, col) in enumerate(lines)]
    img = _put_cn(img, items)
    by = H - lh - 8
    ov = img.copy()
    cv2.rectangle(ov, (0, by - 6), (W, H), (10, 10, 10), -1)
    img = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
    img = _put_cn(img, [(txt, (pad, by), size, col) for txt, col in bar_lines])
    return img


def process(idx, path, yf, lock_frame=None, lock_xy=None):
    if lock_frame is not None and lock_xy is not None:
        # 手动指定目标：在 lock_frame 帧上，选"离 (x,y) 归一化点最近"的那个窗组
        c0 = cv2.VideoCapture(path)
        c0.set(cv2.CAP_PROP_POS_FRAMES, int(lock_frame))
        ok0, f0 = c0.read()
        c0.release()
        if ok0:
            r0 = yf.detect(f0, conf=0.20, merge=True)
            H0, W0 = f0.shape[:2]
            tx, ty = lock_xy[0] * W0, lock_xy[1] * H0
            best, bd = None, 1e18
            for g in (r0.get("groups") or []):
                if g[5] < 0.20:
                    continue
                cx, cy = (g[0] + g[2]) / 2.0, (g[1] + g[3]) / 2.0
                d = math.hypot(cx - tx, cy - ty)
                if d < bd:
                    best, bd = g, d
            if best is not None:
                mw = [r0["boxes"][k][2] - r0["boxes"][k][0]
                      for k in best[4] if k < len(r0["boxes"])]
                lock = (int(lock_frame), best[:4], mw,
                        "手动指定第%d帧 宽%.0f (偏心点 %.2f,%.2f)" %
                        (lock_frame, best[2] - best[0], lock_xy[0], lock_xy[1]))
            else:
                lock = scan_target(path, yf)
        else:
            lock = scan_target(path, yf)
    else:
        lock = scan_target(path, yf)
    if lock is None:
        print("[#%d] 没找到可锁定的窗组" % idx, flush=True)
        return None
    lock_i, lock_box, lock_mw, lock_note = lock
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = OUT / ("new4_%d.mp4" % idx)
    scale = 0.75
    OW, OH = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (OW, OH))

    gw = max(1.0, lock_box[2] - lock_box[0])
    wr = (float(np.median(lock_mw)) / gw) if lock_mw else 1.0
    tr = None
    last_good_box = None
    det_hi = det_lo = det_none = 0
    ok_frames = coast_frames = 0
    gap = max_gap = 0
    stop_frame = None
    w_hist = []
    ms_list = []
    lost_events = 0
    relocks = 0
    was_lost = False
    t0 = time.time()
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        r = yf.detect(frame, conf=0.05, merge=True)
        ms_list.append(r["ms"])
        high = [b for b in r["boxes"] if b[4] >= 0.20]
        low = [b for b in r["boxes"] if 0.05 <= b[4] < 0.20]
        if high:
            det_hi += 1
        elif low:
            det_lo += 1
        else:
            det_none += 1
        hi_groups = [g for g in (r.get("groups") or []) if g[5] >= 0.20]

        state = "等待锁定"
        if i == lock_i:
            tr = AdvTracker(lock_box, win_ratio=wr)
            state = "锁定"
        if tr is not None:
            okk, src = tr.update(high, low)
            if okk:
                ok_frames += 1
                gap = 0
                last_good_box = np.array(tr.box)
                w_hist.append(tr.window_width_px())
                state = "高分更新" if src == "high" else "低分关联"
            else:
                coast_frames += 1
                gap += 1
                max_gap = max(max_gap, gap)
                state = "预测中(%d帧)" % gap
            if tr.lost and not was_lost:
                lost_events += 1
            was_lost = tr.lost
            if tr.lost and gap >= RELOCK_GAP:
                # 重锁：找离预测框最近、尺寸相近的高分框（等效操作员再按一次 I 选目标）
                pb = tr.box
                pc = _center(pb)
                pw = max(1.0, pb[2] - pb[0])
                best, bestd = None, 1e18
                for b in high:
                    bw = b[2] - b[0]
                    if bw < 40 or bw > 500 or max(bw / pw, pw / bw) > 2.5:
                        continue
                    d = math.hypot(_center(b)[0] - pc[0], _center(b)[1] - pc[1])
                    if d > 1.2 * max(pw, bw):
                        continue
                    if d < bestd:
                        best, bestd = b, d
                if best is not None:
                    tr = AdvTracker(best[:4], win_ratio=1.0)
                    relocks += 1
                    gap = 0
                    was_lost = False
                    w_hist.append(tr.window_width_px())
            if stop_frame is None and tr.window_width_px() >= STOP_PX:
                stop_frame = i
        vis = frame.copy()
        for g in hi_groups:
            x1, y1, x2, y2 = [int(v) for v in g[:4]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 1)
        if tr is not None:
            # 连续预测超过 PRED_FREEZE 帧 → 冻结在最后可信框（不再往外飘）
            frozen = (not okk) and gap > PRED_FREEZE and last_good_box is not None
            dbox = last_good_box if frozen else tr.box
            x1, y1, x2, y2 = [int(v) for v in dbox]
            if frozen or tr.lost:
                col = (0, 0, 255)
            elif okk:
                col = (0, 255, 0)
            else:
                col = (0, 200, 255)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3)
            label = ("跟丢(冻结)" if frozen else
                     "%dpx ~%.1fm" % (tr.window_width_px(), tr.dist_m()))
            cv2.putText(vis, label,
                        (max(2, x1), max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.66, col, 2,
                        cv2.LINE_AA)
        total_s = max(1e-6, time.time() - t0)
        lines = [
            ("YOLO26-dsE1280 · 合并=开 · Kalman+ByteTrack 跟踪", (255, 255, 255)),
            ("帧 %d/%d   高分组 %d   推理 %.0f ms   处理 %.0f fps"
             % (i + 1, n, len(hi_groups), r["ms"], (i + 1) / total_s), (200, 220, 255)),
            ("目标 %s   状态 %s" % ("--" if tr is None else ("%d px ≈ %.1f m" % (
                tr.window_width_px(), tr.dist_m())), state),
             (120, 255, 120) if tr is not None else (200, 200, 200)),
        ]
        if tr is None:
            bar = [("等待锁定目标（第 %d 帧锁定）" % lock_i, (200, 200, 200))]
        elif frozen:
            bar = [("★ 跟丢：框已冻结（不再外推），请按 I 重新选目标", (60, 60, 255))]
        elif not okk and tr.lost:
            bar = [("★ 跟丢中（第 %d 帧起，已在靠预测：%d 帧）" % (i - gap + 1, gap),
                    (60, 60, 255))]
        elif not okk:
            bar = [("预测中（连续 %d 帧没检到，Kalman 维持）" % gap, (0, 190, 255))]
        elif stop_frame is not None:
            bar = [("★ 已到交接距离：目标 %d px ≥ %d px ≈ 14 m → 可以按 T 交红点"
                    % (int(tr.window_width_px()), STOP_PX), (60, 255, 60))]
        else:
            bar = [("接近中：目标 %d px，距交接还差 %d px（%s）"
                    % (int(tr.window_width_px()), max(0, STOP_PX - int(tr.window_width_px())),
                       state), (60, 255, 255))]
        vis = draw_hud(vis, lines, bar)
        vw.write(cv2.resize(vis, (OW, OH)))
    cap.release()
    vw.release()
    tracked = ok_frames + coast_frames
    stat = {
        "video": os.path.basename(path), "frames": n, "fps": fps, "size": [W, H],
        "lock_frame": lock_i, "lock_wpx": round(lock_box[2] - lock_box[0], 1),
        "lock_note": lock_note,
        "det_high_pct": round(100.0 * det_hi / max(1, n), 1),
        "det_low_only_pct": round(100.0 * det_lo / max(1, n), 1),
        "det_none_pct": round(100.0 * det_none / max(1, n), 1),
        "track_ok_frames": ok_frames, "coast_frames": coast_frames,
        "uptime_pct": round(100.0 * ok_frames / max(1, n - lock_i), 1),
        "max_gap": max_gap, "lost_events": lost_events, "relocks": relocks,
        "reached_stop_frame": stop_frame,
        "w_max": round(max(w_hist), 1) if w_hist else None,
        "ms_median": round(float(np.median(ms_list)), 1) if ms_list else None,
        "out": str(out_path), "elapsed_s": round(time.time() - t0, 1),
    }
    print("[#%d] %s 帧%d 检测hi%.0f%% 锁第%d帧(%.0fpx,%s) 跟踪 %d 帧(%.0f%%) "
          "断帧最长%d 丢事件%d 重锁%d 到阈值=%s 用时%.0fs" % (
              idx, stat["video"], n, stat["det_high_pct"], lock_i, stat["lock_wpx"],
              lock_note, ok_frames, stat["uptime_pct"], max_gap, lost_events, relocks,
              stop_frame, stat["elapsed_s"]), flush=True)
    return stat


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, default=0, help="只处理第 N 段（0=全部）")
    ap.add_argument("--lock-frame", type=int, default=None,
                    help="手动指定锁定帧（配合 --lock-xy）")
    ap.add_argument("--lock-xy", default=None,
                    help="锁定点（归一化 x,y，例如 0.55,0.62）——选离它最近的窗组")
    a = ap.parse_args()
    lxy = (tuple(float(v) for v in a.lock_xy.split(",")) if a.lock_xy else None)
    OUT.mkdir(parents=True, exist_ok=True)
    print("连接 YOLO 服务…", flush=True)
    yf = YoloFinder()
    stats = []
    for i, p in enumerate(VIDEOS, 1):
        if a.only and i != a.only:
            continue
        lf = a.lock_frame if (a.lock_frame is not None and lxy is not None) else None
        s = process(i, p, yf, lock_frame=lf, lock_xy=lxy)
        if s:
            stats.append(s)
    yf.close()
    name = "new4_stats.json" if not a.only else ("new4_stats_%d.json" % a.only)
    (OUT / name).write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("完成 → %s" % (OUT / name))


if __name__ == "__main__":
    main()
