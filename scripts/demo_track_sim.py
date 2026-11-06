# -*- coding: utf-8 -*-
"""demo_track_sim.py —— 在笔记本上模拟"红点追踪"全流程（不用飞机）

═══════════════════════════════════════════════════════════════════
它模拟什么
───────────────────────────────────────────────────────────────────
用一张真实立面图当背景，**按物理公式**让红点从 50 m 逐渐"变大到 10 m"：

    d_px = f * 真实直径 / 距离        距离从 50 m 线性减到 10 m

再跑完整的 状态机 + 人机交互，看手感是否流畅：
    ACQUIRE  显示编号候选，等人确认
    TRACK    已锁定，等稳定
    APPROACH 自动接近，d_px 增长
    HANDOFF  d_px >= 30，交接

═══════════════════════════════════════════════════════════════════
怎么用
───────────────────────────────────────────────────────────────────
    python scripts/demo_track_sim.py                # 交互模式
    python scripts/demo_track_sim.py --auto          # 自动确认（演示/录制用）
    python scripts/demo_track_sim.py --record out.mp4   # 录成视频

按键（交互模式）：
    鼠标单击   选中候选（黄）
    回车       确认（进入 TRACK）
    W A S D    模拟手动接管（进入 MANUAL，接近暂停）
    T          恢复自动追踪（带三步自检）
    空格       软暂停 / 继续
    X 或 Esc   退出

═══════════════════════════════════════════════════════════════════
和真机的差别（必须知道）
───────────────────────────────────────────────────────────────────
  · 这里用"最近的红色块"做关联，真机应换 cv2.TrackerCSRT
  · 没有运动模糊、没有真实光照、没有帧丢包
  · 背景是静止贴图，真机画面会整体平移
  所以：**这个 demo 只能验证状态机与交互手感，不能验证检测鲁棒性。**
"""
import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mcpv.cv import imread_unicode                         # noqa: E402

# ── 参数（与 docs/07 保持一致）─────────────────────────────
F1920 = 1566.1
REAL_M = 0.20
D_START, D_END = 50.0, 10.0
APPROACH_S = 13.0            # 模拟接近耗时
WIN_W, WIN_H = 960, 540

D_DETECT = 5.0
D_LOCK = 9.0
D_HANDOFF = 30.0
SMOOTH_N = 5

COLORS = {
    "bg": (28, 28, 28),
    "text": (235, 235, 235),
    "state": (0, 220, 255),
    "cand": (60, 220, 255),
    "sel": (80, 240, 90),
    "warn": (60, 60, 240),
}


def text(img, s, xy, scale=0.7, color=(235, 235, 235), thick=2):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,
                cv2.LINE_AA)


def detect_reds(bgr, min_area=3):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 70, 40), (14, 255, 255)),
        cv2.inRange(hsv, (166, 70, 40), (180, 255, 255)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        a = int(st[i][4])
        if a < min_area:
            continue
        x, y, w, h = st[i][0], st[i][1], st[i][2], st[i][3]
        d = 2 * math.sqrt(a / math.pi)
        out.append({"cx": float(cen[i][0]), "cy": float(cen[i][1]),
                    "area": a, "d": d, "box": (int(x), int(y), int(w), int(h))})
    out.sort(key=lambda o: -o["d"])
    return out


def draw_dot_subpixel(frame, cx, cy, d_px, color=(30, 30, 205), S=4):
    """按精确直径画圆：4x 超采样再缩回，避免整数量化（半径只能取整数）。

    为什么必须这样：cv2.circle 的半径是整数，3.1px 和 5.0px 会画成同样大小，
    模拟里红点"该长大却不变大"，会误触尺寸自检。
    """
    r = max(0.5, d_px / 2.0)
    half = int(r) + 3
    size = 2 * half + 1
    x0, y0 = int(cx) - half, int(cy) - half
    H, W = frame.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + size > W or y0 + size > H:
        return frame
    big = np.zeros((size * S, size * S, 3), np.uint8)
    ccx, ccy = (cx - x0) * S, (cy - y0) * S
    cv2.circle(big, (int(round(ccx)), int(round(ccy))),
               int(round(r * S)), color, -1, lineType=cv2.LINE_AA)
    small = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    mask = small.any(axis=2)
    region = frame[y0:y0 + size, x0:x0 + size]
    region[mask] = small[mask]
    frame[y0:y0 + size, x0:x0 + size] = region
    return frame


def draw_corners(img, box, color, thick=2, pad=4):
    x, y, w, h = box
    x0, y0, x1, y1 = x - pad, y - pad, x + w + pad, y + h + pad
    L = max(6, int(min(w, h) * 0.35))
    for (ax, ay, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1),
                             (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (ax, ay), (ax + dx * L, ay), color, thick)
        cv2.line(img, (ax, ay), (ax, ay + dy * L), color, thick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true", help="自动确认（不用手点）")
    ap.add_argument("--record", default="", help="录成 mp4 的路径")
    ap.add_argument("--duration", type=float, default=0,
                    help="跑多久自动退出（0=手动）；用于录制")
    ap.add_argument("--debug", action="store_true", help="打印每帧诊断")
    ap.add_argument("--guard-stop", action="store_true",
                    help="疑似跟错时自动悬停（默认只警告+降速）")
    ap.add_argument("--pick", type=int, default=-1,
                    help="自动确认时选第几个候选（0=最大）；-1=用默认")
    ap.add_argument("--noise-dots", type=int, default=2,
                    help="额外画几个红色干扰候选")
    a = ap.parse_args()

    src = ROOT / "data" / "samples" / "win05.jpg"
    base = imread_unicode(src)
    if base is None:
        raise SystemExit(f"读不到 {src}")
    base = cv2.resize(base, (WIN_W, WIN_H), interpolation=cv2.INTER_AREA)
    base = (base.astype(np.float32) * 0.80).clip(0, 255).astype(np.uint8)

    f = F1920 * WIN_W / 1920.0          # 当前分辨率下的等效焦距
    # ★ 阈值必须随分辨率缩放：f 随宽度等比缩小，d_px 也等比缩小
    k = WIN_W / 1920.0
    D_HANDOFF_PX = D_HANDOFF * k
    D_LOCK_PX = D_LOCK * k
    D_DETECT_PX = D_DETECT * k
    print(f"窗口 {WIN_W}x{WIN_H}  等效焦距 {f:.0f}  "
          f"交接阈值 {D_HANDOFF_PX:.1f}px（=1920 宽下的 {D_HANDOFF:.0f}px）")

    # 干扰候选的位置（红砖/杂物），固定不动
    noise = [(int(WIN_W * 0.15), int(WIN_H * 0.78)),
             (int(WIN_W * 0.82), int(WIN_H * 0.20)),
             (int(WIN_W * 0.35), int(WIN_H * 0.12))][:a.noise_dots]

    state = "ACQUIRE"
    prog = [0.0]                 # 接近进度 0→1
    dt = 0.0
    t_prev = time.time()
    t0 = time.time()
    phase_t0 = t0
    confirmed = False
    selected = None            # 选中的候选 index
    holder = {"u": None, "v": None, "d": 0.0, "hist": []}
    speed_cap = [1.0]      # 1.0=全速，0.5=降速
    manual = False
    pause = False
    lost_s = 0.0
    stall = {"s": 0.0, "ref_d": None, "ref_t": 0.0, "cnt": 0, "d0": None}
    stall_armed = True
    approach_t0 = time.time()   # 进入 APPROACH 的时刻
    warn = ""                  # 屏幕警示文字
    log = []
    writer = None
    if a.record:
        writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                 25, (WIN_W, WIN_H))

    def enter(new, why=""):
        nonlocal state, phase_t0
        if new != state:
            log.append({"t": round(time.time() - t0, 2),
                        "from": state, "to": new, "why": why})
            print(f"  [{time.time()-t0:5.1f}s] {state:9s} → {new:9s}  {why}")
            state = new
            phase_t0 = time.time()

    print("模拟开始（按 X 退出）")
    cv2.namedWindow("track-sim", cv2.WINDOW_AUTOSIZE)
    last_box = None

    def on_mouse(e, x, y, flags, param):
        nonlocal selected, last_box
        # 只在 ACQUIRE/PAUSE 允许选目标，其他状态点击无效（防止误以为能换目标）
        if e == cv2.EVENT_LBUTTONDOWN and last_box and state in ("ACQUIRE", "PAUSE"):
            for i, c in enumerate(last_box):
                bx, by, bw, bh = c["box"]
                if bx - 8 <= x <= bx + bw + 8 and by - 8 <= y <= by + bh + 8:
                    selected = i
                    print(f"  选中候选 #{i+1}  d={c['d']:.1f}px")

    cv2.setMouseCallback("track-sim", on_mouse)

    def do_confirm():
        """确认目标：把**用户选中的那个候选**注入 holder。

        之前的 bug：按回车只切状态，holder 没赋值，
        于是 APPROACH 首帧按"离真值最近"重新初始化 → 无视用户选择。
        """
        nonlocal selected
        if selected is None or selected >= len(cands):
            return False
        c0 = cands[selected]
        holder["u"], holder["v"], holder["d"] = c0["cx"], c0["cy"], c0["d"]
        holder["hist"] = [(c0["cx"], c0["cy"], c0["d"])]
        stall["ref_d"], stall["ref_t"], stall["s"] = None, 0.0, 0.0
        print(f"  确认候选 #{selected+1}  d={c0['d']:.1f}px  "
              f"位置=({c0['cx']:.0f},{c0['cy']:.0f})")
        return True

    while True:
        now = time.time()
        if a.duration and (now - t0) > a.duration:
            print(f"  达到 --duration {a.duration}s，正常退出")
            break
        dt = now - t_prev
        t_prev = now
        el = now - t0

        # ── 1. 造图：按物理公式画红点 ──────────────────────
        # prog 只在 APPROACH 且非手动/暂停时推进，其他情况保持不变
        if state == "APPROACH" and not manual and not pause:
            prog[0] = min(1.0, prog[0] + dt / APPROACH_S)
        dist = D_START - (D_START - D_END) * prog[0]
        d_px = f * REAL_M / dist

        frame = base.copy()
        # 目标位置：随接近做轻微平移，模拟无人机在动
        tx = int(WIN_W * 0.62 + 18 * math.sin(el * 1.1))
        ty = int(WIN_H * 0.40 + 10 * math.cos(el * 1.7))
        draw_dot_subpixel(frame, tx, ty, d_px)
        for (nx, ny) in noise:
            cv2.circle(frame, (nx, ny), 1, (45, 45, 190), -1, lineType=cv2.LINE_AA)

        # ── 2. 检测 ────────────────────────────────────────
        cands = detect_reds(frame, 3)
        last_box = cands

        # ── 3. 状态机 ──────────────────────────────────────
        if state == "ACQUIRE":
            if (a.auto or a.pick >= 0) and el > 1.5 and cands and selected is None:
                selected = a.pick if 0 <= a.pick < len(cands) else 0
                print(f"  [自动点击] 候选 #{selected+1}")
            if (a.auto or a.pick >= 0) and el > 2.6 and cands and selected is not None \
                    and not confirmed:
                if do_confirm():
                    confirmed = True
                    enter("TRACK", "自动确认")
            elif selected is not None and cands:
                pass          # 等人按回车
        elif state == "TRACK":
            # 稳定 0.8 s 后进入 APPROACH
            if now - phase_t0 > 0.8:
                stall["d0"] = None
                approach_t0 = now
                enter("APPROACH", "跟踪稳定，开始接近")
        elif state == "APPROACH":
            # 跟踪：取离上一位置最近的候选
            if stall["d0"] is None and holder["d"] > 0:
                stall["d0"] = holder["d"]      # 记录起始尺寸
                approach_t0 = now
            if holder["u"] is None:
                # 正常不会走到这里（确认时已初始化）；保险起见取最近的红色块
                if cands:
                    c0 = cands[0]
                    holder["u"], holder["v"], holder["d"] = c0["cx"], c0["cy"], c0["d"]
            else:
                best, bd = None, 1e9
                for c in cands:
                    dd = abs(c["cx"] - holder["u"]) + abs(c["cy"] - holder["v"])
                    if dd < bd:
                        best, bd = c, dd
                if best and bd < 80:
                    holder["hist"].append((best["cx"], best["cy"], best["d"]))
                    holder["hist"] = holder["hist"][-SMOOTH_N:]
                    h = holder["hist"]
                    holder["u"] = sum(p[0] for p in h) / len(h)
                    holder["v"] = sum(p[1] for p in h) / len(h)
                    holder["d"] = sum(p[2] for p in h) / len(h)
                    lost_s = 0.0
                else:
                    lost_s += 1 / 30.0

            if not manual and not pause and holder["d"] >= D_HANDOFF_PX:
                enter("HANDOFF", f"d_px={holder['d']:.1f} ≥ {D_HANDOFF_PX:.1f}")
            if lost_s > 5.0:
                enter("PAUSE", "丢失超过 5 s")

            # 调试：每 0.5 秒打印一次
            if not hasattr(main, "_dbg_t"):
                main._dbg_t = 0.0
            if a.debug and now - main._dbg_t > 0.5:
                main._dbg_t = now
                print(f"    [dbg] t={el:4.1f} prog={prog[0]:.2f} dist={dist:5.1f} "
                      f"holder_d={holder['d']:5.1f} stall={stall['s']:4.1f} "
                      f"ref_d={stall['ref_d'] if stall['ref_d'] is None else round(stall['ref_d'],1)} "
                      f"ncand={len(cands)}")

            # ★ 尺寸增长自检：按**接近时长 + 相对增长**判定
            #   物理依据：已经往前飞了 ap_s 秒，红点必须明显变大；
            #   几乎没变说明锁的不是真目标。
            #   为什么不用"涨到 1.5 倍才启用"：锁错目标时永远涨不到，
            #   护栏就永远不启用 —— 等于自废武功。
            ap_s = now - approach_t0
            if not manual and not pause and stall["d0"] and ap_s > 8.0:
                ratio = holder["d"] / max(stall["d0"], 1e-6)
                if ratio < 1.30:
                    speed_cap[0] = 0.5
                    warn = (f"WARN: d_px only x{ratio:.2f} after {ap_s:.0f}s"
                            f" -- check lock (Esc=re-pick)")
                    if ap_s > 12.0 and a.guard_stop:
                        enter("PAUSE",
                              f"{ap_s:.0f}s 内只涨 x{ratio:.2f}，疑似跟错")
                        stall["d0"] = None
                else:
                    warn = ""
                    speed_cap[0] = 1.0

        # ── 4. 绘制 ────────────────────────────────────────
        vis = frame.copy()
        for i, c in enumerate(cands[:6]):
            col = COLORS["sel"] if (selected == i) else COLORS["cand"]
            draw_corners(vis, c["box"], col, 2)
            text(vis, f"{i+1}", (c["box"][0] - 2, c["box"][1] - 10), 0.6, col, 2)

        # 顶部状态条
        cv2.rectangle(vis, (0, 0), (WIN_W, 46), COLORS["bg"], -1)
        sc = {"ACQUIRE": (60, 220, 255), "TRACK": (80, 240, 90),
              "APPROACH": (80, 240, 90), "HANDOFF": (0, 140, 255),
              "PAUSE": (60, 60, 240), "MANUAL": (60, 60, 240)}.get(state,
                                                                  COLORS["text"])
        text(vis, f"STATE: {state}", (12, 32), 0.9, sc, 2)

        # 左侧信息
        dd = holder["d"] if holder["d"] else (cands[0]["d"] if cands else 0)
        est = f * REAL_M / dd if dd > 0 else 0
        if state == "ACQUIRE":
            est = D_START      # 尚未锁定，显示模拟的真实距离
        info = [
            f"d_px      {dd:6.1f}  (target {D_HANDOFF_PX:.1f})",
            f"dist_est  {est:6.1f} m",
            f"speed     {4.0*speed_cap[0] if state=='APPROACH' and not manual and not pause else 0:.1f} m/s",
            f"stall     {stall['s']:4.1f} s" + ("  << CHECK" if stall['s'] > 3 else "")
            + "",
            f"candidates {len(cands)}",
        ]
        cv2.rectangle(vis, (0, 54), (330, 54 + 26 * len(info) + 12),
                      COLORS["bg"], -1)
        for i, s in enumerate(info):
            text(vis, s, (12, 78 + i * 26), 0.62, COLORS["text"], 1)

        # 底部提示
        hint = ("click=cand  ENTER=confirm  WASD=manual  T=resume  "
                "SPACE=pause  X=quit")
        cv2.rectangle(vis, (0, WIN_H - 30), (WIN_W, WIN_H), COLORS["bg"], -1)
        text(vis, hint, (10, WIN_H - 9), 0.52, (170, 170, 170), 1)

        if state == "ACQUIRE" and selected is not None:
            text(vis, "PRESS ENTER TO CONFIRM", (12, 160), 0.7, COLORS["cand"], 2)
        if warn:
            cv2.rectangle(vis, (0, WIN_H - 64), (WIN_W, WIN_H - 30),
                          (0, 0, 120), -1)
            text(vis, warn, (10, WIN_H - 42), 0.6, (60, 220, 255), 2)

        cv2.imshow("track-sim", vis)
        if writer:
            writer.write(vis)

        # ── 5. 按键 ────────────────────────────────────────
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("x"), 27):
            break
        elif k in (13, 10) and state in ("ACQUIRE", "PAUSE") and selected is not None:
            if do_confirm():
                confirmed = True
                enter("TRACK", "人工确认")
        elif k in (ord("w"), ord("a"), ord("s"), ord("d")):
            if state in ("APPROACH", "TRACK"):
                manual = True
                enter("MANUAL", "人接管")
        elif k == ord("t") and state == "MANUAL":
            manual = False
            enter("APPROACH", "T 恢复追踪")
        elif k == 32:
            pause = not pause
            print(f"  {'暂停' if pause else '继续'}")
        elif k in (ord("h"),) and state == "PAUSE":
            enter("APPROACH", "人工恢复")

    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print("\n状态转移记录：")
    for r in log:
        print(f"  {r['t']:6.2f}s  {r['from']:9s} → {r['to']:9s}  {r['why']}")
    out = ROOT / "eval" / "demo_out" / f"track_sim_{datetime.now():%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"transitions": log}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"日志 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
