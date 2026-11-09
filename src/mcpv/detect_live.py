# -*- coding: utf-8 -*-
"""detect_live.py —— 按真实画面调好的红点检测（替代原来过松的阈值）

═══════════════════════════════════════════════════════════════════
为什么重写
───────────────────────────────────────────────────────────────────
原检测用 HSV S>70 / V>40，在真实室内画面里出 **626 个候选**
（窗帘、木箱、器材全中）。实测各类背景的 S 中位数：
    窗帘(左) 47    窗帘(右) 59    木箱 20    白纸 5
而红圆本身 S 可到 150~250。

所以把阈值提到 S>140 / V>80，候选从 626 降到 22；
再加**圆度 + 长宽比 + 面积范围**三个形状约束，压到个位数。

═══════════════════════════════════════════════════════════════════
形状判据（红圆在画面上就是圆的）
───────────────────────────────────────────────────────────────────
    圆度 fill  = 面积 / (bbox宽 × bbox高)      圆 ≈ 0.785，要求 > 0.55
    长宽比 ar  = w / h                          要求 0.65 ~ 1.55
    面积       = 15 px 起（更小的多半是噪点）
"""
import math

import cv2
import numpy as np

# ── 可调参数 ────────────────────────────────────────────────
S_MIN = 140          # 饱和度下限（窗帘 47~59，红圆 150+）
V_MIN = 80           # 亮度下限
H_LO, H_HI = 12, 166  # 红色在 HSV 里是 [0,12] ∪ [166,180]
AREA_MIN = 15        # 最小连通域面积（px）
FILL_MIN = 0.55      # 圆度下限
AR_MIN, AR_MAX = 0.65, 1.55   # 长宽比范围
MERGE_GAP = 3        # 形态学闭运算核（把反光打断的圆缝合）


def detect_reds(bgr, max_cand=8):
    """返回按"越像红圆越靠前"排序的候选列表。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.bitwise_or(
        cv2.inRange(hsv, (0, S_MIN, V_MIN), (H_LO, 255, 255)),
        cv2.inRange(hsv, (H_HI, S_MIN, V_MIN), (180, 255, 255)))
    # 闭运算：把高光打断的圆补回来（红纸常有反光缺口）
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         np.ones((MERGE_GAP, MERGE_GAP), np.uint8))

    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    H_img, W_img = bgr.shape[:2]
    hsv_f = hsv.astype(np.float32)
    out = []
    for i in range(1, n):
        a = int(st[i][4])
        if a < AREA_MIN:
            continue
        x, y, w, h = (int(st[i][0]), int(st[i][1]),
                      int(st[i][2]), int(st[i][3]))
        if w <= 0 or h <= 0:
            continue
        fill = a / float(w * h)
        ar = w / float(h)
        if fill < FILL_MIN or not (AR_MIN <= ar <= AR_MAX):
            continue
        d = 2.0 * math.sqrt(a / math.pi)

        # ★ 环带特征：红圆外面那圈是什么？
        #   我们的标记是"红圆印在白纸上"→ 外圈应当**亮且不饱和**。
        #   地面垫、红积木、红绿灯的外圈都不是白纸，靠这个区分。
        ring_v, ring_s = _ring_stats(hsv_f, float(cen[i][0]),
                                     float(cen[i][1]), d, H_img, W_img)
        s_paper = (min(1.0, max(0.0, (ring_v - 110.0) / 90.0)) * 0.6
                   + min(1.0, max(0.0, (90.0 - ring_s) / 70.0)) * 0.4)

        score = (0.50 * s_paper
                 + 0.30 * min(1.0, (fill - FILL_MIN) / (0.785 - FILL_MIN))
                 + 0.20 * min(1.0, d / 40.0))
        out.append({"cx": float(cen[i][0]), "cy": float(cen[i][1]),
                    "d": d, "area": a, "fill": fill, "ar": ar,
                    "ring_v": ring_v, "ring_s": ring_s, "paper": s_paper,
                    "box": (x, y, w, h), "score": score})
    out.sort(key=lambda c: -c["score"])
    return out[:max_cand]


def _ring_stats(hsv_f, cx, cy, d, H, W):
    """取红圆外一圈（1.15~2.0 倍半径）的平均 V 与 S。"""
    r_out = max(4.0, d * 1.0)
    r_in = max(2.0, d * 0.58)
    x0 = int(max(0, cx - r_out))
    x1 = int(min(W, cx + r_out + 1))
    y0 = int(max(0, cy - r_out))
    y1 = int(min(H, cy + r_out + 1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0, 255.0
    sub = hsv_f[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    m = (rr >= r_in) & (rr <= r_out)
    if m.sum() < 8:
        return 0.0, 255.0
    return float(sub[:, :, 2][m].mean()), float(sub[:, :, 1][m].mean())
