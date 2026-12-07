# -*- coding: utf-8 -*-
"""检查 window 掩码连通域是否有“整片连成一条/一大块”的合并情况，并生成放大样例。"""
import os
import sys
from collections import Counter

import cv2
import numpy as np

YOLO = r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\data\cmp_facade_yolo"
OUT = r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\data\inspect"
WIN = 3
os.makedirs(OUT, exist_ok=True)


def imread_u(p, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), flags)


def imwrite_u(p, bgr, q=90):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    buf.tofile(str(p))


def comps(mask):
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        out.append((x, y, w, h, a, i))
    return out


def main():
    masks = sorted(os.listdir(os.path.join(YOLO, "masks_all")))
    ratios_w, ratios_h, whs = [], [], []
    strip_cnt = block_cnt = big_cnt = 0
    flagged = []          # (score, name, comp, med_w, med_h)
    per_img_stats = []
    for fn in masks:
        p = os.path.join(YOLO, "masks_all", fn)
        ids = imread_u(p, cv2.IMREAD_GRAYSCALE)
        m = ids == WIN
        cs = comps(m)
        ok = [c for c in cs if c[2] >= 8 and c[3] >= 8]
        if not ok:
            continue
        med_w = float(np.median([c[2] for c in ok]))
        med_h = float(np.median([c[3] for c in ok]))
        n_fl = 0
        for c in ok:
            rw, rh = c[2] / med_w, c[3] / med_h
            ratios_w.append(rw)
            ratios_h.append(rh)
            whs.append((c[2], c[3]))
            if rw > 2.0 and rh <= 1.5:
                strip_cnt += 1
                n_fl += 1
            if rw > 2.5 and rh > 2.5:
                block_cnt += 1
            if rw > 3.0 or rh > 3.0:
                big_cnt += 1
            if rw > 2.2 or rh > 2.2:
                flagged.append((c[2] * c[3], fn, c, med_w, med_h))
        per_img_stats.append((fn, len(ok), n_fl, med_w, med_h))

    def pct(a, q):
        return float(np.percentile(np.array(a), q))

    print(f"images_with_windows={len(per_img_stats)}  comps={len(ratios_w)}")
    print("w/med_w  p50=%.2f p90=%.2f p95=%.2f p99=%.2f p99.9=%.2f max=%.2f"
          % (pct(ratios_w, 50), pct(ratios_w, 90), pct(ratios_w, 95), pct(ratios_w, 99),
             pct(ratios_w, 99.9), max(ratios_w)))
    print("h/med_h  p50=%.2f p90=%.2f p95=%.2f p99=%.2f p99.9=%.2f max=%.2f"
          % (pct(ratios_h, 50), pct(ratios_h, 90), pct(ratios_h, 95), pct(ratios_h, 99),
             pct(ratios_h, 99.9), max(ratios_h)))
    print(f"横向条状合并嫌疑(w>2*med_w & h<=1.5*med_h): {strip_cnt}")
    print(f"大块(w>2.5*med_w & h>2.5*med_h): {block_cnt}")
    print(f"任一维 >3*中位: {big_cnt}")
    ws = np.array([w for w, h in whs]); hs = np.array([h for w, h in whs])
    print("box w px p50/p95/p99/max: %.0f/%.0f/%.0f/%d" % (pct(ws, 50), pct(ws, 95), pct(ws, 99), ws.max()))
    print("box h px p50/p95/p99/max: %.0f/%.0f/%.0f/%d" % (pct(hs, 50), pct(hs, 95), pct(hs, 99), hs.max()))

    # 最可疑的 8 个样例拼图
    flagged.sort(key=lambda t: -t[0])
    picked = flagged[:8]
    panels = []
    for (score, fn, c, med_w, med_h) in picked:
        x, y, w, h, a, lab = c
        name = fn.replace(".png", ".jpg")
        img = imread_u(os.path.join(YOLO, "images_all", name))
        ids = imread_u(os.path.join(YOLO, "masks_all", fn), cv2.IMREAD_GRAYSCALE)
        m = ids == WIN
        vis = img.copy()
        vis[m] = (0, 0, 255)
        vis = cv2.addWeighted(vis, 0.45, img, 0.55, 0)
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        pad = max(10, int(0.25 * max(w, h)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
        crop = vis[y0:y1, x0:x1]
        scale = min(300 / crop.shape[1], 300 / crop.shape[0], 1.0)
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
        txt = f"{name[-11:]} bbox={w}x{h} med={med_w:.0f}x{med_h:.0f}"
        crop = cv2.copyMakeBorder(crop, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32, 32, 32))
        cv2.putText(crop, txt, (3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(crop)
    if panels:
        hh = max(p.shape[0] for p in panels)
        panels = [cv2.copyMakeBorder(p, 0, hh - p.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                                     value=(32, 32, 32)) for p in panels]
        out = np.hstack(panels)
        imwrite_u(os.path.join(OUT, "oversized_examples.jpg"), out)
        print("wrote", os.path.join(OUT, "oversized_examples.jpg"), out.shape)


if __name__ == "__main__":
    main()
