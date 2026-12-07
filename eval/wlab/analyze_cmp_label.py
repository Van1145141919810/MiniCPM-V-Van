# -*- coding: utf-8 -*-
"""诊断 CMP 掩码里哪个索引是 window：结构统计 + 覆盖可视化（供人工确认）。"""
import io
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
from PIL import Image

RAW = r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\data\cmp_facade_raw"
OUT = r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\data\inspect"
os.makedirs(OUT, exist_ok=True)


def to_pil(cell):
    return Image.open(io.BytesIO(cell["bytes"]))


def load(n=6):
    recs = []
    for split in ["train"]:
        df = pd.read_parquet(os.path.join(RAW, split + ".parquet"))
        for i in range(min(n, len(df))):
            im = to_pil(df["pixel_values"].iloc[i]).convert("RGB")
            lb = to_pil(df["label"].iloc[i])
            recs.append((f"{split}_{i:02d}", np.array(im), np.array(lb, dtype=np.uint8)))
    return recs


def comp_stats(mask):
    n, lbl, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    wh = []
    for j in range(1, n):
        x, y, w, h, area = st[j]
        if area < 8:
            continue
        wh.append((int(w), int(h), int(area)))
    return n - 1, wh


def main():
    recs = load(6)
    all_stats = defaultdict(lambda: {"imgs": 0, "comp_counts": [], "bboxes": [],
                                     "frac": [], "big": 0})
    for name, img, ids in recs:
        H, W = ids.shape
        for val in np.unique(ids):
            val = int(val)
            m = ids == val
            nc, wh = comp_stats(m)
            a = all_stats[val]
            a["imgs"] += 1
            a["frac"].append(float(m.mean()))
            # 去掉超大连通域后的框数
            small = [w for w in wh if w[0] * w[1] < 0.02 * W * H]
            a["comp_counts"].append(len(small))
            a["bboxes"].extend(small)
            if float(m.mean()) > 0.20:
                a["big"] += 1

    print("idx  imgs  pixfrac_med  comps/img_med(boxes)  w_med  h_med  h/w_med  big_frac")
    for val in sorted(all_stats):
        a = all_stats[val]
        if not a["bboxes"]:
            print(f"{val:3d} {a['imgs']:5d} {np.median(a['frac']):12.3f}  (no small comps)")
            continue
        ws = np.array([b[0] for b in a["bboxes"]])
        hs = np.array([b[1] for b in a["bboxes"]])
        print(f"{val:3d} {a['imgs']:5d} {np.median(a['frac']):12.3f} "
              f"{np.median(a['comp_counts']):20.1f} {np.median(ws):6.0f} {np.median(hs):6.0f} "
              f"{np.median(hs / np.maximum(ws, 1)):7.2f} {a['big']/a['imgs']:9.2f}")

    # 可视化：每样本一行，原图 + 各候选类覆盖
    cand = [2, 3, 5, 7, 10]
    for r in range(min(3, len(recs))):
        name, img, ids = recs[r]
        panels = []
        base = img.copy()
        cv2.putText(base, f"{name} original", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0), 2, cv2.LINE_AA)
        panels.append(base)
        for c in cand:
            m = ids == c
            vis = img.copy()
            vis[m] = (0, 0, 255)
            vis = cv2.addWeighted(vis, 0.45, img, 0.55, 0)
            # 画该类的框
            n, lbl, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            nb = 0
            for j in range(1, n):
                x, y, w, h, area = st[j]
                if w < 8 or h < 8:
                    continue
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
                nb += 1
            cv2.putText(vis, f"idx={c} frac={m.mean():.3f} boxes={nb}", (8, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            panels.append(vis)
        h = min(p.shape[0] for p in panels)
        panels = [cv2.resize(p, (int(p.shape[1] * 560 / p.shape[0]), 560)) for p in panels]
        out = np.hstack(panels)
        p = os.path.join(OUT, f"probe_{r}_{name}.jpg")
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        buf.tofile(p)
        print("wrote", p, out.shape)


if __name__ == "__main__":
    main()
