# -*- coding: utf-8 -*-
"""eval_glass_static.py —— 在 UAV_sim3d 的 90 对静态玻璃楼样本上跑现有 YOLO（dsE1280）。

只做「检测层」对照：真值是 truth.json 里符合筛选条件的窗框外角 polygon（左上/右上/右下/左下）。
输出各 view 的检出/漏检/合并（一个框盖多格）统计，写 JSON。
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\data\glass_daylight\extracted")
OUT = Path(r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\out")
WEIGHT = r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\weights\yolo26_dsE1280.pt"


def bbox(poly):
    a = np.asarray(poly, float)
    return [float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    imgsz = int(sys.argv[1]) if len(sys.argv) > 1 else 1280
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    tag = sys.argv[3] if len(sys.argv) > 3 else ("imgsz%d_conf%.2f" % (imgsz, conf))
    from ultralytics import YOLO

    samples = json.loads((ROOT / "samples.json").read_text(encoding="utf-8"))
    truths = {t["name"]: t for t in json.loads((ROOT / "truth.json").read_text(encoding="utf-8"))}
    cam = samples["camera"]
    print("camera:", cam["size"], "fx=%.1f cx=%.1f cy=%.1f baseline=%.4f" % (cam["fx"], cam["cx"], cam["cy"], cam["baseline"]))

    model = YOLO(WEIGHT)
    rows = []
    t0 = time.time()
    for s in samples["samples"]:
        name = s["name"]
        view = name.split("/")[0]
        im = str(ROOT / s["left"])
        r = model.predict(im, imgsz=imgsz, conf=conf, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy().tolist()
        confs = r.boxes.conf.cpu().numpy().tolist()
        tr = truths[name]["truth"]
        gt_boxes = [bbox(t["polygon"]) for t in tr]
        # GT 窗宽（px）
        gt_w = [g[2] - g[0] for g in gt_boxes]
        # match
        det_iou = []
        for b in boxes:
            det_iou.append([round(iou(b, g), 3) for g in gt_boxes])
        matched_gt = [False] * len(gt_boxes)
        tp = 0
        merged = 0
        for k, (b, c) in enumerate(zip(boxes, confs)):
            row_iou = det_iou[k]
            # merged: 与 ≥2 个 GT bbox 的 IoU 都 ≥0.2（一个框盖多格）
            if sum(1 for v in row_iou if v >= 0.2) >= 2:
                merged += 1
            best = max(range(len(row_iou)), key=lambda j: row_iou[j]) if row_iou else -1
            if best >= 0 and row_iou[best] >= 0.3:
                tp += 1
                matched_gt[best] = True
        rows.append(dict(name=name, view=view, n_gt=len(gt_boxes), n_det=len(boxes), tp=tp, merged=merged,
                         matched_gt=int(sum(matched_gt)), gt_w=[round(x, 1) for x in gt_w],
                         confs=[round(c, 3) for c in confs],
                         boxes=[[round(v, 1) for v in b] for b in boxes],
                         gt=[[[round(p[0], 2), round(p[1], 2)] for p in t["polygon"]] for t in tr],
                         ids=[t["id"] for t in tr]))
    dt = time.time() - t0
    out = dict(imgsz=imgsz, conf=conf, tag=tag, n=len(rows), seconds=round(dt, 1), rows=rows)
    OUT.mkdir(exist_ok=True)
    fp = OUT / ("glass_static_dsE1280_%s.json" % tag)
    fp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

    # summary
    print("\n=== summary imgsz=%d conf=%.2f  (%.1fs, %.2f s/img) ===" % (imgsz, conf, dt, dt / max(1, len(rows))))
    print("view      imgs  GT   det  tp(iou>=.3) recall_gt  matched_gt  merged_boxes")
    agg = defaultdict(lambda: [0] * 5)
    for r in rows:
        a = agg[r["view"]]
        a[0] += 1; a[1] += r["n_gt"]; a[2] += r["n_det"]; a[3] += r["tp"]; a[4] += r["matched_gt"]
    tot = [0] * 5
    for v, a in agg.items():
        print("%-8s %4d %4d %5d %8d %9.3f %10d %12d" % (v, a[0], a[1], a[2], a[3], a[4] / max(1, a[1]), a[4], sum(r["merged"] for r in rows if r["view"] == v)))
        for i in range(5):
            tot[i] += a[i]
    print("%-8s %4d %4d %5d %8d %9.3f %10d %12d" % ("TOTAL", tot[0], tot[1], tot[2], tot[3], tot[4] / max(1, tot[1]), tot[4], sum(r["merged"] for r in rows)))
    gtw = [w for r in rows for w in r["gt_w"]]
    print("GT 窗宽 px: n=%d min=%.1f p10=%.1f median=%.1f p90=%.1f max=%.1f" % (
        len(gtw), min(gtw), np.percentile(gtw, 10), np.median(gtw), np.percentile(gtw, 90), max(gtw)))
    print("saved:", fp)


if __name__ == "__main__":
    main()
