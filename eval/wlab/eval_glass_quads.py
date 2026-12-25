# -*- coding: utf-8 -*-
"""eval_glass_quads.py —— 用 UAV_sim3d 的 90 对静态玻璃样本评我们的 inspection.observe。

指标（对照 truth.json 里合格的 frame_outer 窗框四角）：
  * 覆盖率：有多少 truth 窗被某个输出四边形以 IoU>=0.5 命中
  * 角点误差：matched 的 4 角平均欧氏误差（px）的中位 / p90 / p95 / max
  * 每帧输出数、合并框（一个四边形盖 >=2 个 truth）、串窗等
  * 单次 observe 耗时（含 YOLO + 轮廓）
运行： venv_yolo\\Scripts\\python.exe eval\\wlab\\eval_glass_quads.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import cv2

WLAB = Path(r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab")
ROOT = WLAB / "data" / "glass_daylight" / "extracted"
OUT = WLAB / "out"
INSPECT = WLAB.parents[1] / "glass_window" / "inspection.py"


def load_plugin(path):
    spec = importlib.util.spec_from_file_location("_inspection_provider", str(path))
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


def main():
    mod = load_plugin(INSPECT)
    mod.start(dict(v=1, task_id="glass90", attempt_id="a1"))
    samples = json.loads((ROOT / "samples.json").read_text(encoding="utf-8"))["samples"]
    truths = {t["name"]: t for t in json.loads((ROOT / "truth.json").read_text(encoding="utf-8"))}

    rows = []
    t_all = []
    for i, s in enumerate(samples):
        name = s["name"]; view = name.split("/")[0]
        img = cv2.imdecode(np.fromfile(str(ROOT / s["left"]), dtype=np.uint8), cv2.IMREAD_COLOR)
        meta = dict(v=1, task_id="glass90", attempt_id="a1", calib_id="c1", seq=i + 1,
                    t_cap=1000.0 + i * 0.1, size=[img.shape[1], img.shape[0]], view="left_rect",
                    four_corners=True)
        t0 = time.perf_counter()
        items = mod.observe(img, meta)
        dt = time.perf_counter() - t0
        t_all.append(dt)
        tr = truths[name]["truth"]
        matched = []; errs = []
        for t in tr:
            ious = [poly_iou(t["polygon"], it["polygon"]) for it in items]
            if ious and max(ious) >= 0.5:
                k = int(np.argmax(ious)); matched.append(k)
                q = np.asarray(items[k]["polygon"], float); gt = np.asarray(t["polygon"], float)
                errs.append(float(np.linalg.norm(q - gt, axis=1).mean()))
        merged = 0
        for it in items:
            if sum(1 for t in tr if poly_iou(t["polygon"], it["polygon"]) >= 0.3) >= 2:
                merged += 1
        rows.append(dict(name=name, view=view, n_gt=len(tr), n_out=len(items),
                         matched_gt=len(set(matched)), errs=errs, merged=merged,
                         ms=round(dt * 1000, 1), items=items, sha256=None))
    mod.cancel()

    t_all = np.array(t_all) * 1000
    print("== eval on 90 static glass frames (observe) ==")
    print("items/frame: min %d median %.1f max %d" % (
        min(r["n_out"] for r in rows), np.median([r["n_out"] for r in rows]), max(r["n_out"] for r in rows)))
    ngt = sum(r["n_gt"] for r in rows); nm = sum(r["matched_gt"] for r in rows)
    print("truth coverage (quad IoU>=0.5): %d/%d = %.3f" % (nm, ngt, nm / ngt))
    for v in ("balcony", "small", "open", "grid", "corner", "lobby"):
        rr = [r for r in rows if r["view"] == v]
        g = sum(r["n_gt"] for r in rr); m = sum(r["matched_gt"] for r in rr)
        print("  %-8s %3d/%3d = %.3f" % (v, m, g, m / max(1, g)))
    e = np.array([x for r in rows for x in r["errs"]])
    print("corner err px: n=%d median %.2f mean %.2f p90 %.2f p95 %.2f max %.2f" % (
        len(e), np.median(e), e.mean(), np.percentile(e, 90), np.percentile(e, 95), e.max()))
    print("merged quads (one quad covers >=2 truth, IoU>=0.3): %d / %d outputs" % (
        sum(r["merged"] for r in rows), sum(r["n_out"] for r in rows)))
    print("observe ms (all 90, includes warmup of first): median %.1f  p95 %.1f  max %.1f ; after 2 warmup: median %.1f p95 %.1f max %.1f" % (
        np.median(t_all), np.percentile(t_all, 95), t_all.max(),
        np.median(t_all[2:]), np.percentile(t_all[2:], 95), t_all[2:].max()))
    (OUT / "glass_quads_eval.json").write_text(json.dumps(
        dict(rows=rows, coverage=nm / ngt, ngt=ngt, nm=nm, times_ms=[round(float(x), 1) for x in t_all],
             corner_err=dict(n=int(len(e)), median=float(np.median(e)), mean=float(e.mean()),
                             p90=float(np.percentile(e, 90)), p95=float(np.percentile(e, 95)),
                             max=float(e.max()))), ensure_ascii=False), encoding="utf-8")
    print("saved:", OUT / "glass_quads_eval.json")


if __name__ == "__main__":
    main()
