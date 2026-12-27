# -*- coding: utf-8 -*-
"""ONNX Runtime 检测器 vs torch/ultralytics 检测器的一致性测试（预处理/解码/NMS/缩放）。

用法（在仓库根目录）::

    venv_yolo\\Scripts\\python.exe glass_window\\test_onnx_parity.py
    venv_yolo\\Scripts\\python.exe glass_window\\test_onnx_parity.py --unity-root <解压目录的上级>

默认用 eval/wlab/data/glass_daylight/extracted 的静态图；给 --unity-root 则额外测 Unity 连续帧。
判定：同一帧两边的框数必须相同，贪心配对后每个框 IoU ≥ 0.999、置信度差 ≤ 1e-4。
"""
import argparse
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

WEIGHT = os.path.join(ROOT, "eval", "wlab", "weights", "yolo26_dsE1280.pt")
ONNX = os.path.join(ROOT, "eval", "wlab", "weights", "yolo26_dsE1280.onnx")


def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.


def collect(unity_root, n):
    frames = []
    if unity_root:
        for clip in ("composite-5m", "ordinary-4m"):
            fs = sorted(glob.glob(os.path.join(unity_root, clip, "left", "*.png")))
            frames += [(clip, f) for f in fs[: max(1, n // 2)]]
        return frames
    fs = sorted(glob.glob(os.path.join(ROOT, "eval", "wlab", "data", "glass_daylight", "extracted", "*", "*-left.png")))
    return [("static", f) for f in fs[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--unity-root", default=None)
    a = ap.parse_args()
    from onnx_detect import OnnxWindowDetector
    det = OnnxWindowDetector(ONNX, 640)
    im0 = cv2.imread(collect(a.unity_root, a.n)[0][1])
    t0 = time.perf_counter(); det.detect(im0, conf=0.01); t_on = time.perf_counter() - t0
    from ultralytics import YOLO
    m = YOLO(WEIGHT)
    t0 = time.perf_counter(); m.predict(im0, imgsz=640, conf=0.01, verbose=False); t_th = time.perf_counter() - t0
    print("warmup onnx %.3fs  torch %.3fs" % (t_on, t_th), flush=True)
    worst = 0.0; mism = 0; tot = 0; frames = collect(a.unity_root, a.n); sum_on = sum_th = 0.0
    for clip, path in frames:
        im = cv2.imread(path)
        assert im is not None, path
        t0 = time.perf_counter(); ob, oc = det.detect(im, conf=0.01); sum_on += time.perf_counter() - t0
        t0 = time.perf_counter(); r = m.predict(im, imgsz=640, conf=0.01, verbose=False)[0]; sum_th += time.perf_counter() - t0
        tb = r.boxes.xyxy.cpu().numpy().tolist(); tc = r.boxes.conf.cpu().numpy().tolist()
        tot += 1; used = set(); bad = 0
        if len(ob) != len(tb):
            bad = abs(len(ob) - len(tb)) + 1
        else:
            for bb, cc in zip(tb, tc):
                best = None
                for j, (xb, xc) in enumerate(zip(ob, oc)):
                    if j in used:
                        continue
                    v = iou(bb, xb)
                    if best is None or v > best[0]:
                        best = (v, j, abs(xc - cc))
                if best is None or best[0] < 0.999 or best[2] > 1e-4:
                    bad += 1
                else:
                    used.add(best[1]); worst = max(worst, best[2], 1.0 - best[0])
        if bad:
            mism += 1
            print("MISMATCH", clip, os.path.basename(path), "onnx", len(ob), "torch", len(tb), "bad", bad, flush=True)
    print("frames %d  mismatched %d  worst_delta %.2e  onnx %.1fms/frame  torch %.1fms/frame" % (
        tot, mism, worst, sum_on / max(tot, 1) * 1000, sum_th / max(tot, 1) * 1000), flush=True)
    assert tot > 0 and mism == 0, "ONNX 与 torch 检测结果不一致"
    print("PARITY PASS")


if __name__ == "__main__":
    main()
