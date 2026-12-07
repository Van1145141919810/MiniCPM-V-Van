# -*- coding: utf-8 -*-
"""yolo_predict.py —— 远距窗户 YOLO 检测器批量推理（对齐现有零样本方案基准的接口）

用法:
    python yolo_predict.py --weights <pt> --images <dir> --imgsz 1280 --out <json>

对 --images 目录下每张图输出 **一行** JSON（JSONL）:
    {"file": "...", "w": 1920, "h": 1080, "boxes": [[x1,y1,x2,y2,score], ...], "ms": 12.3}

- 框坐标是**原图像素坐标**（x1<=x2, y1<=y2），与输入分辨率无关。
- ms 为该图一次端到端耗时（读图后的预处理 + 前向 + 后处理/NMS + 坐标还原），不含磁盘解码。
- 默认 conf=0.25 / iou=0.7；可用 --conf/--iou 调整；--repeat 可多次计时取中位数（ms 字段）。
- --device 默认 cuda:0（不可用时自动回退 cpu）。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def imread_u(path):
    """OpenCV 在 Windows 上对非 ASCII 路径不友好，统一 imdecode。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图像: {path}")
    return img


def list_images(d):
    d = Path(d)
    if d.is_file():
        return [d]
    out = [p for p in sorted(d.rglob("*")) if p.is_file() and p.suffix.lower() in IMG_EXTS]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="YOLO 窗户检测批量推理 -> JSONL")
    ap.add_argument("--weights", required=True, help="*.pt 权重路径")
    ap.add_argument("--images", required=True, help="图像目录（或单张图）")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--out", required=True, help="输出 JSON 文件（JSONL，一行一图）")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="", help="cuda:0 / cpu；默认自动")
    ap.add_argument("--repeat", type=int, default=1, help="每图计时重复次数，取中位数；>1 时只保留最后一次的框")
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--half", action="store_true", help="FP16 推理（仅 CUDA）")
    args = ap.parse_args(argv)

    # 延迟 import，便于 --help 快速返回
    import torch
    from ultralytics import YOLO

    if args.device:
        device = args.device
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_half = bool(args.half and str(device).startswith("cuda"))

    weights = Path(args.weights).expanduser().resolve()
    if not weights.exists():
        sys.exit(f"[ERR] 权重不存在: {weights}")
    files = list_images(args.images)
    if not files:
        sys.exit(f"[ERR] 目录里没有图像: {args.images}")

    model = YOLO(str(weights))
    print(f"[yolo_predict] weights={weights}", flush=True)
    print(f"[yolo_predict] device={device} imgsz={args.imgsz} conf={args.conf} iou={args.iou} "
          f"half={use_half} repeat={args.repeat} images={len(files)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- warmup（避免首图把 cudnn autotune / 内存分配算进计时）---
    wimg = imread_u(files[0])
    for _ in range(2):
        model.predict(source=wimg, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                      device=device, half=use_half, max_det=args.max_det, verbose=False)

    n_box = 0
    all_ms = []
    with out_path.open("w", encoding="utf-8") as f:
        for p in files:
            img = imread_u(p)
            h, w = img.shape[:2]
            times, boxes = [], []
            for r in range(max(1, args.repeat)):
                t0 = time.perf_counter()
                res = model.predict(source=img, imgsz=args.imgsz, conf=args.conf,
                                    iou=args.iou, device=device, half=use_half,
                                    max_det=args.max_det, verbose=False)[0]
                ms = (time.perf_counter() - t0) * 1000.0
                times.append(ms)
                if r == max(1, args.repeat) - 1:
                    b = res.boxes
                    if b is not None and len(b):
                        xyxy = b.xyxy.detach().cpu().numpy().astype(float)
                        sc = b.conf.detach().cpu().numpy().astype(float)
                        boxes = [[round(float(v), 2) for v in xyxy[i]] + [round(float(sc[i]), 4)]
                                 for i in range(len(xyxy))]
                    else:
                        boxes = []
            ms = float(statistics.median(times))
            rec = {"file": str(p), "w": int(w), "h": int(h), "boxes": boxes, "ms": round(ms, 2)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_box += len(boxes)
            all_ms.append(ms)
            print(f"[yolo_predict] {p.name}: {w}x{h} boxes={len(boxes)} ms={ms:.1f}", flush=True)

    summary = {
        "images": len(files),
        "boxes": n_box,
        "ms_median": round(float(statistics.median(all_ms)), 2) if all_ms else None,
        "ms_mean": round(float(statistics.fmean(all_ms)), 2) if all_ms else None,
        "device": device,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "weights": str(weights),
        "out": str(out_path),
    }
    print("[yolo_predict] DONE " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
