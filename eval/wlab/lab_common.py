# -*- coding: utf-8 -*-
"""lab_common.py —— 实验公用小工具（中文路径安全读写 / 画框 / 网格叠加）"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def imread_u(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(path, bgr, q=92):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), q] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise RuntimeError("编码失败 %s" % path)
    buf.tofile(str(p))
    return str(p)


def load_gt(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_gt(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(p)


def draw_boxes(bgr, boxes, color=(0, 255, 0), thick=2, label=True, idx0=0):
    """boxes: [[x1,y1,x2,y2], ...] 或 [[x1,y1,x2,y2,score], ...]"""
    out = bgr.copy()
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        if label:
            txt = str(i + idx0) if len(b) < 5 else "%d:%.2f" % (i + idx0, b[4])
            cv2.putText(out, txt, (x1 + 2, max(12, y1 + 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def draw_grid(bgr, step=100):
    out = bgr.copy()
    h, w = out.shape[:2]
    for x in range(0, w, step):
        cv2.line(out, (x, 0), (x, h), (0, 180, 255), 1)
        cv2.putText(out, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 180, 255), 1, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(out, (0, y), (w, y), (0, 180, 255), 1)
        cv2.putText(out, str(y), (2, max(10, y - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 180, 255), 1, cv2.LINE_AA)
    return out


def scale_boxes(boxes, s, dx=0.0, dy=0.0):
    return [[b[0] * s + dx, b[1] * s + dy, b[2] * s + dx, b[3] * s + dy] for b in boxes]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def match(gt, det, thr=0.3):
    """贪心一对一匹配。返回 (tp, fp, fn, 匹配对列表)。"""
    det = sorted(det, key=lambda b: -(b[4] if len(b) > 4 else 1.0))
    used = [False] * len(gt)
    pairs = []
    tp = 0
    for d in det:
        best, bi = 0.0, -1
        for i, g in enumerate(gt):
            if used[i]:
                continue
            v = iou(d[:4], g[:4])
            if v > best:
                best, bi = v, i
        if bi >= 0 and best >= thr:
            used[bi] = True
            tp += 1
            pairs.append((bi, best))
    fp = len(det) - tp
    fn = len(gt) - tp
    return tp, fp, fn, pairs
