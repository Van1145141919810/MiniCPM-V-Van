# -*- coding: utf-8 -*-
"""inspection.py —— 巡检组（我们）的「单格窗四角」插件，给 UAV_vision 的 window_seed 调。

宿主用法（文豪的 tools/window_seed）::

    --window-stage <本文件路径> --window-corners --localize-only

宿主每个尝试起一个子进程，_load() 本文件后调用：

    start(context)  → 一次尝试开始（context: v/task_id/attempt_id）
    observe(left_bgr, meta) → 每张校正左图调用一次，返回该帧的候选四角
    cancel()        → 结束清理

observe 的输入输出（按 2026-12-25 #46 约定）
  * left_bgr: HxWx3 uint8 BGR —— 本次的校正左图（960x540 默认，以 meta["size"] 为准）；
    坐标就是这张图的像素系（左上原点、向右 x、向下 y），不缩放/裁剪。
  * meta: 宿主字典（v, task_id, attempt_id, calib_id, seq, t_cap, size, four_corners,
    selected_track_id 可选, …）—— 这里只读 size / four_corners / selected_track_id。
  * 返回: [{"polygon": [[x0,y0],[x1,y1],[x2,y2],[x3,y3]],   # 左上、右上、右下、左下
            "boundary": "frame_outer", "track_id": "W001", "score": 0.83}, ...]
    无有效窗 → []；出异常就抛（宿主会记 provider_error）。

第一版做法（2026-12-25）
  1) 轮廓：多档亮度阈值 + Canny 的深色窗框/窗洞轮廓 → 4 点凸四边形（quad_extract.py）
  2) 分组取外框：IoU≥0.5 聚类 → 每组取面积最大（内圈玻璃边界是它的子集）
  3) YOLO 门控：dsE1280（imgsz=640, conf≥0.01）的框必须与四边形 bbox IoU≥0.3 才留
     （640 降采样后近距大窗回到训练分布，见 #46 第一轮结果）
  4) 几何自检（凸、最短边≥12 px、角点距边≥7、角序 TL→TR→BR→BL）后输出；
     track_id 用上一帧的 bbox IoU 关联（跨帧稳定，新目标取 W###）。
"""
from __future__ import annotations

import os
import sys
import threading

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import quad_extract as qx  # noqa: E402

# ---- 配置（环境变量可改；默认 = 2026-12-25 静态 90 对实测的配置）------------
_DEFAULT_WEIGHT = os.path.abspath(os.path.join(
    _HERE, "..", "eval", "wlab", "weights", "yolo26_dsE1280.pt"))
WEIGHT = os.environ.get("GLASS_WEIGHT", _DEFAULT_WEIGHT)
IMGSZ = int(os.environ.get("GLASS_IMGSZ", "640"))
CONF = float(os.environ.get("GLASS_CONF", "0.01"))
BOX_IOU_MIN = float(os.environ.get("GLASS_BOX_IOU", "0.3"))
MAX_ITEMS = 32
TRACK_IOU = 0.3
TRACK_KEEP_FRAMES = 60

_lock = threading.Lock()
_state = {
    "model": None,
    "tracks": {},        # id -> {"box": [...], "seen": int}
    "next_id": 1,
    "frames": 0,
}


def _reset_tracks():
    _state["tracks"] = {}
    _state["next_id"] = 1
    _state["frames"] = 0


def _load_model():
    if _state["model"] is None:
        from ultralytics import YOLO  # 延迟：宿主没装 torch 时也只会在 observe 时报错
        if not os.path.exists(WEIGHT):
            raise FileNotFoundError("YOLO weight not found: %s" % WEIGHT)
        _state["model"] = YOLO(WEIGHT)
    return _state["model"]


def start(context):
    """每次尝试开始：清跟踪状态；**在 start 里把模型加载+预热做完**。

    2026-12-25：宿主 StageWorker 的 startup 限时 15 s、单帧 observe 限时 2 s（非 --auto-demo）。
    模型的冷启动（import ultralytics + 加载权重 + 第一帧预热）约 10 s → 必须放在 start() 里，
    否则第一帧 observe 会超 2 s 被宿主判 `HOLD timeout`（实测）。
    """
    with _lock:
        _reset_tracks()
        _state["context"] = dict(context or {})
        model = _load_model()
        try:
            dummy = np.zeros((540, 960, 3), dtype=np.uint8)
            model.predict(dummy, imgsz=IMGSZ, conf=CONF, verbose=False)
        except Exception:
            # 预热失败不影响后续：observe 会再报错（宿主会记 provider_error）
            pass


def cancel():
    """宿主结束：只清状态，不关闭进程内模型（会被 kill）。"""
    with _lock:
        _reset_tracks()


def _assign_tracks(boxes, selected=None):
    """给本帧的框分配跨帧稳定的 id（按上一帧 bbox IoU 贪心）。

    boxes: [[x1,y1,x2,y2], ...] （与返回 items 一一对应）
    返回 list[str]
    """
    tr = _state["tracks"]
    frame = _state["frames"]
    pairs = []
    for i, b in enumerate(boxes):
        for tid, t in tr.items():
            v = qx.bbox_iou(b, t["box"])
            if v >= TRACK_IOU:
                pairs.append((v, i, tid))
    pairs.sort(reverse=True)
    used_i, used_t = set(), set()
    ids = [None] * len(boxes)
    for v, i, tid in pairs:
        if i in used_i or tid in used_t:
            continue
        ids[i] = tid
        used_i.add(i)
        used_t.add(tid)
    # 选中的 id 若本帧有未分配的同位置框，保持其 id（防重排导致换号）
    if selected is not None and any(x is None for x in ids):
        cand = tr.get(selected)
        if cand is not None and selected not in used_t:
            best = None
            for i, b in enumerate(boxes):
                if ids[i] is not None:
                    continue
                v = qx.bbox_iou(b, cand["box"])
                if v >= TRACK_IOU and (best is None or v > best[0]):
                    best = (v, i)
            if best is not None:
                ids[best[1]] = selected
                used_i.add(best[1])
                used_t.add(selected)
    for i in range(len(boxes)):
        if ids[i] is None:
            ids[i] = "W%03d" % _state["next_id"]
            _state["next_id"] += 1
    # 更新状态：被匹配的 track 刷新；新 track 登记
    for i, tid in enumerate(ids):
        tr[tid] = {"box": list(map(float, boxes[i])), "seen": frame}
    # 清理长时间没见的
    for tid in list(tr):
        if frame - tr[tid]["seen"] > TRACK_KEEP_FRAMES:
            del tr[tid]
    _state["frames"] = frame + 1
    return ids


def detect_boxes(left_bgr):
    """YOLO 推 960×540 左图 → [[x1,y1,x2,y2], ...], [conf, ...]。"""
    model = _load_model()
    res = model.predict(left_bgr, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy().astype(float).tolist()
    confs = res.boxes.conf.cpu().numpy().astype(float).tolist()
    return boxes, confs


def observe(left_bgr, meta):
    """一张校正左图 → 候选四角列表。出任何异常都向上抛（宿主判 provider_error）。"""
    if not isinstance(left_bgr, np.ndarray) or left_bgr.dtype != np.uint8 \
            or left_bgr.ndim != 3 or left_bgr.shape[2] != 3:
        raise ValueError("left_bgr 须为 HxWx3 uint8 BGR")
    size = meta.get("size") if isinstance(meta, dict) else None
    if not (isinstance(size, (list, tuple)) and len(size) == 2):
        raise ValueError("meta['size'] 缺失")
    h, w = int(size[1]), int(size[0])
    if left_bgr.shape[:2] != (h, w):
        raise ValueError("left_bgr shape %r 与 meta.size %r 不一致" % (left_bgr.shape[:2], (h, w)))

    with _lock:
        boxes, confs = detect_boxes(left_bgr)
        quads = qx.extract_quads(left_bgr, boxes, BOX_IOU_MIN)

        # 每个四边形取「与它 bbox IoU 最大的 YOLO 框」的 conf 当 score
        items = []
        for q in quads:
            bb = q["box"]
            best_v, best_c = 0.0, 0.0
            for b, c in zip(boxes, confs):
                v = qx.bbox_iou(bb, b)
                if v > best_v:
                    best_v, best_c = v, c
            items.append({"polygon": q["polygon"], "box": bb,
                          "score": float(min(1.0, max(0.0, best_c)))})
        # 分数高的优先，最多 32 项
        items.sort(key=lambda it: -it["score"])
        items = items[:MAX_ITEMS]
        if items:
            ids = _assign_tracks([it["box"] for it in items], meta.get("selected_track_id"))
            for it, tid in zip(items, ids):
                it["track_id"] = tid
        out = []
        for it in items:
            out.append({
                "polygon": [[round(float(x), 3), round(float(y), 3)] for x, y in it["polygon"]],
                "boundary": "frame_outer",
                "track_id": it["track_id"],
                "score": round(it["score"], 4),
            })
        return out
