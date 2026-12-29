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
    selected_track_id 可选, projected_box 可选, tracking_confidence 可选, …）—— 这里只读
    size / four_corners / selected_track_id / projected_box。
  * 返回: [{"polygon": [[x0,y0],[x1,y1],[x2,y2],[x3,y3]],   # 左上、右上、右下、左下
            "boundary": "frame_outer", "track_id": "W001", "score": 0.83}, ...]
    无有效窗 → []；出异常就抛（宿主会记 provider_error）。hint-box 补出的候选额外带
    "source": "hint_box"（仅该候选有，其他候选字段不变）。

第一版做法（2026-12-25）
  1) 轮廓：多档亮度阈值 + Canny 的深色窗框/窗洞轮廓 → 4 点凸四边形（quad_extract.py）
  2) 分组取外框：IoU≥0.5 聚类 → 每组取面积最大（内圈玻璃边界是它的子集）
  3) YOLO 门控：dsE1280（imgsz=640, conf≥0.01）的框必须与四边形 bbox IoU≥0.3 才留
     （640 降采样后近距大窗回到训练分布，见 #46 第一轮结果）
  4) 几何自检（凸、最短边≥12 px、角点距边≥7、角序 TL→TR→BR→BL）后输出；
     track_id 用上一帧的 bbox IoU 关联（跨帧稳定，新目标取 W###）。

检测引擎（2026-12-27）
  `engine=onnx`（默认 auto）：同一个 dsE1280 权重的动态形状 ONNX（yolo26_dsE1280.onnx），
  onnxruntime CPU 推理。原因：宿主插件冷启动限时 15 s，而 import torch+首次 CUDA predict 要 16–19 s，
  会随机 startup_timeout；ONNX 导入+建会话+预热约 1–2 s。预处理/后处理按 ultralytics predict
  (rect=True) 复刻，16 帧对照框数/位置/置信度与 torch 版一致（见 test_onnx_parity.py）。
  `GLASS_ENGINE=torch` 可强制旧路径；没有 onnxruntime 或 ONNX 文件时自动回退 torch。
"""
from __future__ import annotations

import os
import sys
import threading

import cv2
import numpy as np

try:
    from concurrent.futures import ThreadPoolExecutor
except Exception:  # pragma: no cover
    ThreadPoolExecutor = None

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import quad_extract as qx  # noqa: E402

# ---- 配置（环境变量可改；默认 = 2026-12-25 静态 90 对实测的配置）------------
_DEFAULT_WEIGHT = os.path.abspath(os.path.join(
    _HERE, "..", "eval", "wlab", "weights", "yolo26_dsE1280.pt"))
WEIGHT = os.environ.get("GLASS_WEIGHT", _DEFAULT_WEIGHT)
_DEFAULT_ONNX = os.path.abspath(os.path.join(
    _HERE, "..", "eval", "wlab", "weights", "yolo26_dsE1280.onnx"))
ONNX_PATH = os.environ.get("GLASS_ONNX", _DEFAULT_ONNX)
ENGINE = os.environ.get("GLASS_ENGINE", "auto")  # auto | onnx | torch
IMGSZ = int(os.environ.get("GLASS_IMGSZ", "640"))
CONF = float(os.environ.get("GLASS_CONF", "0.01"))
BOX_IOU_MIN = float(os.environ.get("GLASS_BOX_IOU", "0.3"))
MAX_ITEMS = 32
# 2026-12-29 晚（文豪 #46 11:51Z 指示）：目标框引导补角的保守门控
HINT_BOX_IOU_MIN = float(os.environ.get("GLASS_HINT_BOX_IOU", "0.75"))
HINT_BOX_SECOND_MAX = float(os.environ.get("GLASS_HINT_BOX_SECOND", "0.60"))
HINT_AREA_LO = float(os.environ.get("GLASS_HINT_AREA_LO", "0.80"))
HINT_AREA_HI = float(os.environ.get("GLASS_HINT_AREA_HI", "1.35"))
HINT_ITEM_OVERLAP_MAX = float(os.environ.get("GLASS_HINT_ITEM_IOU", "0.30"))
TRACK_IOU = 0.3
TRACK_KEEP_FRAMES = 60
# 2026-12-28（文豪反馈）：同形邻窗防串格 / 短缺测检索门控
TRACK_POS_FRAC = 0.30      # 候选质心相对上一帧质心的最大位移 = FRAC*sqrt(prev_area)+4 px
TRACK_AREA_LO = 0.65       # 候选面积 / 上一帧面积 的允许范围（同格尺度）
TRACK_AREA_HI = 1.55
RESCUE_MAX_AGE_FRAMES = 12  # 只对「短缺失」（≤12 次曝光）用旧形状+位置门控救援；更久就缺测

_lock = threading.Lock()
# 2026-12-27 夜（时延优化 ③）：选窗后 detect（ONNX，约 20 ms）与轮廓提取（cv2，约 60 ms）互相独立。
# 用单线程 executor 把 detect 放后台，主线程同时跑 prepare_tagged（cv2 调 C++ 释放 GIL），再取结果。
# GLASS_OVERLAP=0 可关回串行。
_OVERLAP = (os.environ.get("GLASS_OVERLAP", "1") != "0") and ThreadPoolExecutor is not None
_det_pool = None
_state = {
    "model": None,
    "engine": None,
    "tracks": {},        # id -> {"box": [...], "seen": int}
    "next_id": 1,
    "frames": 0,
}


def _reset_tracks():
    _state["tracks"] = {}
    _state["next_id"] = 1
    _state["frames"] = 0
    _state["last_poly"] = {}   # track_id -> 上一帧返回的四边形（仅供选中窗格的时序一致性选候选）


def _load_model():
    if _state["model"] is None:
        if ENGINE in ("auto", "onnx") and os.path.exists(ONNX_PATH):
            try:
                from onnx_detect import OnnxWindowDetector
                _state["model"] = OnnxWindowDetector(
                    ONNX_PATH, IMGSZ, threads=os.environ.get("GLASS_ORT_THREADS", "4"))
                _state["engine"] = "onnx"
            except Exception as exc:  # 没有 onnxruntime 等 → auto 时回退 torch
                if ENGINE == "onnx":
                    raise
                _state["model"], _state["engine"] = None, None
                _state["onnx_error"] = repr(exc)
        if _state["model"] is None:
            from ultralytics import YOLO  # 延迟：宿主没装 torch 时也只会在 observe 时报错
            if not os.path.exists(WEIGHT):
                raise FileNotFoundError("YOLO weight not found: %s" % WEIGHT)
            _state["model"] = YOLO(WEIGHT)
            _state["engine"] = "torch"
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
            if _state["engine"] == "onnx":
                model.warmup(dummy, conf=CONF)
            else:
                model.predict(dummy, imgsz=IMGSZ, conf=CONF, verbose=False)
        except Exception:
            # 预热失败不影响后续：observe 会再报错（宿主会记 provider_error）
            pass


def cancel():
    """宿主结束：只清状态，不关闭进程内模型（会被 kill）。"""
    with _lock:
        _reset_tracks()


def _expire_tracks(frame):
    """按每次曝光逐轨计时：超过 TRACK_KEEP_FRAMES 没见的轨道连同记忆一起过期（匹配前调用）。"""
    tr = _state["tracks"]
    lp = _state["last_poly"]
    for tid in [k for k, v in tr.items() if frame - v["seen"] > TRACK_KEEP_FRAMES]:
        tr.pop(tid, None)
        lp.pop(tid, None)


def _assign_tracks(boxes, selected, frame):
    """给本帧的框分配跨帧稳定的 id（按上一帧 bbox IoU 贪心）。只计算、不改轨道状态。

    2026-12-28（文豪反馈）：匹配前先过期（_expire_tracks）；轨道/记忆只在候选通过全部校验后
    由 _commit_tracks 提交（候选验证通过后再更新轨迹）。
    """
    tr = _state["tracks"]
    _expire_tracks(frame)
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
    return ids


def _commit_tracks(items, ids, frame):
    """候选通过几何/稳定化/复查后才写入轨道与记忆（last_poly 按轨持久，不再整表覆盖）。"""
    tr = _state["tracks"]
    lp = _state["last_poly"]
    for it, tid in zip(items, ids):
        tr[tid] = {"box": list(map(float, it["box"])), "seen": frame}
        lp[tid] = [list(p) for p in it["polygon"]]


def _poly_geom(poly):
    p = np.asarray(poly, float)
    c = p.mean(axis=0)
    a = abs(float(cv2.contourArea(p.astype(np.float32))))
    return c, a


def _pos_scale_ok(cand_poly, prev_poly):
    """同格的位置+尺度门控：质心不能离上一帧太远，面积不能差太多（挡同形邻窗）。"""
    c1, a1 = _poly_geom(cand_poly)
    c2, a2 = _poly_geom(prev_poly)
    if a2 <= 1e-6:
        return True
    lim = TRACK_POS_FRAC * float(np.sqrt(a2)) + 4.0
    if float(np.linalg.norm(c1 - c2)) > lim:
        return False
    r = a1 / a2
    return TRACK_AREA_LO <= r <= TRACK_AREA_HI


def _shape_residual(q, prev):
    """去质心后逐角最大位移：相机平移不影响它，只衡量四边形「形状」变化（px）。"""
    q = np.asarray(q, float)
    p = np.asarray(prev, float)
    return float(np.max(np.linalg.norm((q - q.mean(0)) - (p - p.mean(0)), axis=1)))


def _stabilize_selected(valid_tagged, item, prev_poly, shape):
    """选中窗格的四角时序一致性：在多档阈值给出的几乎重合的候选里，选与上一帧形状最接近的。

    2026-12-27 Unity composite-5m 实测：主窗只在阈值 81/95 附近出四边形；95 档的右下角
    偶尔从玻璃/框交界（y≈354）跳到框外沿（y≈358），而聚类的「取面积最大」总选 95 档，
    单帧四角一跳 4–5 px → 宿主多帧重投影 conflict。这里只在**选中轨迹**上，用上一帧
    返回的四边形做形状先验，在同簇候选（IoU≥0.5）里挑形状残差最小的那个。
    约束：必须是本轮真实检出并 quad_valid 的轮廓；没有合适候选就原样返回，不合成角点。
    对静态单帧评测无影响（没有 selected_track_id 时不走这里）。
    valid_tagged: quad_extract.prepare_tagged() 的第二个返回值（已 normalize_order + quad_valid）。
    shape: (h, w)。时延优化：复用 extract_quads 已算过的 raw 结果，不再重复跑阈值+Canny。
    """
    h, w = shape
    best = None
    for qq, _ in valid_tagged:
        if qx.poly_iou(qq, item["polygon"]) < 0.5:
            continue
        cand = qx.expand_radial(qq, qx.EXPAND_PX)
        cand = qx.complete_br(cand, h)
        if not qx.quad_valid(cand, w, h):
            continue
        res = _shape_residual(cand, prev_poly)
        area = float(cv2.contourArea(qq.astype(np.float32)))
        key = (round(res, 3), -area)
        if best is None or key < best[0]:
            best = (key, cand, res)
    if best is None:
        return None
    return best[1], best[2]


def _rescue_selected(left_bgr, boxes, confs, prev_poly, items, hint_box=None):
    """选中窗格本轮没有形状一致的候选时，用放宽 epsilon 的阈值轮廓重新找同一格。

    2026-12-28（文豪反馈）：先按**位置和尺度**限定搜索区，再比较形状：
      * _pos_scale_ok(cand, prev_poly)：质心位移 ≤ 0.30*sqrt(prev_area)+4 px，面积比 0.65–1.55；
      * 若有宿主可选提示 projected_box：候选质心还须落在该框（外扩 25%）内；
      * 仍要求与上一帧形状残差 ≤8 px、不是已有候选的重复、来自真实阈值轮廓并经 YOLO 门控。
    找不到返回 None（不合成角点）。这样远处同形邻窗不会阻断救援、也抢不走最佳候选。
    """
    # 2026-12-28 晚：选中轨本轮无形状一致候选时，除放宽阈值轮廓外再用「凸包后备」找非凸暗区
    # （J1 124–138 目标格轮廓 5–9 顶点/非凸 → 默认候选池没有；凸包只在这里用，默认池不注入）
    cands = []
    for fn, is_hull in ((qx.relaxed_quads, False), (qx.hull_quads, True)):
        try:
            cands += [(c, is_hull) for c in fn(left_bgr, boxes, BOX_IOU_MIN)]
        except Exception:
            pass
    if not cands:
        return None
    best = None
    for c, is_hull in cands:
        if any(qx.poly_iou(c["polygon"], it["polygon"]) >= 0.5 for it in items):
            continue
        if hint_box is not None:
            hb = np.asarray(hint_box, float)
            hx0, hy0, hx1, hy1 = hb[0], hb[1], hb[2], hb[3]
            mx, my = 0.25 * (hx1 - hx0), 0.25 * (hy1 - hy0)
            cc = np.asarray(c["polygon"], float).mean(axis=0)
            if not (hx0 - mx <= cc[0] <= hx1 + mx and hy0 - my <= cc[1] <= hy1 + my):
                continue
        res = _shape_residual(c["polygon"], prev_poly)
        if is_hull:
            # 2026-12-28 晚（J1 50–92）：凸包候选多用于「轮廓非凸/被反光拆分」的选中格，
            # 目标快速抵近时逐帧位移可达 ~100 px（实测），故对凸包候选单独放宽位置/形状门限；
            # relaxed 候选仍走原门限（0.30*sqrt(prev_area)+4、面积比 0.65–1.55、形状残差≤8）。
            c1, a1 = _poly_geom(c["polygon"]); c2, a2 = _poly_geom(prev_poly)
            if a2 <= 1e-6:
                continue
            if float(np.linalg.norm(c1 - c2)) > 0.60 * float(np.sqrt(a2)) + 12.0:
                continue
            if not (0.60 <= a1 / a2 <= 1.60):
                continue
            if res > 18.0:
                continue
        else:
            if not _pos_scale_ok(c["polygon"], prev_poly):
                continue
            if res > 8.0:
                continue
        best_v, best_c = 0.0, 0.0
        for b, cf in zip(boxes, confs):
            v = qx.bbox_iou(c["box"], b)
            if v > best_v:
                best_v, best_c = v, cf
        key = (round(res, 3), -c["area"])
        if best is None or key < best[0]:
            best = (key, dict(polygon=c["polygon"], box=c["box"],
                              score=float(min(1.0, max(0.0, best_c))),
                              rescued=True, temporal_residual_px=round(res, 3)))
    return best[1] if best is not None else None


def _validate_stabilized(poly, boxes, confs, other_items, w, h):
    """稳定化替换轮廓后复查：几何合法、YOLO 支持、未合并多格；通过则给 (box,score)，否则 None。"""
    poly = np.asarray(poly, float)
    if poly.shape != (4, 2) or not qx.quad_valid(poly, w, h):
        return None
    bb = qx.quad_bbox(poly)
    best_v, best_c = 0.0, 0.0
    for b, c in zip(boxes, confs):
        v = qx.bbox_iou(bb, b)
        if v > best_v:
            best_v, best_c = v, c
    if best_v < BOX_IOU_MIN:      # 没有 YOLO 支持 → 不用替换后的轮廓
        return None
    area = abs(float(cv2.contourArea(poly.astype(np.float32))))
    inside = 0
    inside_area = 0.0
    pf = poly.astype(np.float32)
    for it in other_items:
        ob = it["box"]
        oc = ((ob[0] + ob[2]) * 0.5, (ob[1] + ob[3]) * 0.5)
        oa = abs(float((ob[2] - ob[0]) * (ob[3] - ob[1])))
        if oa < 0.8 * area and cv2.pointPolygonTest(pf, (float(oc[0]), float(oc[1])), False) >= 0:
            inside += 1
            inside_area += oa
    if inside >= 2 and inside_area >= 0.5 * area:   # 合并多格 → 不用
        return None
    return bb, float(min(1.0, max(0.0, best_c)))


def detect_boxes(left_bgr):
    """YOLO 推 960×540 左图 → [[x1,y1,x2,y2], ...], [conf, ...]。"""
    model = _load_model()
    if _state["engine"] == "onnx":
        return model.detect(left_bgr, conf=CONF)
    res = model.predict(left_bgr, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy().astype(float).tolist()
    confs = res.boxes.conf.cpu().numpy().astype(float).tolist()
    return boxes, confs


def _hint_supplement(gray_f, boxes, confs, hint_box, items, w, h):
    """用宿主 meta.projected_box（目标框）给缺失的选中格补一个 LSD 四角候选。

    保守门控（文豪 2026-12-29 11:51Z）：缺提示/竞争/跨格/内外沿不确定时保留原流程；
    只多一个 source="hint_box" 候选，不修改其他候选、不强绑编号。
    """
    if gray_f is None or not boxes:
        return None
    hb = [float(v) for v in hint_box]
    ious = [qx.bbox_iou(hb, b) for b in boxes]
    order = sorted(range(len(ious)), key=lambda i: ious[i], reverse=True)
    bi = order[0]
    if ious[bi] < HINT_BOX_IOU_MIN:
        return None
    second = ious[order[1]] if len(order) > 1 else 0.0
    if second >= HINT_BOX_SECOND_MAX:          # 多个 YOLO 框都像目标 → 竞争，不补
        return None
    mbox = boxes[bi]
    ba = (mbox[2] - mbox[0]) * (mbox[3] - mbox[1])
    if ba <= 0.0:
        return None
    # 选中格已经有完整同格候选（面积/位置都像这一格）→ 不重复补
    for it in items:
        q = np.asarray(it["polygon"], float)
        if qx.bbox_iou(qx.quad_bbox(q), mbox) >= 0.5:
            qa = abs(float(cv2.contourArea(q.astype(np.float32))))
            if 0.75 <= qa / ba <= 1.35:
                return None
    q2 = qx.lsd_box_to_quad(gray_f, mbox, w, h)
    if q2 is None:                             # 没有实测四边线 → 保留缺测
        return None
    qa = abs(float(cv2.contourArea(q2.astype(np.float32))))
    if not (HINT_AREA_LO * ba <= qa <= HINT_AREA_HI * ba):
        return None
    # 与现有候选跨格重叠 → 不补（避免把邻格/合并格塞进候选池）
    for it in items:
        if qx.poly_iou(q2, np.asarray(it["polygon"], float)) >= HINT_ITEM_OVERLAP_MAX:
            return None
    sc = float(confs[bi]) if bi < len(confs) else 0.0
    return {"polygon": q2.tolist(), "box": qx.quad_bbox(q2),
            "score": float(min(1.0, max(0.0, sc))), "source": "hint_box"}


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
        frame = _state["frames"]          # 每次曝光推进一帧（全空帧也老化）
        _state["frames"] = frame + 1
        _expire_tracks(frame)             # 匹配前先过期
        sel_now = meta.get("selected_track_id")
        prepared = None
        need_prepared = sel_now is not None and sel_now in _state["last_poly"]
        if _OVERLAP and need_prepared:
            # 时延优化 ③：detect 与轮廓提取重叠执行
            global _det_pool
            if _det_pool is None:
                _det_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="det")
            fut = _det_pool.submit(detect_boxes, left_bgr)
            # 选中轨迹：raw 轮廓只算一次，extract_quads 与 _stabilize_selected 共用（时延优化）
            prepared = qx.prepare_tagged(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), w, h)
            boxes, confs = fut.result()
        else:
            boxes, confs = detect_boxes(left_bgr)
            if need_prepared:
                prepared = qx.prepare_tagged(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), w, h)
        hb_pre = meta.get("projected_box") if isinstance(meta, dict) else None
        need_gray = qx.LSD_REFIT or hb_pre is not None
        gray_f = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) if need_gray else None
        quads = qx.extract_quads(left_bgr, boxes, BOX_IOU_MIN, prepared=prepared, gray_f=gray_f)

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
        # 2026-12-28 晚：旧 GLASS_STATIC_CALIB 可选校准已移除——新提取默认路径已 P95 1.64 px，
        # 旧校准（按旧选集训练）叠加到新提取上反而变差（P95 6.82），不再需要。
        # 分数高的优先，最多 32 项
        items.sort(key=lambda it: -it["score"])
        items = items[:MAX_ITEMS]
        sel = meta.get("selected_track_id")
        prev_poly = _state["last_poly"].get(sel) if sel is not None else None
        hint_box = None
        hb = meta.get("projected_box")
        if isinstance(hb, (list, tuple)) and len(hb) == 4:
            try:
                hb = [float(x) for x in hb]
                if hb[2] > hb[0] and hb[3] > hb[1]:
                    hint_box = hb
            except (TypeError, ValueError):
                hint_box = None
        # 选中窗格失去「同位置同尺度且形状一致」的候选（漏检）时，才用放宽 epsilon 的轮廓兜底重找同一格
        if sel is not None and prev_poly is not None and sel in _state["tracks"]:
            age = frame - _state["tracks"][sel]["seen"]
            covered = any(_shape_residual(it["polygon"], prev_poly) <= 6.0
                          and _pos_scale_ok(it["polygon"], prev_poly) for it in items)
            if not covered and age <= RESCUE_MAX_AGE_FRAMES:
                rescued = _rescue_selected(left_bgr, boxes, confs, prev_poly, items, hint_box=hint_box)
                if rescued is not None:
                    items.append(rescued)
                    items.sort(key=lambda it: -it["score"])
                    items = items[:MAX_ITEMS]
        # 2026-12-29 晚（文豪指示）：缺 selected_track_id 时用宿主 projected_box + 当前 YOLO 框补角
        if hint_box is not None and gray_f is not None:
            hit = _hint_supplement(gray_f, boxes, confs, hint_box, items, w, h)
            if hit is not None:
                items.append(hit)          # 不改已有候选顺序/几何；只多一个 source="hint_box"
        if items:
            ids = _assign_tracks([it["box"] for it in items], sel, frame)
            # 2026-12-28 晚（J3 15/47、J1 早段）：选中轨本轮有一个「形状残差≤6 且位置/尺度通过」的候选，
            # 但它被 bbox IoU<TRACK_IOU 分到了别的 id（小窗/快速移动时常见）→ 让该候选保持选中编号
            # （同格身份优先于框 IoU；若 sel 被别的候选占用，给它改发新号，避免重复号）。
            if sel is not None and prev_poly is not None and not any(it.get("rescued") for it in items):
                best_i, best_res = None, None
                for i, it in enumerate(items):
                    if not _pos_scale_ok(it["polygon"], prev_poly):
                        continue
                    r = _shape_residual(it["polygon"], prev_poly)
                    if r <= 6.0 and (best_res is None or r < best_res):
                        best_i, best_res = i, r
                if best_i is not None and ids[best_i] != sel:
                    for i in range(len(ids)):
                        if ids[i] == sel:
                            ids[i] = "W%03d" % _state["next_id"]
                            _state["next_id"] += 1
                    ids[best_i] = sel
            # 2026-12-28 晚（J1 50–92）：救援候选已过位置/尺度/形状/YOLO 门控；目标快速抵近时一帧可移
            # ~90–100 px，bbox IoU 会 <TRACK_IOU=0.3 导致被分新号并被下面的 keep 丢弃 → 直接归选中轨。
            # 若 sel 已被某个非救援候选占用（bbox 匹配到别的框），把那个候选改发新号，避免重复号。
            rescued_idx = [i for i, it in enumerate(items) if it.get("rescued")]
            if sel is not None and rescued_idx:
                for i in range(len(ids)):
                    if i not in rescued_idx and ids[i] == sel:
                        ids[i] = "W%03d" % _state["next_id"]
                        _state["next_id"] += 1
                for i in rescued_idx:
                    ids[i] = sel
            # 兜底恢复的候选必须重新拿到选中编号；拿不到就丢弃，不制造错号/重复窗格
            keep = [i for i, it in enumerate(items) if not it.get("rescued") or ids[i] == sel]
            if len(keep) != len(items):
                items = [items[i] for i in keep]
                ids = [ids[i] for i in keep]
            for it, tid in zip(items, ids):
                it["track_id"] = tid
            if prev_poly is not None and sel in ids:
                i = ids.index(sel)
                if not items[i].get("rescued") and prepared is not None:   # 兜底候选已经是形状最优，不再被基础候选替换
                    fixed = _stabilize_selected(prepared[1], items[i], prev_poly, (h, w))
                    if fixed is not None:
                        poly, res = fixed
                        checked = _validate_stabilized(poly, boxes, confs,
                                                       items[:i] + items[i + 1:], w, h)
                        if checked is not None:   # 复查不通过 → 保持原候选，不用替换后的轮廓
                            bb, sc = checked
                            items[i]["polygon"] = poly.tolist()
                            items[i]["box"] = bb
                            items[i]["score"] = sc
                            items[i]["temporal_residual_px"] = round(res, 3)
            if items:
                _commit_tracks(items, ids, frame)   # 全部校验通过后才更新轨迹/记忆
        out = []
        for it in items:
            rec = {
                "polygon": [[round(float(x), 3), round(float(y), 3)] for x, y in it["polygon"]],
                "boundary": "frame_outer",
                "track_id": it["track_id"],
                "score": round(it["score"], 4),
            }
            if it.get("source"):
                rec["source"] = it["source"]
            out.append(rec)
        return out
