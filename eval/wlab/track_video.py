# -*- coding: utf-8 -*-
"""track_video.py —— 检测 + 多目标跟踪 + 编号，出视频和稳定性指标。

为什么需要它（用户 2026-12-05 反馈）：
    "老的框更稳定" —— 老方法每帧只给**一个大框**，视觉上不抖；YOLO 每帧给很多小框，
    不跟踪的话会闪。而且 v2 里低对比度帧会漏检。
    解法 = **一次性检测 + 帧间关联**：
      · 低 conf 检测（0.15~0.25）拿更多候选
      · IoU 贪心关联到已有 track，EMA 平滑框
      · 连续命中 2 帧才"确认"（画实线），没命中的帧用上次框续画（hold）
      · 丢失超过 max_lost 帧才销毁
    这样框是"跟出来的"，不是"每帧重新抽的"，视觉稳定且不会闪。

编号语义（对应操作员的 I → 数字 → U 流程）：
    I 一次 → 屏幕上出现带编号的候选框 → 按数字选中一个 → U 前进时锁定的就是那个 track

用法（CPU 也可以，约 40 ms/帧）
  venv_yolo\\Scripts\\python.exe eval\\wlab\\track_video.py ^
     --weights eval\\wlab\\weights\\yolo26_dsA_e15.pt --video <源视频> ^
     --out eval\\wlab\\out\\video\\v1_track.mp4 --conf 0.20 --imgsz 1280 --device cpu
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, text, xy, color, scale=0.6, thick=2):
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(img, text, (x + 1, y + 1), FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Track(object):
    _next = 1          # 内部 track 编号（可能很多，不显示）
    _free = list(range(1, 120))   # **显示编号池**：确认时从这里取最小的，track 死掉归还 → 编号永远很小

    def __init__(self, box, score):
        self.id = Track._next
        Track._next += 1
        self.disp_id = None
        self.box = np.array(box, dtype=np.float64)
        self.score = score
        self.peak = score          # 这条 track 出现过的最高分（用于两档阈值）
        self.hits = 1
        self.missed = 0
        self.age = 1
        self.history = [tuple(box)]

    def confirm(self):
        if self.disp_id is None:
            self.disp_id = Track._free.pop(0) if Track._free else (Track._next + 1000)

    def release(self):
        if self.disp_id is not None and self.disp_id < 1000:
            Track._free.append(self.disp_id)
            Track._free.sort()
            self.disp_id = None

    def update(self, box, score, alpha=0.55):
        b = np.array(box, dtype=np.float64)
        self.box = alpha * b + (1 - alpha) * self.box      # EMA 平滑，抗抖动
        self.score = max(self.score * 0.7, score)
        self.peak = max(self.peak, score)
        self.hits += 1
        self.missed = 0
        self.age += 1
        self.history.append(tuple(self.box))

    def predict(self):
        self.missed += 1
        self.age += 1


def group_boxes(boxes, gap=0.55, max_members=6, max_grow=8.0):
    """把相邻、尺寸相近的框并成组（并查集）。返回 [[idx,...], ...]"""
    n = len(boxes)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    def bbox(ids):
        return (min(boxes[k][0] for k in ids), min(boxes[k][1] for k in ids),
                max(boxes[k][2] for k in ids), max(boxes[k][3] for k in ids))

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            aw, ah = a[2] - a[0], a[3] - a[1]
            bw, bh = b[2] - b[0], b[3] - b[1]
            gx = max(0.0, b[0] - a[2], a[0] - b[2])
            gy = max(0.0, b[1] - a[3], a[1] - b[3])
            if gx > gap * min(aw, bw) or gy > gap * min(ah, bh):
                continue
            ia = [k for k in range(n) if find(k) == find(i)]
            ib = [k for k in range(n) if find(k) == find(j)]
            if len(ia) + len(ib) > max_members:
                continue
            ux = bbox(ia + ib)
            area = (ux[2] - ux[0]) * (ux[3] - ux[1])
            mean_area = float(np.mean([(boxes[k][2] - boxes[k][0]) * (boxes[k][3] - boxes[k][1])
                                       for k in ia + ib]))
            if mean_area > 0 and area > max_grow * mean_area:
                continue
            union(i, j)
    groups = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(k)
    return list(groups.values())

def color_for(tid):
    rng = np.random.RandomState(tid * 7919)
    return tuple(int(x) for x in rng.randint(60, 255, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=1, help="每 N 帧检测一次（中间帧用跟踪框续画）")
    ap.add_argument("--min-hits", type=int, default=3, help="连续命中几帧才确认显示")
    ap.add_argument("--max-lost", type=int, default=15, help="丢失多少帧后销毁")
    ap.add_argument("--iou-thr", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=0.55, help="EMA 平滑系数（越大越跟新框）")
    ap.add_argument("--max-display", type=int, default=6,
                    help="屏幕最多显示前 N 个候选（按峰值排序，0=不限）")
    ap.add_argument("--display-conf", type=float, default=0.30,
                    help="两档阈值：检测用 --conf，显示只留历史最高分 >= 这个值的 track")
    ap.add_argument("--merge", action="store_true", help="把相邻窗格合并成窗组（按 M 键切换的那个开关）")
    ap.add_argument("--merge-gap", type=float, default=0.55, help="可合并的最大间隙（相对较小边）")
    ap.add_argument("--merge-max-members", type=int, default=6, help="一组最多合并几个框")
    ap.add_argument("--merge-max-grow", type=float, default=8.0, help="合并后面积最多是成员平均面积的几倍")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--title", default="YOLO26 + tracking")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(a.weights))

    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise SystemExit("打不开视频")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(outp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    print("video %dx%d %.1ffps %d frames  conf=%.2f every=%d" % (W, H, fps, N, a.conf, a.every))

    tracks, logs = [], []
    i, t0 = 0, time.time()
    det_ms = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.max_frames and i >= a.max_frames:
            break
        do_det = (i % a.every == 0)
        fresh = []
        if do_det:
            t = time.time()
            res = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
            det_ms.append((time.time() - t) * 1000)
            if res.boxes is not None and len(res.boxes):
                xy = res.boxes.xyxy.cpu().numpy()
                cf = res.boxes.conf.cpu().numpy()
                fresh = [([float(v) for v in b], float(c)) for b, c in zip(xy, cf)]

        # 关联：IoU 为主 + "中心距/尺寸比"兜底（接近时框会长大，纯 IoU 会丢 ID）
        used = set()
        pairs = []
        for tr in tracks:
            tb = tr.box
            tw = max(1.0, tb[2] - tb[0]); th = max(1.0, tb[3] - tb[1])
            tcx, tcy = (tb[0] + tb[2]) / 2.0, (tb[1] + tb[3]) / 2.0
            best, bi = -1.0, -1
            for j, (b, c) in enumerate(fresh):
                if j in used:
                    continue
                v = iou(tb, b)
                bw = max(1.0, b[2] - b[0]); bh = max(1.0, b[3] - b[1])
                dist = (((b[0] + b[2]) / 2.0 - tcx) ** 2 + ((b[1] + b[3]) / 2.0 - tcy) ** 2) ** 0.5
                ratio = max(bw / tw, tw / bw)
                if v >= a.iou_thr:
                    sc = 1.0 + v
                elif dist <= 0.6 * min(tw, th) and ratio <= 2.0:
                    sc = 0.9
                else:
                    continue
                if sc > best:
                    best, bi = sc, j
            if bi >= 0:
                used.add(bi)
                pairs.append((tr, bi))
        for tr, bi in pairs:
            tr.update(fresh[bi][0], fresh[bi][1], a.alpha)
        for tr in tracks:
            if not any(tr is t for t, _ in pairs):
                tr.predict()
        for j, (b, c) in enumerate(fresh):
            if j not in used:
                tracks.append(Track(b, c))
        for t in tracks:
            if t.disp_id is None and t.hits >= a.min_hits:
                t.confirm()
        # 未确认的"候选 track"快速丢弃（2 帧没跟上就扔），确认过的允许丢 max_lost 帧
        alive = []
        for t in tracks:
            if t.missed > (a.max_lost if t.disp_id is not None else 2):
                t.release()          # 编号归还池子，编号不会越用越大
            else:
                alive.append(t)
        tracks = alive

        # 画：两档阈值（只显示峰值≥display_conf 的 track）+ 按峰值排序编号（#1 最可能）
        vis = frame.copy()
        disp = [t for t in tracks if t.disp_id is not None and t.peak >= a.display_conf]
        disp.sort(key=lambda t: (-t.peak, t.disp_id))
        if a.max_display:
            disp = disp[:a.max_display]
        shown = 0
        if a.merge and disp:
            boxes = [np.array(t.box, dtype=np.float64) for t in disp]
            groups = group_boxes(boxes, a.merge_gap, a.merge_max_members, a.merge_max_grow)
            for gi, g in enumerate(groups, 1):
                for k in g:      # 成员细框
                    x1, y1, x2, y2 = [int(round(v)) for v in boxes[k]]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), color_for(k + 1), 1)
                gx1 = int(min(boxes[k][0] for k in g)); gy1 = int(min(boxes[k][1] for k in g))
                gx2 = int(max(boxes[k][2] for k in g)); gy2 = int(max(boxes[k][3] for k in g))
                col = (0, 255, 255)
                cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), col, 3)
                put(vis, "G%d (%d)" % (gi, len(g)), (gx1 + 2, max(14, gy1 - 6)), col, 0.65, 2)
                shown += 1
        else:
            for rank, tr in enumerate(disp, 1):
                x1, y1, x2, y2 = [int(round(v)) for v in tr.box]
                col = color_for(rank)
                confirmed = tr.missed == 0
                thick = 3 if rank == 1 else (2 if confirmed else 1)
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
                put(vis, "#%d %.2f" % (rank, tr.peak), (x1 + 2, max(14, y1 - 5)), col, 0.6, 2 if rank <= 3 else 1)
                shown += 1
        put(vis, "YOLO26 + track  conf=%.2f  boxes=%d" % (a.conf, shown), (12, 26), (0, 0, 255), 0.7, 2)
        put(vis, "t=%.1fs  %s" % (i / fps, a.title), (12, 52), (255, 255, 255), 0.5, 1)
        put(vis, "det %s ms  tracks=%d" % ("%.0f" % (np.median(det_ms) if det_ms else 0), len(tracks)),
            (max(10, W - 380), H - 12), (200, 200, 200), 0.5, 1)
        vw.write(vis)
        logs.append({"i": i, "t": round(i / fps, 2), "n_confirmed": shown,
                     "tracks": len(tracks)})
        i += 1
        if i % 200 == 0:
            print("  %d/%d" % (i, N))
    cap.release(); vw.release()

    # 稳定性指标
    lens = [t.hits for t in tracks]
    jit = []
    for t in tracks:
        if len(t.history) < 5:
            continue
        h = np.array(t.history)
        c = np.stack([(h[:, 0] + h[:, 2]) / 2, (h[:, 1] + h[:, 3]) / 2], 1)
        if len(c) > 2:
            jit.append(float(np.mean(np.linalg.norm(np.diff(c, axis=0), axis=1))))
    stats = {"frames": i, "fps": fps, "conf": a.conf, "every": a.every,
             "tracks_total": len(tracks),
             "tracks_confirmed": int(sum(1 for t in tracks if t.disp_id is not None)),
             "median_hits": float(np.median(lens)) if lens else 0,
             "max_hits": int(max(lens)) if lens else 0,
             "median_center_step_px": float(np.median(jit)) if jit else 0,
             "det_ms_median": float(np.median(det_ms)) if det_ms else 0,
             "confirmed_box_per_frame_median":
                 float(np.median([x["n_confirmed"] for x in logs])) if logs else 0}
    Path(str(outp.with_suffix(".json"))).write_text(
        json.dumps({"stats": stats, "per_frame": logs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print("完成 %s  (%.0fs)" % (outp, time.time() - t0))


if __name__ == "__main__":
    main()
