# -*- coding: utf-8 -*-
"""annotate_video.py —— 在真实视频上跑检测并画出框，输出可对比的 mp4。

两种臂（arm）
  old  生产方案：mcpv.window_finder.WindowFinder.find()
       = SegFormer 语义分割 + GroundingDINO(short=400) + 候选融合选一个框
       画：绿粗框 = 最终选中的框；蓝细框 = 全部候选；文字 = source / 估计距离 / 耗时
  yolo 新方案：YOLO26 检测器（自己训的窗户权重），直接出框
       画：红粗框 = 全部检出框（按置信度）；文字 = 框数 / 耗时

为什么按 stride 抽帧：old 单帧 4~7 s（CPU），全程逐帧跑要 40~80 分钟。
两个臂用**相同抽帧节奏**，抽到的帧之间保持上一帧的框（HUD 会标 "hold"），
这样比较的是"同一时刻两边各自给出什么"，且总时长可控。

用法
  old : C:\\miniforge3\\envs\\mcpv\\python.exe eval\\wlab\\annotate_video.py ^
          --arm old --video <in.mp4> --out <out.mp4> --stride 10
  yolo: ...\\venv_yolo\\Scripts\\python.exe eval\\wlab\\annotate_video.py ^
          --arm yolo --weights eval\\wlab\\runs\\...\\best.pt --video <in.mp4> --out <out.mp4> --stride 10
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(LAB))

FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, text, xy, color, scale=0.6, thick=2):
    x, y = int(xy[0]), int(xy[1])
    cv2.putText(img, text, (x + 1, y + 1), FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def open_writer(path, w, h, fps):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    for fourcc in ("avc1", "H264", "mp4v"):
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
        if vw.isOpened():
            return vw, fourcc
        vw.release()
    raise RuntimeError("打不开 VideoWriter")


# ─────────────────────────── old arm ───────────────────────────
class OldArm(object):
    def __init__(self):
        from mcpv.window_finder import WindowFinder
        from mcpv.window_finder import WIN_MIN_SIDE_PX, GDINO_MIN_SCORE
        self.wf = WindowFinder(use_dot=False, use_seg=True, use_gdino=True)
        self.WIN_MIN_SIDE_PX = WIN_MIN_SIDE_PX
        self.GDINO_MIN_SCORE = GDINO_MIN_SCORE

    def run(self, img):
        r = self.wf.find(img)
        return r

    def draw(self, img, r):
        out = img.copy()
        # 全部候选
        for b in (r.get("gd_boxes") or []):
            if len(b) < 5 or b[4] < self.GDINO_MIN_SCORE:
                continue
            cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 160, 0), 1)
        for b in (r.get("seg_blobs") or []):
            x, y, w, h = b[:4]
            if w < self.WIN_MIN_SIDE_PX or h < self.WIN_MIN_SIDE_PX:
                continue
            cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), (0, 200, 255), 1)
        # 最终框
        bx = r.get("box")
        if bx:
            cv2.rectangle(out, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (0, 255, 0), 3)
            cx, cy = int((bx[0] + bx[2]) / 2), int((bx[1] + bx[3]) / 2)
            cv2.drawMarker(out, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
            put(out, "src=%s" % r.get("source"), (bx[0] + 4, max(18, bx[1] - 26)), (0, 255, 0), 0.55)
            put(out, "dist=%s m" % r.get("dist_m"), (bx[0] + 4, max(18, bx[1] - 8)), (0, 255, 0), 0.55)
        else:
            put(out, "no window", (16, img.shape[0] - 20), (0, 0, 255), 0.7)
        return out

    def close(self):
        self.wf.close()


# ─────────────────────────── yolo arm ──────────────────────────
class YoloArm(object):
    def __init__(self, weights, imgsz=1280, conf=0.25):
        from ultralytics import YOLO
        self.m = YOLO(str(weights))
        self.imgsz = imgsz
        self.conf = conf

    def run(self, img):
        t = time.time()
        res = self.m.predict(img, imgsz=self.imgsz, conf=self.conf, verbose=False)
        ms = (time.time() - t) * 1000
        boxes = []
        r0 = res[0]
        if r0.boxes is not None and len(r0.boxes):
            xyxy = r0.boxes.xyxy.cpu().numpy()
            cfs = r0.boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, cfs):
                boxes.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)])
        return {"boxes": boxes, "ms": ms}

    def draw(self, img, r):
        out = img.copy()
        for b in r["boxes"]:
            cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 2)
            put(out, "%.2f" % b[4], (int(b[0]) + 2, max(16, int(b[1]) - 4)), (0, 0, 255), 0.45, 1)
        return out

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["old", "yolo"])
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--weights", default="")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    vs = cv2.VideoCapture(str(a.video))
    if not vs.isOpened():
        raise SystemExit("打不开视频 %s" % a.video)
    fps = vs.get(cv2.CAP_PROP_FPS) or 10.0
    W = int(vs.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(vs.get(cv2.CAP_PROP_FRAME_HEIGHT))
    N = int(vs.get(cv2.CAP_PROP_FRAME_COUNT))
    print("video %s  %dx%d  %.1f fps  %d frames  stride=%d"
          % (Path(a.video).name, W, H, fps, N, a.stride))

    arm = OldArm() if a.arm == "old" else YoloArm(a.weights, a.imgsz, a.conf)
    vw, fourcc = open_writer(a.out, W, H, fps)
    print("writer %s  fourcc=%s" % (a.out, fourcc))

    logs = []
    last = None          # 上一次检测结果（hold 用）
    last_meta = {"t": None, "ms": None, "n": 0}
    i = 0
    t_start = time.time()
    while True:
        ok, frame = vs.read()
        if not ok:
            break
        if a.max_frames and i >= a.max_frames:
            break
        do = (i % a.stride == 0) or (i == 0)
        if do:
            t0 = time.time()
            try:
                r = arm.run(frame)
                last = r
                last_meta = {"t": i / fps, "ms": (time.time() - t0) * 1000,
                             "n": len(r.get("box") and [r["box"]] or r.get("boxes") or [])}
            except Exception as e:
                print("  帧 %d 检测异常: %s: %s" % (i, type(e).__name__, e))
        if last is None:
            out = frame.copy()
            put(out, "waiting first detection...", (16, 40), (0, 255, 255), 0.7)
        else:
            out = arm.draw(frame, last)
        # HUD —— 源视频左上/右上/左下自带 HUD，所以我的信息放"中上 + 右下"
        col = (0, 255, 0) if a.arm == "old" else (0, 0, 255)
        hx = max(10, W // 2 - 260)
        hdr = "%s" % ((a.title or ("OLD: SegFormer+GDINO(short=400)" if a.arm == "old"
                                    else "NEW: YOLO26")) )
        put(out, hdr, (hx, 30), col, 0.85, 2)
        hold = "" if do else "  (hold)"
        meta = "t=%.1fs  detect %s ms  n=%d%s" % (
            i / fps, ("%.0f" % last_meta["ms"]) if last_meta["ms"] else "-", last_meta["n"], hold)
        put(out, meta, (hx, 58), (255, 255, 255), 0.55, 1)
        put(out, "stride=%d  %.0f ms/frame avg" % (a.stride, (time.time() - t_start) * 1000 / max(1, i)),
            (max(10, W - 420), H - 14), (200, 200, 200), 0.5, 1)
        vw.write(out)
        if do:
            logs.append({"i": i, "t": round(i / fps, 2), "ms": round(last_meta["ms"] or 0, 1),
                         "n": last_meta["n"],
                         "box": (last.get("box") if a.arm == "old" else None),
                         "dist_m": (last.get("dist_m") if a.arm == "old" else None),
                         "boxes": (None if a.arm == "old" else last.get("boxes"))})
        i += 1
        if i % 50 == 0:
            print("  %d/%d 帧  %.1fs" % (i, N, time.time() - t_start))
    vs.release(); vw.release()
    arm.close()
    outp = Path(a.out)
    meta_p = outp.with_suffix(".json")
    meta_p.write_text(json.dumps({"video": str(a.video), "arm": a.arm, "stride": a.stride,
                                  "fps": fps, "size": [W, H], "frames": i,
                                  "detections": logs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("完成 %s  (%d 帧, 检测 %d 次)  边车 %s" % (a.out, i, len(logs), meta_p))


if __name__ == "__main__":
    main()
