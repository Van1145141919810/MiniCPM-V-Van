"""远距窗户跟踪增强（旧控制台用；不改 pinned 的 src/mcpv/tracker_adv.py）。

AdvTracker（与文豪手持 --full 同一套 Kalman + 高/低分两段关联）在 YOLO 连续漏检时
只能靠 KF 预测撑 20 帧，手持/镜头移动稍快就会判丢（视频里“连续 21 帧无观测”）。
这里加入 KLT 光流兜底：
  · YOLO 正常匹配：KF 更新（原逻辑不变），并用当前框重置光流模板；
  · YOLO 没匹配上：用上一帧框内的角点做 LK 光流 + 相似变换估计新框；若预测框与
    某个 YOLO 框 IoU≥0.35，优先采信该 YOLO 框（刷新尺度/外观）；否则用光流框。
  · 光流只在短时间（flow_run 上限）内兜底，避免长期漂移；仍受原有 lost 逻辑约束。
"""
from __future__ import annotations

import cv2
import numpy as np

from mcpv.tracker_adv import AdvTracker, _cxcywh


def _grid_points(box):
    """框内规则点阵（goodFeaturesToTrack 点数不足时的兜底）。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    xs = np.linspace(x1 + 0.15 * (x2 - x1), x2 - 0.15 * (x2 - x1), 4)
    ys = np.linspace(y1 + 0.15 * (y2 - y1), y2 - 0.15 * (y2 - y1), 4)
    return np.array([[x, y] for x in xs for y in ys], dtype=np.float32).reshape(-1, 1, 2)


class FlowTracker:
    """单目标 KLT（角点光流 + RANSAC 相似变换）短时跟踪。"""

    def __init__(self, max_corners=48):
        self.max_corners = int(max_corners)
        self.prev_gray = None
        self.pts = None
        self.box = None

    @property
    def ready(self):
        return self.prev_gray is not None and self.pts is not None and len(self.pts) >= 4

    def _init_points(self, gray, box):
        h, w = gray.shape[:2]
        x1 = max(0, int(round(min(box[0], box[2]))))
        y1 = max(0, int(round(min(box[1], box[3]))))
        x2 = min(w, int(round(max(box[0], box[2]))))
        y2 = min(h, int(round(max(box[1], box[3]))))
        if x2 - x1 < 4 or y2 - y1 < 4:
            self.pts = None
            return
        mask = np.zeros((h, w), np.uint8)
        mask[y1:y2, x1:x2] = 255
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=self.max_corners, qualityLevel=0.01,
                                      minDistance=3, mask=mask, blockSize=5)
        if pts is None or len(pts) < 6:
            pts = _grid_points([x1, y1, x2, y2])
        self.pts = pts.reshape(-1, 1, 2).astype(np.float32)

    def reset(self, gray, box):
        self.prev_gray = gray
        self.box = [float(v) for v in box]
        self._init_points(gray, self.box)

    def step(self, gray):
        """返回预测框 [x1,y1,x2,y2] 或 None。失败时用当前帧+KF 框重置模板以便下一帧重试。"""
        if not self.ready:
            self.prev_gray = gray
            return None
        p0 = self.pts.reshape(-1, 1, 2).astype(np.float32)
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **lk)
        if p1 is None or st1 is None:
            self.reset(gray, self.box)
            return None
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **lk)
        if p0r is None or st2 is None:
            self.reset(gray, self.box)
            return None
        fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
        good = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 1.5)
        if int(good.sum()) < max(4, int(0.4 * len(good))):
            self.reset(gray, self.box)
            return None
        a = p0[good].reshape(-1, 2)
        b = p1[good].reshape(-1, 2)
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                             ransacReprojThreshold=2.0, maxIters=2000,
                                             confidence=0.995)
        if M is None or inl is None or int(inl.sum()) < 4:
            self.reset(gray, self.box)
            return None
        sx = float(np.hypot(M[0, 0], M[1, 0]))
        if not (0.6 <= sx <= 1.7):
            self.reset(gray, self.box)
            return None
        x1, y1, x2, y2 = self.box
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        newc = cv2.transform(corners.reshape(-1, 1, 2), M).reshape(-1, 2)
        nb = [float(newc[:, 0].min()), float(newc[:, 1].min()),
              float(newc[:, 0].max()), float(newc[:, 1].max())]
        ow = max(1.0, x2 - x1)
        nw = max(1.0, nb[2] - nb[0])
        if nw < 0.6 * ow or nw > 1.7 * ow:
            self.reset(gray, self.box)
            return None
        # 更新模板
        self.prev_gray = gray
        self.box = nb
        self.pts = p1[good].reshape(-1, 1, 2).astype(np.float32)
        if len(self.pts) < 6:
            self._init_points(gray, self.box)
        return nb


class FarTracker(AdvTracker):
    """AdvTracker + accept()：把光流框/光流匹配的 YOLO 框作为一次正常更新喂回 KF。"""

    def accept(self, box, source="flow"):
        box = [float(v) for v in box]
        self.kf.update(box)
        self.missed = 0
        self.coast = 0
        self.hits += 1
        self.last_src = source
        w = max(1.0, box[2] - box[0])
        self.max_w = max(self.max_w, w)
        ws = sorted(h[2] for h in self.hist[-10:])
        med = ws[len(ws) // 2] if ws else w
        if w < 0.80 * med:
            self.shrink_run += 1
        else:
            self.shrink_run = 0
        self.hist.append(_cxcywh(box))
        if len(self.hist) > 12:
            self.hist.pop(0)
        if self.shrink_run >= 8:
            self.lost_flag = True
            self.reason = "框宽从近期中位 %.0f 缩到 %.0f px（判跟错）" % (med, w)
        elif self.lost_flag:
            self.lost_flag = False
            self.ever_lost = True
            self.reason = ""
