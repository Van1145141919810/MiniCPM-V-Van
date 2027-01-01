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

import math

import cv2
import numpy as np

from mcpv.tracker_adv import AdvTracker, _KF, _cxcywh
from mcpv.yolo_finder import iou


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


class _KFLog(object):
    """低帧率用：状态 [cx, cy, log w, log h, vcx, vcy, vlogw, vlogh] + 阻尼速度。

    2027-01-01 离线 4 段视频 A/B：帧间隔>=0.13 s 时启用 log-KF；tau=1.5 s 时
    5 fps 4/4 到达且停止帧全在目标上，30→5 fps 中途降帧 8/8 到达；tau=0.5/1.0
    会漂到错窗、tau=4.0 让 v3 不到 276 px，故默认 tau=1.5 s。
    10/30 fps 不启用，保持 AdvTracker 原 CV-KF。接口与
    AdvTracker 的 _KF 相同：predict(dt) / update(box) / box()。
    """

    def __init__(self, box, q=1e-2, r=1e-1, tau=1.5):
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        z = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, math.log(w), math.log(h)])
        self.x = np.concatenate([z, np.zeros(4)])
        self.P = np.eye(8) * 10.0
        self.P[4:, 4:] *= 100.0
        self.H = np.zeros((4, 8))
        for i in range(4):
            self.H[i, i] = 1.0
        self.q, self.r = q, r
        self.Q = np.eye(8) * q
        self.Q[4:, 4:] *= 10.0
        self.R = np.eye(4) * r
        self.tau = float(tau)

    def predict(self, dt=1.0):
        d = math.exp(-dt / self.tau)
        a = self.tau * (1.0 - d)
        F = np.eye(8)
        for i in range(4):
            F[i, i + 4] = a
            F[i + 4, i + 4] = d
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q
        return self.x

    def update(self, box):
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        z = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, math.log(w), math.log(h)])
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self):
        cx, cy, lw, lh = self.x[:4]
        w = math.exp(min(max(lw, 0.0), 8.0))
        h = math.exp(min(max(lh, 0.0), 8.0))
        return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])


class FarTracker(AdvTracker):
    """AdvTracker + accept()：把光流框/光流匹配的 YOLO 框作为一次正常更新喂回 KF。"""

    def _far_now(self):
        """单窗宽 <160 px ≈ 距离 >14.7 m 视为远段（容错放宽）；近段保持严格门限。"""
        try:
            return self.window_width_px() < 160.0
        except Exception:
            return True

    def _assoc(self, cands, pred_box, loose=1.0, strict=True):
        """覆盖 AdvTracker._assoc：远段放宽关联门限，近段沿用原门限，避免远窗小/抖动时丢目标。"""
        far = self._far_now()
        if far:
            # 2026-12-30 二次放宽：远段门/窗常出现门扇合并/拆分（如 135→204px），
            # 宽度中位带与单帧尺度再放宽；近段仍严格。
            max_scale = 1.60 * loose
            min_w = 0.55 * self.w0
            med_lo, med_hi = 0.58, 1.65
            iou_min = 0.06
            near_d_frac, near_ratio = 0.50, 1.40
            min_h_frac = 0.35
        else:
            max_scale = self.max_scale_step * loose
            min_w = self.min_w
            med_lo, med_hi = 0.80, 1.25
            iou_min = 0.15
            near_d_frac, near_ratio = 0.35, 1.25
            min_h_frac = 0.50
        pw = max(1.0, pred_box[2] - pred_box[0])
        ph = max(1.0, pred_box[3] - pred_box[1])
        pc = np.array([(pred_box[0] + pred_box[2]) / 2, (pred_box[1] + pred_box[3]) / 2])
        best, bb = -1.0, None
        for b in cands:
            bw = max(1.0, b[2] - b[0])
            bh = max(1.0, b[3] - b[1])
            if bw < min_w or bh < min_h_frac * max(1.0, ph):
                continue
            ratio = max(bw / pw, pw / bw)
            if ratio > max_scale:
                continue
            if self.hist:
                _ws = sorted(h[2] for h in self.hist[-10:])
                _med = _ws[len(_ws) // 2]
                if _med > 0 and not (med_lo * _med <= bw <= med_hi * _med):
                    continue
            if max(bh / ph, ph / bh) > max_scale:
                continue
            v = iou(pred_box, b)
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            d = float(np.hypot(*(c - pc)))
            if strict:
                near_ok = (d <= near_d_frac * max(1.0, min(pw, ph))) and (ratio <= near_ratio)
                if v < iou_min and not near_ok:
                    continue
            s = v + 0.5 * max(0.0, 1.0 - d / (0.8 * max(pw, ph))) \
                + 0.3 * max(0.0, 1.0 - abs(bw / pw - 1.0))
            if s > best:
                best, bb = s, b
        return bb, best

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
        shrink_lo = 0.60 if self._far_now() else 0.80
        if w < shrink_lo * med:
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


class LogFarTracker(FarTracker):
    """从锁定帧起就用 log-KF 的版本（离线 A/B 用；控制台在低帧率时也可整只换成它）。"""

    def __init__(self, box, win_ratio=1.0, tau=1.5):
        super(LogFarTracker, self).__init__(box, win_ratio=win_ratio)
        self.kf = _KFLog(box, tau=tau)


def enable_log_kf(tr, tau=1.5):
    """把现有 FarTracker 的 KF 切到 log-KF，保留中心/尺寸与 hist。

    控制台在 O 开始后才测出低帧率（前两帧 seq 间隔>=0.13 s），因此运行时切换；
    下一帧起按 log-KF 预测/更新。30/10 fps 不会调用这里。
    """
    if tr is None:
        return tr
    if not isinstance(getattr(tr, "kf", None), _KFLog):
        tr.kf = _KFLog(tr.box, tau=tau)
    return tr


def reset_to_cv_kf(tr):
    """新一轮 O 开始时用：若上一轮切过 log-KF，先还原为原 CV-KF。

    2027-01-01 自检：操作员没重新选窗、直接再按 O 时 st['tracker'] 会沿用；
    若上一轮已切 log-KF，而新一轮帧率是 10/30 fps，必须重新按新帧率自适应。
    保留当前框与 hist，只重置运动模型。
    """
    if tr is None:
        return tr
    if isinstance(getattr(tr, "kf", None), _KFLog):
        tr.kf = _KF(tr.box)
    return tr


_APP_TH = 0.30
_APP_KEEP_IOU = 0.50


def _app_patch(gray, box, mx, my, size):
    H, W = gray.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    xa = int(max(0, math.floor(x1 - mx * w)))
    ya = int(max(0, math.floor(y1 - my * h)))
    xb = int(min(W, math.ceil(x2 + mx * w)))
    yb = int(min(H, math.ceil(y2 + my * h)))
    if xb - xa < 2 or yb - ya < 2:
        return None
    p = gray[ya:yb, xa:xb]
    p = cv2.resize(p, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    p -= p.mean()
    n = float(np.linalg.norm(p))
    if n < 1e-6:
        return None
    return p / n


def appearance_score(prev_gray, prev_box, cur_gray, cand_box):
    """灰度结构相似度：返回 (zNCC框内48, zNCC上下文64, 两者平均)。

    2027-01-01 在 4 段视频、2488 个负候选/104 个正候选上校准：阈值 0.30 时
    正样本保留 102/104、负样本误收 143/2488（平衡准确率 0.962）。
    """
    a = _app_patch(prev_gray, prev_box, 0.0, 0.0, 48)
    b = _app_patch(cur_gray, cand_box, 0.0, 0.0, 48)
    s_box = float(np.sum(a * b)) if (a is not None and b is not None) else -1.0
    ac = _app_patch(prev_gray, prev_box, 0.5, 0.5, 64)
    bc = _app_patch(cur_gray, cand_box, 0.5, 0.5, 64)
    s_ctx = float(np.sum(ac * bc)) if (ac is not None and bc is not None) else -1.0
    return s_box, s_ctx, 0.5 * s_box + 0.5 * s_ctx


def filter_by_appearance(high, low, tr, prev_gray, prev_box, gray, th=_APP_TH,
                         keep_iou=_APP_KEEP_IOU):
    """全图重锚的候选门控（只用于重锚帧，正常 ROI/连续帧不增加此开销）。

    - 与当前预测框 IoU>=keep_iou 的候选保留（连续帧强几何匹配）；
    - 其余候选要求外观/上下文平均 zNCC>=th；几何上 _assoc 本来不会接受的候选
      先便宜地排除，不改变关联结果；
    - 返回 (kept_high, kept_low, rejected_count)。
    """
    pred = tr.box
    pw = max(1.0, float(pred[2] - pred[0]))
    ph = max(1.0, float(pred[3] - pred[1]))
    pcx = (float(pred[0]) + float(pred[2])) / 2.0
    pcy = (float(pred[1]) + float(pred[3])) / 2.0
    kept_h, kept_l, rejected = [], [], 0
    for lst, out in ((high, kept_h), (low, kept_l)):
        for b in lst:
            iou_pred = float(iou(pred, b[:4]))
            if iou_pred >= keep_iou:
                out.append(b)
                continue
            bcx = (float(b[0]) + float(b[2])) / 2.0
            bcy = (float(b[1]) + float(b[3])) / 2.0
            bd = math.hypot(bcx - pcx, bcy - pcy)
            bw = max(1.0, float(b[2] - b[0]))
            ratio = max(bw / pw, pw / bw)
            if iou_pred < 0.03 and not (bd <= 0.70 * min(pw, ph) and ratio <= 1.7):
                continue
            s = appearance_score(prev_gray, prev_box, gray, b[:4])[2]
            if s >= th:
                out.append(b)
            else:
                rejected += 1
    return kept_h, kept_l, rejected
