# -*- coding: utf-8 -*-
"""quad_extract.py —— 从校正左图提取「单格窗框外角」四边形（不依赖 YOLO）。

2026-12-25 第一版（联合联调用）。思路：
  * 用多档亮度阈值 + Canny 找深色窗框/窗洞轮廓（CV 轮廓基线思路，但我们做了放宽与分组）；
  * 只保留 4 点凸四边形、在画面内（角点距边 ≥7 px）、最短边 ≥12 px；
  * 按 IoU ≥0.5 聚类 → 每组取**面积最大**的那个（外框；内圈玻璃边界是它的子集）；
  * 输出按「左上、右上、右下、左下」排序，float 像素坐标。

已知边界：96.9% 的 truth 合格窗能被某个轮廓四边形覆盖（IoU≥0.5），角点误差中位 0.90 px、
p90 6.9 px；少量失败来自斜视（corner view）或轮廓落在内圈。详见 eval/wlab/glass_quads_eval.json。
"""
from __future__ import annotations

import os

import cv2
import numpy as np

# 轮廓提取参数（90 对静态图实验定下来的）
THRESHOLDS = (40, 54, 70, 81, 95, 104, 120, 129, 150, 170, 190)
CANNY = ((15, 45),)  # 2026-12-27 夜：测试仅1组
MIN_AREA = 900.0        # 轮廓面积下限 px^2
EPS_FACTOR = 0.014      # approxPolyDP 因子（周长比例）
MARGIN = 7.0            # 角点距图边最少 px（与宿主 _check_quad 的 7 一致）
MIN_EDGE = 12.0         # 最短边 px（WindowConfig.min_edge_px 默认）
CLUSTER_IOU = 0.5       # 同一格候选的聚类阈值
EXPAND_PX = 0.5         # 轮廓落在抗锯齿边内沿 → 沿中心径向外扩 0.5 px（2026-12-25 实验）


def _quads_from_mask(mask: np.ndarray, w: int, h: int) -> list:
    out = []
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c, oriented=True)
        if abs(area) < MIN_AREA:
            continue
        q = cv2.approxPolyDP(c, EPS_FACTOR * cv2.arcLength(c, True), True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        q = q.reshape(4, 2).astype(np.float32)
        if np.min(q) < MARGIN or np.any(q >= [w - MARGIN, h - MARGIN]):
            continue
        out.append(q)
    return out


def raw_quads_tagged(gray: np.ndarray) -> list:
    """多档阈值 + Canny 的全部 4 点凸四边形候选 → [(quad, tag), ...]。

    tag：阈值候选 = 该候选的来源阈值（40/54/.../190）；Canny 候选 = None。
    （2026-12-28 晚：原先只记 is_threshold 布尔，选集无法区分阈值层；改为保留阈值数值。）
    """
    h, w = gray.shape
    qs = []
    for t in THRESHOLDS:
        m = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)[1]
        qs.extend((q, t) for q in _quads_from_mask(m, w, h))
    for lo, hi in CANNY:
        m = cv2.Canny(gray, lo, hi)
        qs.extend((q, None) for q in _quads_from_mask(m, w, h))
    return qs


def raw_quads(gray: np.ndarray) -> list:
    """多档阈值 + Canny 的全部 4 点凸四边形候选（未聚类、未排序；不含来源标签）。"""
    return [q for q, _ in raw_quads_tagged(gray)]


def poly_iou(a, b) -> float:
    """两个四边形的 IoU（凸多边形相交面积）。"""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    inter = cv2.intersectConvexConvex(a, b)[0]
    if inter <= 0:
        return 0.0
    ua = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / ua) if ua > 0 else 0.0


def normalize_order(q) -> np.ndarray:
    """把四边形排成 左上、右上、右下、左下（与宿主 _provided_corners 的约定一致）。

    宿主的判据（session._provided_corners）：
        q[0,0] + q[3,0] < q[1,0] + q[2,0]   # 左边两点 x 和 < 右边两点
        q[0,1] + q[1,1] < q[2,1] + q[3,1]   # 上边两点 y 和 < 下边两点
    对斜视梯形，最小 x+y 的点不一定是宿主要求的「左上」，所以这里直接遍历 4 个循环移位、
    两个方向，选满足上面两条且为凸（turns>0）的那一种排列；都不满足就原样返回（会被 valid 拒）。
    """
    q = np.asarray(q, dtype=np.float64).reshape(4, 2)
    cand = []
    for seq in (q, q[::-1]):
        for r in range(4):
            t = np.roll(seq, -r, axis=0)
            e = np.roll(t, -1, axis=0) - t
            turns = e[:, 0] * np.roll(e[:, 1], -1) - e[:, 1] * np.roll(e[:, 0], -1)
            if np.any(turns <= 0):
                continue
            if t[0, 0] + t[3, 0] < t[1, 0] + t[2, 0] and t[0, 1] + t[1, 1] < t[2, 1] + t[3, 1]:
                cand.append(t)
    if not cand:
        return q.copy()
    # 多条排列都满足宿主的和式条件时，取「左上角 x+y 最小」的那条（与 truth 的 TL 约定一致）
    return min(cand, key=lambda t: float(t[0, 0] + t[0, 1]))


def quad_valid(q: np.ndarray, w: int, h: int, margin: float = MARGIN,
               min_edge: float = MIN_EDGE) -> bool:
    """与宿主 tracker._check_quad / session._provided_corners 等价的几何自检。"""
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        return False
    if np.any(q < margin) or np.any(q > [w - 1 - margin, h - 1 - margin]):
        return False
    e = np.roll(q, -1, axis=0) - q
    turns = e[:, 0] * np.roll(e[:, 1], -1) - e[:, 1] * np.roll(e[:, 0], -1)
    if np.any(turns <= 0):
        return False
    if np.min(np.linalg.norm(e, axis=1)) < min_edge:
        return False
    # 角序：左侧 x 和 < 右侧；上侧 y 和 < 下侧（与宿主 _provided_corners 一致）
    if q[0, 0] + q[3, 0] >= q[1, 0] + q[2, 0] or q[0, 1] + q[1, 1] >= q[2, 1] + q[3, 1]:
        return False
    return True


def cluster_max_area(qs: list, thr: float = CLUSTER_IOU) -> list:
    """按 IoU≥thr 聚类（贪心），每组取面积最大的四边形（无来源标签的简化版）。"""
    return cluster_pick([(q, True) for q in qs], thr)


def cluster_pick(qs_tagged: list, thr: float = CLUSTER_IOU) -> list:
    """按 IoU≥thr 聚类（贪心）；每组**优先最低阈值层**（阈值最小的一档），该层内取面积最大；
    没有阈值成员时才用 Canny 成员（Canny 只补阈值看不到的窗）。

    2026-12-28 晚（旧静态 small 选集修复）：原先组内跨阈值「取面积最大」——small 视图中
    高阈值会把窗框外侧的浅灰过渡带一起圈进来（t190 面积 39729、误差 6.47 px），而最低阈值
    t40 的面积 35960、误差 0.61 px 被丢掉。改为最低阈值层优先后，405 匹配窗中位 0.64、P95 6.51→3.6
    左右；再叠加下方外沿实测（refine_outer_edges）→ P95 1.64。
    """
    clusters = []
    for q, k in qs_tagged:
        placed = False
        for cl in clusters:
            if poly_iou(cl[0][0], q) >= thr:
                cl.append((q, k))
                placed = True
                break
        if not placed:
            clusters.append([(q, k)])
    picks = []
    for cl in clusters:
        tk = [(q, k) for q, k in cl if k is not None]
        if tk:
            tmin = min(k for q, k in tk)
            cand = [q for q, k in tk if k == tmin]
        else:
            cand = [q for q, k in cl]
        picks.append(max(cand, key=lambda x: float(cv2.contourArea(np.asarray(x, np.float32)))))
    return picks


def expand_radial(q, d: float = EXPAND_PX) -> np.ndarray:
    """沿「从质心向外」方向整体外扩 d px（阈值轮廓在抗锯齿外沿的内侧 → 小外扩让角点回中）。"""
    q = np.asarray(q, float)
    if abs(d) < 1e-9:
        return q
    c = q.mean(axis=0)
    v = q - c
    r = np.sqrt(np.mean(v[:, 0] ** 2 + v[:, 1] ** 2))
    return c + v * (1.0 + d / max(r, 1e-6))


def quad_bbox(q) -> list:
    q = np.asarray(q, float)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def bbox_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


# ---- 选中窗格的放宽兜底（2026-12-27 Unity composite-5m）--------------------------
# 相机横移后玻璃上的亮反光与右竖框粘连，二值轮廓出现缺口 → 0.014 近似得到 6–11 点、
# 四点近似失败，该帧主窗候选整体消失。基础路径（extract_quads）保持不动以保证静态 90 对
# 评测不回归（全局放宽 epsilon 实测会让覆盖 405→398、P95 6.51→7.60）；只有插件发现
# 「选中的窗格没有形状一致的候选」时才调用这里的 relaxed_quads 重新找同一个窗格。
EPS_FACTORS_RELAXED = (0.018, 0.022, 0.026, 0.030, 0.036, 0.040)
RELAX_AREA_RATIO = (0.92, 1.08)


def _quads_from_mask_relaxed(mask: np.ndarray, w: int, h: int) -> list:
    out = []
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c, oriented=True)
        if abs(area) < MIN_AREA:
            continue
        per = cv2.arcLength(c, True)
        for eps in EPS_FACTORS_RELAXED:
            q = cv2.approxPolyDP(c, eps * per, True)
            if len(q) != 4 or not cv2.isContourConvex(q):
                continue
            q = q.reshape(4, 2).astype(np.float32)
            if np.min(q) < MARGIN or np.any(q >= [w - MARGIN, h - MARGIN]):
                continue
            # 近似四边形必须保留原轮廓面积（±8%），否则可能是把 L 形/合并多格的轮廓硬压成矩形
            qa = abs(float(cv2.contourArea(q)))
            if not (RELAX_AREA_RATIO[0] * abs(area) <= qa <= RELAX_AREA_RATIO[1] * abs(area)):
                continue
            out.append(q)
            break
    return out


def complete_br(q, height, min_change: float = 10.0) -> np.ndarray:
    """透视补齐右下角（BR）：当检测到的 BR 明显偏离矩形透视约束时，用 TL/TR/BL + 地平线推出。

    2026-12-28（文豪反馈 + Unity 玻璃中面真值）：composite-5m 的右下角被底框/反光遮住，
    contour 给出的 BR 比玻璃中面投影高约 14–15 px，而 TL/TR/BL 均在 1–3 px 内；所有 raw 候选
    都没有 BR 正确的（不是选集问题）。对「竖直边保持竖直（零滚转）」的相机，水平边延长线交于
    地平线 y=cy（主点行）；用零滚转近似 cy=height/2：顶边 TL→TR 与 y=cy 交于水平消失点 VP，
    底边必过 BL 与 VP，与右竖边 x=TR.x 的交点即 BR。
    只在 |预测−检测| > max(min_change, 10 px) 时替换（否则保持检测值）；替换后仍须过 quad_valid。
    静态 90 对（旧外框真值）实测：门控 10 px 时覆盖/误差完全不变；Unity composite 25 帧
    平均角点误差中位 5.59→2.32 px（P95 5.92→2.68）。
    """
    q = np.asarray(q, float)
    TL, TR, BR, BL = q
    cy = float(height) / 2.0
    dy = TR[1] - TL[1]
    dx = TR[0] - TL[0]
    if abs(dy) < 1e-6:
        return q
    xvp = TL[0] + (cy - TL[1]) * dx / dy
    if abs(xvp - BL[0]) < 1e-6:
        return q
    yb = BL[1] + (TR[0] - BL[0]) * (cy - BL[1]) / (xvp - BL[0])
    if not (0.0 < yb < float(height)):
        return q
    if abs(yb - BR[1]) <= max(min_change, 10.0):
        return q
    q2 = q.copy()
    q2[2, 1] = yb
    return q2


# ===== 外沿实测（2026-12-28 晚）：沿每条边外法线测黑框带宽 → 把内沿四边形推到黑框外沿 =====
# 旧静态 corner/grid 的轮廓常落在「玻璃→黑框」内沿，truth（frame_outer）在暗带外沿。
# 触发条件（1620 条边统计）：本缘是亮→暗下降段（g(-1)-g(0)、g(-2)-g(0) ≥ OUTER_T1）、
# 紧邻窄暗带（内侧最亮 − 暗槽 ≥ OUTER_INNER_MIN）、暗槽→亮边宽度 ≤ OUTER_MAX_WIDTH、
# 亮起幅度 ≥ OUTER_MIN_RISE、且位移 ≤ OUTER_CROSS_MAX（排除相邻窗格暗框/玻璃的误触发）。
# 命中 ≥2 条边时用已触发边位移中位数补齐被暗色相邻框遮住的边；只命中 1 条时不补。
OUTER_T1 = 6.0
OUTER_INNER_MIN = 10.0
OUTER_DARK_MARGIN = 15.0
OUTER_MAX_WIDTH = 5.5
OUTER_MIN_RISE = 15.0
OUTER_CROSS_MAX = 6.2
OUTER_FILL_MIN = 2
_OUTER_DS = np.arange(-6.0, 15.0 + 1e-9, 0.25)

# 救援专用凸包后备（2026-12-28 晚）：只供 inspection._rescue_selected 在选中轨本轮缺候选时调用，
# **不进入默认候选池**（默认池里加入凸包候选会多出合并/重复框，扰动宿主选窗与编号）。
# 对「原始 approx 不是 4 点凸四边形」的暗区轮廓取凸包再拟合 4 点四边形（J1 124–138 目标格 t40–t81
# 为 5–9 顶点/非凸）。面积须与暗区基本相同（0.90–1.15×），防把 L 形/合并格硬压成矩形。
HULL_EPS_FACTORS = (0.02, 0.03, 0.04, 0.05, 0.06)
HULL_AREA_RATIO = (0.90, 1.15)


def _hull_quads_from_mask(mask: np.ndarray, w: int, h: int) -> list:
    out = []
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c, oriented=True)
        if abs(area) < MIN_AREA:
            continue
        q = cv2.approxPolyDP(c, EPS_FACTOR * cv2.arcLength(c, True), True)
        if len(q) == 4 and cv2.isContourConvex(q):
            continue                       # 常规路径已覆盖，不重复生成
        hull = cv2.convexHull(c)
        hp = cv2.arcLength(hull, True)
        for eps in HULL_EPS_FACTORS:
            qh = cv2.approxPolyDP(hull, eps * hp, True)
            if len(qh) != 4 or not cv2.isContourConvex(qh):
                continue
            qh = qh.reshape(4, 2).astype(np.float32)
            if np.min(qh) < MARGIN or np.any(qh >= [w - MARGIN, h - MARGIN]):
                continue
            qa = abs(float(cv2.contourArea(qh)))
            if not (HULL_AREA_RATIO[0] * abs(area) <= qa <= HULL_AREA_RATIO[1] * abs(area)):
                continue
            out.append(qh)
            break
    return out


def hull_quads(gray_bgr: np.ndarray, boxes=None, box_iou_min: float = 0.3) -> list:
    """救援专用候选：非凸/多顶点暗区轮廓 → 凸包拟合 4 点四边形（默认候选池不用）。
    返回与 relaxed_quads 同结构 [dict(polygon, box, area, tag), ...]；仍受 YOLO 框门控。"""
    bgr = np.asarray(gray_bgr)
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = []
    for t in THRESHOLDS:
        m = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)[1]
        for q in _hull_quads_from_mask(m, w, h):
            qq = normalize_order(q)
            if not quad_valid(qq, w, h):
                continue
            qq = expand_radial(qq, EXPAND_PX)
            qq = complete_br(qq, h)
            if not quad_valid(qq, w, h):
                continue
            bb = quad_bbox(qq)
            if boxes is not None and not any(bbox_iou(bb, b) >= box_iou_min for b in boxes):
                continue
            out.append(dict(polygon=qq.tolist(), box=bb, area=float(cv2.contourArea(qq.astype(np.float32))), tag=t))
    return out


def _outer_profile(gray, p0, p1, n):
    """沿边（取中间 12%–88%）在每条外法线距离 d∈[-6,15] 上采样灰度的中位数 → 1D 剖面。"""
    L = float(np.linalg.norm(np.asarray(p1, float) - np.asarray(p0, float)))
    ts = np.linspace(0.12, 0.88, max(12, int(L)))
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    xs = p0[0] + (p1[0] - p0[0]) * ts[:, None] + n[0] * _OUTER_DS[None, :]
    ys = p0[1] + (p1[1] - p0[1]) * ts[:, None] + n[1] * _OUTER_DS[None, :]
    h, w = gray.shape
    xs = np.clip(xs, 0, w - 1.001); ys = np.clip(ys, 0, h - 1.001)
    x0 = xs.astype(int); y0 = ys.astype(int); fx = xs - x0; fy = ys - y0
    vals = (gray[y0, x0] * (1 - fx) * (1 - fy) + gray[y0, x0 + 1] * fx * (1 - fy)
            + gray[y0 + 1, x0] * (1 - fx) * fy + gray[y0 + 1, x0 + 1] * fx * fy)
    return np.median(vals, axis=0)


def outer_edge_shift(prof):
    """由 1D 灰度剖面（d 从 -6 到 15，步长 0.25）判断该边是否从内沿外扩，返回位移 px（0=不动）。"""
    g = lambda d: float(np.interp(d, _OUTER_DS, prof))
    gm3, gm2, gm1, g0 = g(-3.0), g(-2.0), g(-1.0), g(0.0)
    inner = max(gm3, gm2, gm1)
    cand = np.arange(0.25, 3.01, 0.25)
    m, dm = min(((g(d), d) for d in cand), key=lambda x: x[0])
    if not (gm1 - g0 >= OUTER_T1 and gm2 - g0 >= OUTER_T1):
        return 0.0
    if inner - m < OUTER_INNER_MIN:
        return 0.0
    level = m + OUTER_DARK_MARGIN
    d = dm
    while d < 14.0 and g(d) < level:
        d += 0.25
    if d >= 13.9 or (d - dm) > OUTER_MAX_WIDTH:
        return 0.0
    post = max(g(dd) for dd in np.arange(d, min(15.0, d + 4.0) + 1e-9, 0.25))
    if post - m < OUTER_MIN_RISE:
        return 0.0
    gp, gc = g(d - 0.25), g(d)
    cross = (d - 0.25) + 0.25 * (level - gp) / max(gc - gp, 1e-6)
    if cross <= 0.0 or cross > OUTER_CROSS_MAX:
        return 0.0
    return float(cross)


def _expand_quad_edges(dp, shifts):
    """把每条边沿其外法线平移 shifts[ei] px，新四角 = 相邻两条平移后直线的交点。"""
    dp = np.asarray(dp, float); C = dp.mean(0); lines = []
    for ei, (a, b) in enumerate(((0, 1), (1, 2), (2, 3), (3, 0))):
        n = (dp[a] + dp[b]) / 2.0 - C
        n = n / max(np.linalg.norm(n), 1e-9)
        lines.append((dp[a] + n * shifts[ei], dp[b] + n * shifts[ei]))
    out = []
    for ci in range(4):
        (p1, p2), (p3, p4) = lines[(ci - 1) % 4], lines[ci]
        den = (p1[0] - p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] - p4[0])
        if abs(den) < 1e-9:
            out.append(dp[ci]); continue
        px = ((p1[0] * p2[1] - p1[1] * p2[0]) * (p3[0] - p4[0]) - (p1[0] - p2[0]) * (p3[0] * p4[1] - p3[1] * p4[0])) / den
        py = ((p1[0] * p2[1] - p1[1] * p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] * p4[1] - p3[1] * p4[0])) / den
        out.append(np.array([px, py], float))
    return np.array(out)


def refine_outer_edges(gray, quad, w, h):
    """对一个已通过校验的四角做「内沿→黑框外沿」实测修正；无触发或修正后非法则原样返回。"""
    dp = np.asarray(quad, float)
    if dp.shape != (4, 2):
        return dp
    C = dp.mean(0); shifts = []
    for ei, (a, b) in enumerate(((0, 1), (1, 2), (2, 3), (3, 0))):
        n = (dp[a] + dp[b]) / 2.0 - C
        n = n / max(np.linalg.norm(n), 1e-9)
        shifts.append(outer_edge_shift(_outer_profile(gray, dp[a], dp[b], n)))
    shifts = np.array(shifts); tr = shifts > 0
    if not tr.any():
        return dp
    if tr.sum() >= OUTER_FILL_MIN:
        s = np.where(tr, shifts, float(np.median(shifts[tr])))
    else:
        s = shifts
    q = _expand_quad_edges(dp, s)
    if not quad_valid(q, w, h):
        return dp
    return q


# ===== LSD 线段四边拟合（2026-12-29，J4 局部轮廓 → 完整同格四角；最终方案：默认开启）=====
# 2026-12-29 晚定案：默认执行保守 refit（门控：候选<支持框0.8×、拟合后0.9–1.6×框）；
# 需要排障回退时设 GLASS_LSD_REFIT=0。静态 405/420、P95 1.64 与 Unity 回放 DONE 均不变。
# 文豪 2026-12-29 反馈：在选中格只有局部轮廓时，用 LSD 长线段拟合四边并求交点；沿用同一组实体边界，
# 右侧多竖线/内外沿有歧义时保留缺测。本函数只在「原候选是局部轮廓」时把候选扩展为完整四边形
# （不新增候选、不改默认候选池）；只有同时满足极性/覆盖/包含/面积比门控才替换。
LSD_REFIT = os.environ.get("GLASS_LSD_REFIT", "1") not in ("0", "", "false", "False")
_LSD_DET = None
_LSD_LAST = {"ref": None, "segs": None}


def _lsd_segs(gray_f):
    global _LSD_DET
    try:
        # 2026-12-29 晚（文豪要求）：每帧复用 LSD 线段——同一个 gray_f 对象只检测一次，
        # extract_quads 的多个候选 refit 与 hint-box 补角共用。
        if _LSD_LAST["ref"] is gray_f and _LSD_LAST["segs"] is not None:
            return _LSD_LAST["segs"]
        if _LSD_DET is None:
            _LSD_DET = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        s = _LSD_DET.detect(gray_f.astype(np.uint8))[0]
        segs = s.reshape(-1, 4) if s is not None else np.zeros((0, 4))
        _LSD_LAST["ref"] = gray_f; _LSD_LAST["segs"] = segs
        return segs
    except Exception:
        return np.zeros((0, 4))


def _lsd_bil(g, x, y):
    h, w = g.shape
    x = float(np.clip(x, 0, w - 1.001)); y = float(np.clip(y, 0, h - 1.001))
    x0 = int(x); y0 = int(y); fx = x - x0; fy = y - y0
    return float(g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x0 + 1] * fx * (1 - fy)
                 + g[y0 + 1, x0] * (1 - fx) * fy + g[y0 + 1, x0 + 1] * fx * fy)


def _lsd_line(xa, ya, xb, yb):
    a = ya - yb; b = xb - xa; c = -(a * xa + b * ya); n = np.hypot(a, b)
    return np.array([a / n, b / n, c / n])


def _lsd_at_x(l, y):
    return -(l[1] * y + l[2]) / l[0] if abs(l[0]) > 1e-9 else None


def _lsd_at_y(l, x):
    return -(l[0] * x + l[2]) / l[1] if abs(l[1]) > 1e-9 else None


def _lsd_partial_to_quad(gray_f, Q, box=None):
    """由局部轮廓 Q 向外找同格实体边界的 LSD 长线段（左/右/上用梯度极性：向外变暗；
    底部反光与窗框同灰，按 Q 下方最近横线+覆盖）；求交点得完整四边形。找不到返回 None。

    box: 可选支持框 [x0,y0,x1,y1]（YOLO 框/宿主 hint）。给了就按“离支持框四边最近”选线，
    避免把 Q 底部内部的反光横线当成窗框底边（2026-12-29 晚）；不给则保持旧的“离 Q 最近”。"""
    Q = np.asarray(Q, float)
    qx0, qy0, qx1, qy1 = Q[:, 0].min(), Q[:, 1].min(), Q[:, 0].max(), Q[:, 1].max()
    xs = np.linspace(qx0, qx1, 9); ys = np.linspace(qy0, qy1, 9)
    xmid = (qx0 + qx1) / 2.0; ymid = (qy0 + qy1) / 2.0
    segs = _lsd_segs(gray_f)
    V = []; H = []
    for xa, ya, xb, yb in segs:
        L = float(np.hypot(xb - xa, yb - ya)); mx = (xa + xb) / 2.0; my = (ya + yb) / 2.0
        if not (qx0 - 90 <= mx <= qx1 + 90 and qy0 - 90 <= my <= qy1 + 90):
            continue
        ang = np.degrees(np.arctan2(yb - ya, xb - xa))
        if box is not None:
            # 2026-12-29 晚：只有「支持框引导」模式才做角度归一化（Q=框/宿主 hint；LSD 端点方向任意，
            # 近水平线可能 ±167–180°）。自动 Q 路径保持旧的 abs(ang) 判定：否则新增的近水平内部反光线
            # 会改变“离 Q 最近”的选线（实测 J4 seq22/26 退回局部、J1 seq38 掉出命中）。
            ang = ((ang + 90.0) % 180.0) - 90.0
        if 72 <= abs(ang) <= 108 and L >= 45:
            V.append((_lsd_line(xa, ya, xb, yb), L))
        elif abs(ang) <= 18 and L >= 22:
            H.append((_lsd_line(xa, ya, xb, yb), L))
    VL = []; VR = []; HT = []; HB = []
    bx0 = by0 = bx1 = by1 = None
    if box is not None:
        bx0, by0, bx1, by1 = [float(v) for v in box]
    for l, L in V:
        x = _lsd_at_x(l, ymid)
        if x is None or not (0 <= x < 960): continue
        gl = gr = n = 0.0
        for y in ys:
            xx = _lsd_at_x(l, y)
            if xx is None: continue
            gl += _lsd_bil(gray_f, xx - 6, y); gr += _lsd_bil(gray_f, xx + 6, y); n += 1
        if not n: continue
        gl /= n; gr /= n
        if gl - gr > 15 and gl > 55:
            if bx0 is not None:
                VL.append((abs(x - bx0), l)); VR.append((abs(x - bx1), l))
            else:
                if x <= qx0 + 4: VL.append((qx0 - x, l))
                if x >= qx1 - 4: VR.append((x - qx1, l))
    for l, L in H:
        y = _lsd_at_y(l, xmid)
        if y is None or not (0 <= y < 540): continue
        gt = gb = n = 0.0
        for x in xs:
            yy = _lsd_at_y(l, x)
            if yy is None: continue
            gt += _lsd_bil(gray_f, x, yy - 6); gb += _lsd_bil(gray_f, x, yy + 6); n += 1
        if not n: continue
        gt /= n; gb /= n
        if by0 is not None:
            if gt - gb > 15 and gt > 60: HT.append((abs(y - by0), l))
            if gb > 55: HB.append((abs(y - by1), l))
        else:
            if y <= qy0 + 12 and gt - gb > 15 and gt > 60: HT.append((qy0 - y, l))
            if y >= qy1 - 6 and gb > 55: HB.append((y - qy1, l))
    if not (VL and VR and HT and HB):
        return None
    lL = min(VL, key=lambda t: t[0])[1]; lR = min(VR, key=lambda t: t[0])[1]
    lT = min(HT, key=lambda t: t[0])[1]; lB = min(HB, key=lambda t: t[0])[1]
    pts = []
    for va, vb in ((lL, lT), (lR, lT), (lR, lB), (lL, lB)):
        p = np.cross(va, vb)
        if abs(p[2]) < 1e-9: return None
        pts.append(p[:2] / p[2])
    quad = np.array(pts, float)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad.astype(np.float32)):
        return None
    return quad


def lsd_refit_quad(gray_f, quad, w, h, box=None):
    """把局部轮廓候选扩展为完整同格四角；仅在明确是局部轮廓（面积比≥1.22 且 Q 被包含）
    且通过 quad_valid 时返回新四边形，否则 None。"""
    Q = np.asarray(quad, float)
    if Q.shape != (4, 2): return None
    q2 = _lsd_partial_to_quad(gray_f, Q, box=box)
    if q2 is None: return None
    qa = abs(float(cv2.contourArea(Q.astype(np.float32))))
    q2a = abs(float(cv2.contourArea(q2.astype(np.float32))))
    if qa < 1000 or not (1.22 * qa <= q2a <= 3.2 * qa): return None
    inter = cv2.intersectConvexConvex(Q.astype(np.float32), q2.astype(np.float32))[0]
    if inter < 0.93 * qa: return None
    if not quad_valid(q2, w, h): return None
    return q2


# 2026-12-29 晚：宿主 hint-box（目标 YOLO 框/点击框）路径——框本身当种子 Q，按支持框四边选线 +
# 角度归一化。离线 J4 种子实验 27/27 成功（IoU 中位 .94+）；未接入默认候选池，供后续宿主给 hint 时用。
def lsd_box_to_quad(gray_f, box, w, h):
    """由目标框（hint box）直接拟合该格完整四角。返回 quad 或 None（找不到/越界/面积异常）。"""
    try:
        x0, y0, x1, y1 = [float(v) for v in box]
    except Exception:
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    Q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    q2 = _lsd_partial_to_quad(gray_f, Q, box=box)
    if q2 is None or not quad_valid(q2, w, h):
        return None
    ba = (x1 - x0) * (y1 - y0)
    qa = abs(float(cv2.contourArea(q2.astype(np.float32))))
    if not (0.5 * ba <= qa <= 2.0 * ba):
        return None
    return q2


# 2026-12-29 晚（收紧触发门控）：只有「候选明显小于支持它的 YOLO 框」才视为局部轮廓、才做 LSD 扩展。
# 诊断：J4 四帧 Q/框 = 0.54–0.69（局部轮廓，该扩）；J1 seq2 Q/框 = 1.64 且 Q→truth IoU .954（本来就好的
# 整格候选，不该被改坏 → 改后 IoU .499）。阈值 0.8 在两组之间留足余量；无框（boxes 为空/None）时保守跳过。
LSD_REFIT_MAX_BOX_FRAC = float(os.environ.get("GLASS_LSD_REFIT_MAX_FRAC", "0.8"))
# 2026-12-29 晚（第二步收紧）：拟合结果必须和支持框同一量级（J4 拟合后/框 = 1.06–1.17）。
# J1 seq9 的 YOLO 框覆盖多格（29161 px²）而候选只有 10364，预门控通过但拟合结果 21342=0.73×框、
# 指向邻格外沿（直接改坏目标候选 .950→.467，多出 W004）→ 这类“框与目标不是同一格”的情况保留缺测。
# J1 seq2 若只看面积会拟合到 3.2×框（=跨格合并）→ 同样拒绝。下界 0.9 离 J4 最小 1.06 有余量；
# 上界 1.6 与 _lsd_partial_to_quad 的 Q 面积比上限同向（保守），只接受“补成与框同尺度的一格”。
LSD_REFIT_BOX_SCALE_MIN = float(os.environ.get("GLASS_LSD_REFIT_BOX_SCALE_MIN", "0.9"))
LSD_REFIT_BOX_SCALE_MAX = float(os.environ.get("GLASS_LSD_REFIT_BOX_SCALE_MAX", "1.6"))


def lsd_refit_support_box(o, boxes):
    """返回与候选 bbox IoU 最大的支持框（面积>0），无则 None。"""
    if not boxes:
        return None
    bb = o["box"]
    best = None; best_iou = 0.0
    for b in boxes:
        iou = bbox_iou(bb, b)
        if iou > best_iou:
            best_iou = iou; best = b
    if best is None or best_iou <= 0.0:
        return None
    if (best[2] - best[0]) * (best[3] - best[1]) <= 0.0:
        return None
    return best


def lsd_refit_gate(o, boxes, q2_area=None):
    """LSD refit 门控（纯函数，便于单测）。返回 (allowed, box_area)。
    q2_area=None：只查入口（候选面积 < 支持框×0.8）；q2_area 给定：再查出口（拟合结果与框同尺度 0.9–1.6×）。"""
    sb = lsd_refit_support_box(o, boxes)
    if sb is None:
        return False, 0.0
    ba = (sb[2] - sb[0]) * (sb[3] - sb[1])
    if ba <= 0.0:
        return False, 0.0
    if float(o.get("area", 0.0)) >= LSD_REFIT_MAX_BOX_FRAC * ba:
        return False, ba
    if q2_area is not None and not (LSD_REFIT_BOX_SCALE_MIN * ba <= q2_area <= LSD_REFIT_BOX_SCALE_MAX * ba):
        return False, ba
    return True, ba


def relaxed_quads(gray_bgr: np.ndarray, boxes=None, box_iou_min: float = 0.3) -> list:
    """放宽 epsilon 的阈值轮廓候选（只供插件在选中窗格缺候选时兜底，静态主路径不用）。"""
    bgr = np.asarray(gray_bgr)
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = []
    for t in THRESHOLDS:
        m = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)[1]
        for q in _quads_from_mask_relaxed(m, w, h):
            qq = normalize_order(q)
            if not quad_valid(qq, w, h):
                continue
            qq = expand_radial(qq, EXPAND_PX)
            qq = complete_br(qq, h)
            if not quad_valid(qq, w, h):
                continue
            bb = quad_bbox(qq)
            if boxes is not None and not any(bbox_iou(bb, b) >= box_iou_min for b in boxes):
                continue
            out.append(dict(polygon=qq.tolist(), box=bb, area=float(cv2.contourArea(qq.astype(np.float32)))))
    return out


def prepare_tagged(gray: np.ndarray, w: int, h: int) -> tuple:
    """raw_quads_tagged + 排序/几何自检一次算好 → (tagged, [(normalized_valid_quad, is_threshold), ...])。

    2026-12-27 夜（时延优化）：observe 里 extract_quads 与本插件的 _stabilize_selected 原先各自
    调用一次 raw_quads_tagged（多档阈值+Canny 轮廓，约占 observe 的 1/3 时间）。两者用同一份
    (gray, w, h) 时结果相同，这里提供一次算好、两处复用的接口；行为不变。
    """
    tagged = raw_quads_tagged(gray)
    nl = []
    for q, k in tagged:
        qq = normalize_order(q)
        if quad_valid(qq, w, h):
            nl.append((qq, k))
    return tagged, nl


def extract_quads(gray_bgr: np.ndarray, boxes=None, box_iou_min: float = 0.3, prepared=None, gray_f=None) -> list:
    """主入口：BGR 图 → 候选四边形列表（已排序、已校验）。

    boxes: 可选 YOLO 框 [[x1,y1,x2,y2], ...]（用于门控：四边形 bbox 与某框 IoU≥box_iou_min 才留）。
    返回 [dict(polygon=[[x,y]*4], box=[x1,y1,x2,y2], area=float), ...]。
    """
    bgr = np.asarray(gray_bgr)
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("left_bgr 须为 HxWx3 uint8 BGR")
    h, w = bgr.shape[:2]
    if prepared is None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        tagged, nl = prepare_tagged(gray, w, h)
    else:
        tagged, nl = prepared
    picks = cluster_pick(nl)
    out = []
    for q in picks:
        q = expand_radial(q, EXPAND_PX)
        q = complete_br(q, h)
        if not quad_valid(q, w, h):
            continue
        bb = quad_bbox(q)
        if boxes is not None:
            if not any(bbox_iou(bb, b) >= box_iou_min for b in boxes):
                continue
        out.append(dict(polygon=q.tolist(), box=bb, area=float(cv2.contourArea(q.astype(np.float32)))))

    # 2026-12-25（端到端发现）：剔除「合并多格」的大四边形 —— 一个框里含 ≥2 个更小的候选
    #   否则宿主 session._reidentify 会看到「附近有多个候选」→ HOLD ambiguous_or_missing
    #   （实测 cloud-50 的 W004 盖住 3 格，与选中的 W003 框 IoU 0.32≥0.25 → 不唯一）。
    if len(out) >= 2:
        ctr = [((o["box"][0] + o["box"][2]) * 0.5, (o["box"][1] + o["box"][3]) * 0.5) for o in out]
        keep = []
        for i, o in enumerate(out):
            inside = 0
            inside_area = 0.0
            for j, p in enumerate(out):
                if i == j or p["area"] >= 0.8 * o["area"]:
                    continue
                if cv2.pointPolygonTest(np.asarray(o["polygon"], np.float32),
                                        (float(ctr[j][0]), float(ctr[j][1])), False) >= 0:
                    inside += 1
                    inside_area += p["area"]
            # 合并框：里面 ≥2 个更小的候选，且它们面积和 ≥ 外框面积的一半（是真的铺满多格）
            if inside < 2 or inside_area < 0.5 * o["area"]:
                keep.append(o)
        out = keep
    # 2026-12-28 晚：外沿实测修正（默认开启）。旧静态 90 对默认路径：median 0.61→0.61、P95 6.51→1.64，
    # 覆盖 405/420、合并 0/552 不变；只对「内沿落在玻璃/黑框交界」的候选有位移，其余原样。
    if out:
        if gray_f is None:
            gray_f = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for o in out:
            q = refine_outer_edges(gray_f, np.asarray(o["polygon"], float), w, h)
            if q is not None:
                o["polygon"] = q.tolist()
                o["box"] = quad_bbox(q)
                o["area"] = float(cv2.contourArea(q.astype(np.float32)))
        if LSD_REFIT:                     # 2026-12-29：J4 局部轮廓 → LSD 线段四边拟合（最终默认开）
            for o in out:
                # 收紧门控：仅当候选面积 < 支持框面积×0.8（明确是局部轮廓）才扩；整格候选保持原样。
                allowed, box_area = lsd_refit_gate(o, boxes)
                if not allowed:
                    continue
                q2 = lsd_refit_quad(gray_f, np.asarray(o["polygon"], float), w, h)
                if q2 is not None:
                    q2_area = float(cv2.contourArea(q2.astype(np.float32)))
                    if not lsd_refit_gate(o, boxes, q2_area)[0]:
                        continue
                    o["polygon"] = q2.tolist()
                    o["box"] = quad_bbox(q2)
                    o["area"] = q2_area
    return out
