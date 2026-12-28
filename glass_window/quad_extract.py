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
# 2026-12-28 晚（J1 124–138 断检）：近四边形暗区的原始 approx 为 5–9 顶点或非凸时，
# 取凸包再拟合 4 点四边形；四边形面积须与暗区面积基本一致（防把 L 形/合并格硬压成矩形）。
HULL_EPS_FACTORS = (0.02, 0.03, 0.04, 0.05, 0.06)
HULL_AREA_RATIO = (0.90, 1.15)
# 默认关闭（实验）：开启后 J1 124–138 等非凸暗区可被找回，但会多出合并/重复候选，
# 当前会扰动宿主选窗与编号（Unity composite 官方回放 25 行 DONE → 8 行 HOLD）。
# 仅用于离线诊断/复现，勿在联调/实机开启。开启：GLASS_HULL_FALLBACK=1
HULL_FALLBACK = os.environ.get("GLASS_HULL_FALLBACK", "0") not in ("0", "", "false", "False")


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


def _hull_quads_from_mask(mask: np.ndarray, w: int, h: int) -> list:
    """2026-12-28 晚（J1 124–138 断检）：对「原始近似不是 4 点凸四边形」的暗区轮廓，
    取凸包再拟合 4 点四边形（J1 目标格 t40–t81 为 5–9 顶点/非凸）。面积须与暗区基本一致。"""
    out = []
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c, oriented=True)
        if abs(area) < MIN_AREA:
            continue
        q = cv2.approxPolyDP(c, EPS_FACTOR * cv2.arcLength(c, True), True)
        if len(q) == 4 and cv2.isContourConvex(q):
            continue                      # 常规路径已覆盖，不重复生成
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
        if HULL_FALLBACK:
            qs.extend((q, "h%d" % t) for q in _hull_quads_from_mask(m, w, h))
    for lo, hi in CANNY:
        m = cv2.Canny(gray, lo, hi)
        qs.extend((q, None) for q in _quads_from_mask(m, w, h))
        if HULL_FALLBACK:
            qs.extend((q, "hc") for q in _hull_quads_from_mask(m, w, h))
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


def cluster_pick(qs_tagged: list, thr: float = CLUSTER_IOU, return_tags: bool = False) -> list:
    """按 IoU≥thr 聚类（贪心）；每组**优先最低阈值层**（阈值最小的一档），该层内取面积最大；
    没有阈值成员时才用 Canny 成员（Canny 只补阈值看不到的窗）。

    2026-12-28 晚（旧静态 small 选集修复）：原先组内跨阈值「取面积最大」——small 视图中
    高阈值会把窗框外侧的浅灰过渡带一起圈进来（t190 面积 39729、误差 6.47 px），而最低阈值
    t40 的面积 35960、误差 0.61 px 被丢掉。改为最低阈值层优先后，405 匹配窗中位 0.64、P95 6.51→3.6
    左右；再叠加下方外沿实测（refine_outer_edges）→ P95 1.64。
    """
    # 常规候选完全按原算法聚类/选集（不回退静态基线）；凸包候选只在之后单独补充，
    # 且已被任何常规选中框 IoU≥thr 覆盖的凸包候选直接丢弃（2026-12-28 晚）。
    hull = [(q, k) for q, k in qs_tagged if isinstance(k, str) and k.startswith("h")]
    reg = [(q, k) for q, k in qs_tagged if not (isinstance(k, str) and k.startswith("h"))]
    clusters = []
    for q, k in reg:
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
        tk = [(q, k) for q, k in cl if k is not None and isinstance(k, (int, float))]
        if tk:
            tmin = min(k for q, k in tk)
            cand = [q for q, k in tk if k == tmin]
        else:
            cand = [q for q, k in cl]
        picks.append(max(cand, key=lambda x: float(cv2.contourArea(np.asarray(x, np.float32)))))
    flags = [False] * len(picks)
    if hull:
        hclusters = []
        for q, k in hull:
            if any(poly_iou(q, p) >= thr for p in picks):
                continue
            placed = False
            for cl in hclusters:
                if poly_iou(cl[0][0], q) >= thr:
                    cl.append((q, k)); placed = True; break
            if not placed:
                hclusters.append([(q, k)])
        for cl in hclusters:
            ht = [(q, int(k[1:])) for q, k in cl if k[1:].isdigit()]
            if ht:
                hmax = max(k for q, k in ht)        # 凸包候选取最高阈值（更贴外沿；见 docs/12 §10）
                cand = [q for q, k in ht if k == hmax]
            else:
                cand = [q for q, k in cl]
            picks.append(max(cand, key=lambda x: float(cv2.contourArea(np.asarray(x, np.float32)))))
            flags.append(True)
    return list(zip(picks, flags)) if return_tags else picks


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


def extract_quads(gray_bgr: np.ndarray, boxes=None, box_iou_min: float = 0.3, prepared=None) -> list:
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
    picks = cluster_pick(nl, return_tags=True)
    out = []
    for q, from_hull in picks:
        q = expand_radial(q, EXPAND_PX)
        q = complete_br(q, h)
        if not quad_valid(q, w, h):
            continue
        bb = quad_bbox(q)
        if boxes is not None:
            if not any(bbox_iou(bb, b) >= box_iou_min for b in boxes):
                continue
        out.append(dict(polygon=q.tolist(), box=bb, area=float(cv2.contourArea(q.astype(np.float32))),
                        _hull=bool(from_hull)))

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
                if p.get("_hull"):
                    continue        # 凸包补充候选不参与「内部小格」计数（防误删真窗格，2026-12-28 晚）
                if cv2.pointPolygonTest(np.asarray(o["polygon"], np.float32),
                                        (float(ctr[j][0]), float(ctr[j][1])), False) >= 0:
                    inside += 1
                    inside_area += p["area"]
            # 合并框：里面 ≥2 个更小的候选，且它们面积和 ≥ 外框面积的一半（是真的铺满多格）
            if inside < 2 or inside_area < 0.5 * o["area"]:
                keep.append(o)
        out = keep
    for o in out:
        o.pop("_hull", None)
    # 2026-12-28 晚：外沿实测修正（默认开启）。旧静态 90 对默认路径：median 0.61→0.65、P95 6.51→1.64，
    # 覆盖 405/420、合并 0/552 不变；只对「内沿落在玻璃/黑框交界」的候选有位移，其余原样。
    if out:
        gray_f = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for o in out:
            q = refine_outer_edges(gray_f, np.asarray(o["polygon"], float), w, h)
            if q is not None:
                o["polygon"] = q.tolist()
                o["box"] = quad_bbox(q)
                o["area"] = float(cv2.contourArea(q.astype(np.float32)))
    return out
