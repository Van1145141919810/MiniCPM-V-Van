# -*- coding: utf-8 -*-
"""bench_oblique.py —— 斜视视角基准（物理投影，不是简单拉伸）

为什么不用"直接拉伸图片"：
    斜视的本质是**平面绕轴旋转后的透视投影**——近端窗大、远端窗小、窗变梯形。
    简单仿射拉伸造不出这个。所以这里做真投影：

    立面平面 (u,v,0)，u 向右、v 向上，尺寸 Wf × Hf（米）
    相机在原点朝 +z；立面先绕 y 轴 yaw、绕 x 轴 pitch，再平移到 z = d
        p_cam = R(β,α) · p_facade + (tx, ty, d)
        x = fx·X/Z + cx ,  y = fy·Y/Z + cy      (fx=fy=1626.6, 1920x1080)
    立面是平面 ⇒ 源图到图像的映射就是一个单应矩阵，用 warpPerspective 渲染。
    真值 = 每个窗框四角投影后的四边形（同时给 AABB 和多边形 IoU 用）。

参数
    d      : 距离 45 / 30 / 20 m
    yaw    : 水平偏角 0 / 15 / 30 / 45 度
    pitch  : 俯仰 0 / 10 / 20 度
    win_m  : 窗宽（默认 1.5 m ⇒ 45 m 时 54 px）

用法
    C:\\miniforge3\\envs\\mcpv\\python.exe eval\\wlab\\bench_oblique.py --d 45 --yaw 0,15,30,45 --pitch 0,10 --arms seg,gd400,gd800
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(LAB))

from lab_common import imread_u, imwrite_u, draw_boxes, save_gt, match   # noqa: E402
from probe_worker import Client, jpeg_b64                                # noqa: E402

FX = FY = 1626.6183
CX, CY = 968.4112, 514.6710
W_IMG, H_IMG = 1920, 1080
WIN_M = 1.50              # 一扇窗名义宽度
PROMPT = "window. glass window. glass door. curtain wall."
GD_MIN_SCORE = 0.22
WIN_MIN_SIDE_PX = 30


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float64)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float64)


def make_homography(src_w, src_h, Wf, Hf, d, yaw_deg, pitch_deg, tx=0.0, ty=0.0):
    """返回 H: 源图像素 → 目标图像素；以及 facade 平面 → 图像的单应。"""
    K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], np.float64)
    R = rot_x(math.radians(pitch_deg)) @ rot_y(math.radians(yaw_deg))
    t = np.array([tx, ty, d], np.float64)
    # facade 平面 z=0 上的点 (u,v,0) → 相机坐标
    Hf_ = K @ np.column_stack([R[:, 0], R[:, 1], R @ np.zeros(3) + t])
    # 源图像素 → facade 米
    S = np.array([[Wf / src_w, 0, -Wf / 2],
                  [0, -Hf / src_h, Hf / 2],
                  [0, 0, 1]], np.float64)
    return Hf_ @ S, Hf_


def project_quad(Hf_, u0, v0, u1, v1):
    pts = np.array([[u0, v0, 1], [u1, v0, 1], [u1, v1, 1], [u0, v1, 1]], np.float64).T
    p = Hf_ @ pts
    p = p / p[2:3]
    return p[:2].T


def make_backdrop():
    """天空 + 地面，避免"悬浮纸片"——给检测器一点真实上下文。"""
    c = np.zeros((H_IMG, W_IMG, 3), np.uint8)
    horizon = int(H_IMG * 0.74)
    for y in range(H_IMG):
        if y < horizon:                        # 天空：上暗下亮
            k = y / max(1, horizon)
            c[y, :] = (int(215 - 35 * k), int(208 - 30 * k), int(196 - 22 * k))
        else:                                  # 地面：近处偏亮
            k = (y - horizon) / max(1, H_IMG - horizon)
            c[y, :] = (int(126 + 34 * k), int(128 + 32 * k), int(128 + 30 * k))
    noise = np.random.RandomState(7).randint(-6, 7, (H_IMG, W_IMG, 1), dtype=np.int16)
    c = np.clip(c.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return c


def build_case(src, gt_boxes, Wf, Hf, d, yaw, pitch, bg_color=(170, 165, 160)):
    H, Hf_ = make_homography(src.shape[1], src.shape[0], Wf, Hf, d, yaw, pitch)
    canvas = make_backdrop()
    warped = cv2.warpPerspective(src, H, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=bg_color)
    mask = cv2.warpPerspective(np.full(src.shape[:2], 255, np.uint8), H, (W_IMG, H_IMG),
                               flags=cv2.INTER_NEAREST)
    m3 = (mask > 0)[..., None]
    canvas = np.where(m3, warped, canvas).astype(np.uint8)

    # 把立面投影后的质心挪到画面中心（只做 2D 平移，不改几何）
    corners = project_quad(Hf_, -Wf / 2, -Hf / 2, Wf / 2, Hf / 2)
    ctr = corners.mean(axis=0)
    dx, dy = W_IMG / 2 - ctr[0], H_IMG / 2 - ctr[1]
    T = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)
    H2 = T @ H
    warped = cv2.warpPerspective(src, H2, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=bg_color)
    mask = cv2.warpPerspective(np.full(src.shape[:2], 255, np.uint8), H2, (W_IMG, H_IMG),
                               flags=cv2.INTER_NEAREST)
    canvas = np.where((mask > 0)[..., None], warped, canvas).astype(np.uint8)
    Hf2 = T @ Hf_

    # 真值：所有窗框 → 四边形 + AABB
    px_per_m = Wf / src.shape[1]
    gts, quads = [], []
    for b in gt_boxes:
        u0 = (b[0] - src.shape[1] / 2.0) * px_per_m
        u1 = (b[2] - src.shape[1] / 2.0) * px_per_m
        v0 = (src.shape[0] / 2.0 - b[3]) * px_per_m
        v1 = (src.shape[0] / 2.0 - b[1]) * px_per_m
        q = project_quad(Hf2, u0, v0, u1, v1)
        if not np.all(np.isfinite(q)):
            continue
        x1, y1 = q[:, 0].min(), q[:, 1].min()
        x2, y2 = q[:, 0].max(), q[:, 1].max()
        if x1 < 2 or y1 < 2 or x2 > W_IMG - 2 or y2 > H_IMG - 2:
            continue
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            continue
        gts.append([float(x1), float(y1), float(x2), float(y2)])
        quads.append([[float(p[0]), float(p[1])] for p in q])
    return canvas, gts, quads


def poly_iou(qa, qb):
    """多边形 IoU（用 mask 近似，稳妥）。"""
    ax1 = int(min(p[0] for p in qa)); ay1 = int(min(p[1] for p in qa))
    ax2 = int(max(p[0] for p in qa)) + 1; ay2 = int(max(p[1] for p in qa)) + 1
    bx1 = int(min(p[0] for p in qb)); by1 = int(min(p[1] for p in qb))
    bx2 = int(max(p[0] for p in qb)) + 1; by2 = int(max(p[1] for p in qb)) + 1
    ox, oy = min(ax1, bx1), min(ay1, by1)
    w = max(ax2, bx2) - ox; h = max(ay2, by2) - oy
    if w <= 0 or h <= 0 or w * h > 4_000_000:
        return 0.0
    ma = np.zeros((h, w), np.uint8); mb = np.zeros((h, w), np.uint8)
    cv2.fillPoly(ma, [np.array(qa, np.int32) - [ox, oy]], 1)
    cv2.fillPoly(mb, [np.array(qb, np.int32) - [ox, oy]], 1)
    inter = int((ma & mb).sum()); uni = int((ma | mb).sum())
    return inter / uni if uni else 0.0


def arm_seg(cli, bgr):
    t = time.time()
    r = cli.call({"cmd": "detect", "img": jpeg_b64(bgr), "seg": True, "gdino": False})
    ms = (time.time() - t) * 1000
    blobs = (r.get("seg") or {}).get("blobs") or []
    return [[b[0], b[1], b[0] + b[2], b[1] + b[3], 0.3] for b in blobs], ms


def arm_gd(cli, bgr, short):
    t = time.time()
    r = cli.call({"cmd": "detect", "img": jpeg_b64(bgr), "seg": False, "gdino": True,
                  "short": short, "prompts": PROMPT})
    ms = (time.time() - t) * 1000
    raw = (r.get("gdino") or {}).get("boxes") or []
    return [[b[0], b[1], b[2], b[3], b[4]] for b in raw if b[4] >= GD_MIN_SCORE], ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(LAB / "data" / "win04_1920.jpg"))
    ap.add_argument("--gt", default=str(LAB / "gt" / "win04_1920.json"))
    ap.add_argument("--d", default="45")
    ap.add_argument("--yaw", default="0,15,30,45")
    ap.add_argument("--pitch", default="0,10")
    ap.add_argument("--arms", default="seg,gd400,gd800")
    ap.add_argument("--outdir", default=str(LAB / "out" / "oblique"))
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--win-m", type=float, default=WIN_M)
    a = ap.parse_args()

    src = imread_u(a.src)
    gtd = json.loads(Path(a.gt).read_text(encoding="utf-8"))["boxes"]
    # 源图代表的真实立面尺寸：源像素 → 米
    med_w_px = float(np.median([b[2] - b[0] for b in gtd]))
    px_per_m = med_w_px / a.win_m
    # 边缘复制拓展立面 —— ★2026-12-05 取消（pad_f=0）：
    #   复制出来的边缘会形成"竖直条纹窗"样的假窗，检测器会检出 → P 被污染。
    #   现在只用源立面本身，背景交给天空/地面渐变。
    pad_f = 0.0
    pw, ph = int(src.shape[1] * pad_f), int(src.shape[0] * pad_f)
    src = cv2.copyMakeBorder(src, ph, ph, pw, pw, cv2.BORDER_REPLICATE)
    gtd = [[b[0] + pw, b[1] + ph, b[2] + pw, b[3] + ph] for b in gtd]
    Wf = src.shape[1] / px_per_m
    Hf = src.shape[0] / px_per_m
    print("立面真实尺寸 %.1f m × %.1f m（窗 %.1f m，中位窗宽 %.0f px）" % (Wf, Hf, a.win_m, med_w_px))

    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    ds = [float(x) for x in a.d.split(",")]
    yaws = [float(x) for x in a.yaw.split(",")]
    pitches = [float(x) for x in a.pitch.split(",")]
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]

    cli = Client() if any(x.startswith(("seg", "gd")) for x in arms) else None
    if cli:
        cli.call({"cmd": "ping"})

    rows = []
    for d in ds:
        for yaw in yaws:
            for pitch in pitches:
                name = "d%02d_yaw%02d_pitch%02d" % (int(d), int(yaw), int(pitch))
                img, gt, quads = build_case(src, gtd, Wf, Hf, d, yaw, pitch)
                if len(gt) < 5:
                    print("[skip] %s 真值只剩 %d 个（视角太偏/出画）" % (name, len(gt)))
                    continue
                imwrite_u(outdir / (name + ".jpg"), img)
                save_gt(outdir / (name + "_gt.json"),
                        {"name": name, "d": d, "yaw": yaw, "pitch": pitch,
                         "facade_m": [Wf, Hf], "boxes": gt, "quads": quads})
                widths = [b[2] - b[0] for b in gt]
                print("\n[case] %-22s d=%.0fm yaw=%.0f° pitch=%.0f°  gt=%d  窗宽 近端%.0f/中位%.0f/远端%.0f px"
                      % (name, d, yaw, pitch, len(gt), max(widths), float(np.median(widths)), min(widths)))
                for arm in arms:
                    try:
                        if arm == "seg":
                            bxs, ms = arm_seg(cli, img)
                            bxs = [b for b in bxs if (b[2] - b[0]) >= WIN_MIN_SIDE_PX and (b[3] - b[1]) >= WIN_MIN_SIDE_PX]
                        elif arm == "gd400":
                            bxs, ms = arm_gd(cli, img, 400)
                        elif arm == "gd800":
                            bxs, ms = arm_gd(cli, img, 800)
                        elif arm == "gd1600":
                            bxs, ms = arm_gd(cli, img, 1600)
                        else:
                            continue
                        tp, fp, fn, pairs = match(gt, bxs, a.iou)
                        rows.append({"case": name, "d": d, "yaw": yaw, "pitch": pitch, "arm": arm,
                                     "n_gt": len(gt), "n_det": len(bxs), "tp": tp, "fp": fp, "fn": fn,
                                     "recall": round(tp / len(gt), 3),
                                     "precision": round(tp / max(1, len(bxs)), 3), "ms": round(ms, 1)})
                        print("    %-6s det=%3d tp=%2d fp=%2d fn=%2d  R=%.2f P=%.2f %7.0fms"
                              % (arm, len(bxs), tp, fp, fn, tp / len(gt), tp / max(1, len(bxs)), ms))
                    except Exception as e:
                        print("    %-6s ERROR %s: %s" % (arm, type(e).__name__, e))
    if cli:
        cli.close()
    (LAB / "out" / "oblique_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
    csv = ["case,d,yaw,pitch,arm,n_gt,n_det,tp,fp,fn,recall,precision,ms"]
    for r in rows:
        csv.append(",".join(str(r.get(k, "")) for k in
                            ("case", "d", "yaw", "pitch", "arm", "n_gt", "n_det", "tp", "fp", "fn",
                             "recall", "precision", "ms")))
    (LAB / "out" / "oblique_summary.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    print("\n写好 %s" % (LAB / "out" / "oblique_summary.csv"))


if __name__ == "__main__":
    main()
