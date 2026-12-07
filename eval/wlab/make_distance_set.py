# -*- coding: utf-8 -*-
"""make_distance_set.py —— 造“远距离尺度 + 透视”合成训练集（1920x1080 画布）。

动机：CMP/FE/hznu/DRespNeT 里窗普遍偏大，而部署时 45~50 m 的窗只有 ~54 px（占画面宽 2.8%）；
且实际拍摄有 yaw/pitch 斜视。本脚本对每张带窗立面图：
  1. 目标窗宽 W ~ U[32,90]px（远距 80%）或 U[100,200]px（近距 20%）
  2. 平视模式(50%)：s = W / 该图中位窗宽，整图缩放后贴到 1920x1080 画布随机位置
     透视模式(50%)：物理投影（与 eval/wlab/bench_oblique.py 同款）：
       立面平面 (u,v,0) → 绕 y 轴 yaw(±45°) → 绕 x 轴 pitch(±20°) → 平移 z=d
       单应渲染 warpPerspective；d 由目标窗宽反解，使投影后窗宽中位≈W
     透视模式同样贴到画布上（背景 = 另一张立面图的强模糊拉伸版）
  3. 框同比变换/投影，只保留完全落在画布内的框，class 0 = window
  4. 固定 seed 80/20 划分，并按“平视/透视”分层抽样，保证 **验证集含斜视样本**
  5. 生成 data.yaml + gen_stats.json + 可视化抽查

用法:
  python make_distance_set.py --manifests data/manifest_cmp.jsonl,data/manifest_fe.jsonl,data/manifest_hznu.jsonl \
      --out data/dsC_cmp_fe_hznu_dist --seed 44
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

CANVAS_W, CANVAS_H = 1920, 1080
FX = FY = 1626.6183
CX, CY = 968.4112, 514.6710
WIN_M = 1.5
MIN_SIDE = 8
EDGE_MARGIN = 2


def imread_u(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取: {path}")
    return img


def imwrite_u(path, bgr, q=90):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError(f"编码失败: {path}")
    buf.tofile(str(p))


def load_manifests(paths):
    recs = []
    for p in paths:
        p = Path(p)
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("boxes"):
                    recs.append(r)
    return recs


def load_reduced(path):
    """大图按 4x/2x 降采样解码（hznu 有 4096px 图，降采样快数倍；检测目标最大 1920 画布）。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        flag = cv2.IMREAD_COLOR
        # 先用 PIL 读尺寸避免全解码
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        if max(w, h) > 3600:
            flag = cv2.IMREAD_REDUCED_COLOR_4
        elif max(w, h) > 2000:
            flag = cv2.IMREAD_REDUCED_COLOR_2
        return cv2.imdecode(data, flag)
    except Exception:
        return imread_u(path)


def load_item(item):
    """返回 (img, boxes_px_in_img)；大图自动降采样并同步缩放框。"""
    img = load_reduced(item["image"])
    if img is None:
        return None, None
    ih, iw = img.shape[:2]
    sx, sy = iw / float(item["w"]), ih / float(item["h"])
    boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in item["boxes"]]
    return img, boxes


# ---------------- 背景（强模糊拉伸版） ----------------
class BgPool:
    def __init__(self, items, max_cache=40):
        self.items = items
        self.cache = {}
        self.max_cache = max_cache

    def get(self, rng, exclude_image):
        it = self.items[rng.randrange(len(self.items))]
        for _ in range(5):
            if it["image"] != exclude_image:
                break
            it = self.items[rng.randrange(len(self.items))]
        key = it["image"]
        base = self.cache.get(key)
        if base is None:
            img = load_reduced(key)
            base = cv2.resize(img, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR)
            if len(self.cache) >= self.max_cache:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = base
        sigma = rng.uniform(16.0, 30.0)
        bg = cv2.GaussianBlur(base, (0, 0), sigmaX=sigma, sigmaY=sigma)
        bg = (bg.astype(np.float32) * rng.uniform(0.55, 0.85)).clip(0, 255).astype(np.uint8)
        return bg


# ---------------- 平视模式：缩放 + 随机贴 ----------------
def gen_flat(item, bg, rng, W_target, win_m):
    img, boxes = load_item(item)
    if img is None or not boxes:
        return None
    h, w = img.shape[:2]
    med_w = statistics.median([b[2] - b[0] for b in boxes])
    if med_w < 4:
        return None
    s = W_target / med_w
    if s < 0.05 or s > 8.0:
        return None
    sw, sh = max(2, int(round(w * s))), max(2, int(round(h * s)))
    for _ in range(3):
        x0 = rng.randint(0, CANVAS_W - sw) if sw <= CANVAS_W else rng.randint(CANVAS_W - sw, 0)
        y0 = rng.randint(0, CANVAS_H - sh) if sh <= CANVAS_H else rng.randint(CANVAS_H - sh, 0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(CANVAS_W, x0 + sw), min(CANVAS_H, y0 + sh)
        if dx1 - dx0 < 32 or dy1 - dy0 < 32:
            continue
        sx0 = max(0.0, (dx0 - x0) / s)
        sy0 = max(0.0, (dy0 - y0) / s)
        sx1 = min(float(w), (dx1 - x0) / s)
        sy1 = min(float(h), (dy1 - y0) / s)
        if sx1 - sx0 < 8 or sy1 - sy0 < 8:
            continue
        crop = img[int(math.floor(sy0)):int(math.ceil(sy1)),
                   int(math.floor(sx0)):int(math.ceil(sx1))]
        if crop.size == 0:
            continue
        patch = cv2.resize(crop, (dx1 - dx0, dy1 - dy0),
                           interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        kept = []
        for (x1, y1, x2, y2) in boxes:
            bx1, bx2 = x1 * s + x0, x2 * s + x0
            by1, by2 = y1 * s + y0, y2 * s + y0
            if bx1 < EDGE_MARGIN or by1 < EDGE_MARGIN or bx2 > CANVAS_W - EDGE_MARGIN or by2 > CANVAS_H - EDGE_MARGIN:
                continue
            if bx2 - bx1 < MIN_SIDE or by2 - by1 < MIN_SIDE:
                continue
            kept.append([bx1, by1, bx2, by2])
        if len(kept) < 2:
            continue
        canvas = bg.copy()
        canvas[dy0:dy1, dx0:dx1] = patch
        return canvas, kept, {"mode": "flat", "W_target": W_target, "scale": s,
                              "n_in": len(item["boxes"]), "n_kept": len(kept)}
    return None


# ---------------- 透视模式：物理投影（与 bench_oblique.py 同款） ----------------
def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float64)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float64)


def make_homography(src_w, src_h, Wf, Hf, d, yaw_deg, pitch_deg):
    K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], np.float64)
    R = rot_x(math.radians(pitch_deg)) @ rot_y(math.radians(yaw_deg))
    t = np.array([0.0, 0.0, d], np.float64)
    Hf_ = K @ np.column_stack([R[:, 0], R[:, 1], R @ np.zeros(3) + t])
    S = np.array([[Wf / src_w, 0, -Wf / 2],
                  [0, -Hf / src_h, Hf / 2],
                  [0, 0, 1]], np.float64)
    return Hf_ @ S, Hf_


def project_quad(Hf_, u0, v0, u1, v1):
    pts = np.array([[u0, v0, 1], [u1, v0, 1], [u1, v1, 1], [u0, v1, 1]], np.float64).T
    p = Hf_ @ pts
    p = p / p[2:3]
    return p[:2].T


def gen_persp(item, bg, rng, W_target, win_m, yaw_max, pitch_max, max_try=4):
    img, boxes = load_item(item)
    if img is None or not boxes:
        return None
    h, w = img.shape[:2]
    med_w = statistics.median([b[2] - b[0] for b in boxes])
    if med_w < 4:
        return None
    mpp = win_m / med_w                      # 米/像素
    Wf, Hf = w * mpp, h * mpp                # 立面真实尺寸（米）
    yaw = rng.uniform(-yaw_max, yaw_max)
    pitch = rng.uniform(-pitch_max, pitch_max)
    costh = abs(math.cos(math.radians(yaw)) * math.cos(math.radians(pitch)))
    d = FX * win_m * max(0.3, costh) / W_target
    best = None
    for attempt in range(max_try):
        H, Hf_ = make_homography(w, h, Wf, Hf, d, yaw, pitch)
        corners = project_quad(Hf_, -Wf / 2, -Hf / 2, Wf / 2, Hf / 2)
        ctr = corners.mean(axis=0)
        T = np.array([[1, 0, CANVAS_W / 2 - ctr[0]],
                      [0, 1, CANVAS_H / 2 - ctr[1]],
                      [0, 0, 1]], np.float64)
        H2 = T @ H
        Hf2 = T @ Hf_
        warped = cv2.warpPerspective(img, H2, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H2,
                                   (CANVAS_W, CANVAS_H), flags=cv2.INTER_NEAREST)
        kept = []
        for (x1, y1, x2, y2) in boxes:
            u0 = (x1 - w / 2.0) * mpp
            u1 = (x2 - w / 2.0) * mpp
            v0 = (h / 2.0 - y2) * mpp
            v1 = (h / 2.0 - y1) * mpp
            q = project_quad(Hf2, u0, v0, u1, v1)
            if not np.all(np.isfinite(q)):
                continue
            bx1, by1 = float(q[:, 0].min()), float(q[:, 1].min())
            bx2, by2 = float(q[:, 0].max()), float(q[:, 1].max())
            if bx1 < EDGE_MARGIN or by1 < EDGE_MARGIN or bx2 > CANVAS_W - EDGE_MARGIN or by2 > CANVAS_H - EDGE_MARGIN:
                continue
            if bx2 - bx1 < MIN_SIDE or by2 - by1 < MIN_SIDE:
                continue
            kept.append([bx1, by1, bx2, by2])
        if len(kept) >= 2:
            meas = statistics.median([b[2] - b[0] for b in kept])
            best = (kept, meas, yaw, pitch, d, warped, mask)
            if 0.55 * W_target <= meas <= 1.8 * W_target:
                break
            d *= max(0.2, min(5.0, meas / W_target))
        else:
            d *= 0.7
    if best is None:
        return None
    kept, meas, yaw, pitch, d, warped, mask = best
    canvas = bg.copy()
    m3 = mask > 0
    canvas[m3] = warped[m3]
    return canvas, kept, {"mode": "persp", "W_target": W_target, "yaw": yaw, "pitch": pitch,
                          "d_m": d, "measured_w": meas, "n_in": len(item["boxes"]),
                          "n_kept": len(kept)}


# ---------------- 主流程 ----------------
def to_yolo_lines(boxes):
    lines = []
    for (x1, y1, x2, y2) in boxes:
        cx = (x1 + x2) / 2.0 / CANVAS_W
        cy = (y1 + y2) / 2.0 / CANVAS_H
        bw = (x2 - x1) / CANVAS_W
        bh = (y2 - y1) / CANVAS_H
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True, help="逗号分隔的 JSONL 清单")
    ap.add_argument("--out", required=True, help="输出目录(绝对或相对 eval/wlab)")
    ap.add_argument("--far-ratio", type=float, default=0.8)
    ap.add_argument("--far-w", type=float, nargs=2, default=[32, 90])
    ap.add_argument("--near-w", type=float, nargs=2, default=[100, 200])
    ap.add_argument("--persp-frac", type=float, default=0.5)
    ap.add_argument("--yaw-max", type=float, default=45.0)
    ap.add_argument("--pitch-max", type=float, default=20.0)
    ap.add_argument("--win-m", type=float, default=WIN_M)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--vis-n", type=int, default=9)
    args = ap.parse_args(argv)

    project = Path(r"D:\Desktop\无人系统\MiniCPM-V")
    wlab = project / "eval" / "wlab"
    out = Path(args.out)
    if not out.is_absolute():
        out = wlab / out
    for sub in ["images_all", "labels_all", "images/train", "images/val", "labels/train", "labels/val"]:
        (out / sub).mkdir(parents=True, exist_ok=True)

    man_paths = [p for p in args.manifests.split(",") if p.strip()]
    man_paths = [p if Path(p).is_absolute() else str(wlab / p) for p in man_paths]
    items = load_manifests(man_paths)
    print(f"[gen] source images={len(items)} from {man_paths}", flush=True)
    if not items:
        sys.exit("清单为空")

    rng = random.Random(args.seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    if args.limit:
        order = order[:args.limit]
    bgpool = BgPool(items)

    t0 = time.time()
    samples = []  # dict: name, meta
    n_skip = 0
    band_counter = Counter()
    persp_counter = Counter()
    yaws, pitches = [], []
    kept_ws = []
    for idx in order:
        item = items[idx]
        is_persp = rng.random() < args.persp_frac
        band = "far" if rng.random() < args.far_ratio else "near"
        if band == "far":
            W = rng.uniform(*args.far_w)
        else:
            W = rng.uniform(*args.near_w)
        bg = bgpool.get(rng, item["image"])
        if is_persp:
            res = gen_persp(item, bg, rng, W, args.win_m, args.yaw_max, args.pitch_max)
        else:
            res = gen_flat(item, bg, rng, W, args.win_m)
        if res is None:
            n_skip += 1
            continue
        canvas, kept, meta = res
        name = f"ds_{len(samples) + 1:05d}"
        imwrite_u(out / "images_all" / (name + ".jpg"), canvas, q=90)
        (out / "labels_all" / (name + ".txt")).write_text(
            "\n".join(to_yolo_lines(kept)) + "\n", encoding="utf-8")
        band_counter[band] += 1
        persp_counter[meta["mode"]] += 1
        if meta["mode"] == "persp":
            yaws.append(meta["yaw"]); pitches.append(meta["pitch"])
        kept_ws.extend([b[2] - b[0] for b in kept])
        samples.append({"name": name, "meta": meta, "src": item["src"]})
        if len(samples) % 200 == 0:
            print(f"[gen] {len(samples)} imgs ... {time.time()-t0:.1f}s", flush=True)
    dt = time.time() - t0
    print(f"[gen] generated={len(samples)} skipped={n_skip} in {dt:.1f}s "
          f"({dt/max(1,len(samples))*1000:.1f} ms/img)", flush=True)

    # 分层划分：平视/透视各自抽 20% 进 val，保证 val 含斜视
    val_set = set()
    for mode in ["flat", "persp"]:
        pool = [i for i, s in enumerate(samples) if s["meta"]["mode"] == mode]
        rng2 = random.Random(args.seed + (0 if mode == "flat" else 1))
        rng2.shuffle(pool)
        n_val_pool = max(1, int(round(len(pool) * args.val_frac))) if pool else 0
        val_set.update(pool[:n_val_pool])
    for i, rec in enumerate(samples):
        split = "val" if i in val_set else "train"
        src_img = out / "images_all" / (rec["name"] + ".jpg")
        dst_img = out / "images" / split / (rec["name"] + ".jpg")
        if not dst_img.exists():
            dst_img.write_bytes(src_img.read_bytes())
        (out / "labels" / split / (rec["name"] + ".txt")).write_text(
            (out / "labels_all" / (rec["name"] + ".txt")).read_text(encoding="utf-8"),
            encoding="utf-8")

    root = str(out.resolve()).replace("\\", "/")
    (out / "data.yaml").write_text(
        f"# synthetic distance+perspective set\npath: {root}\ntrain: images/train\nval: images/val\n"
        f"names:\n  0: window\n", encoding="utf-8")

    kept_ws = np.array(kept_ws, dtype=np.float64)
    val_persp = sum(1 for i in val_set if samples[i]["meta"]["mode"] == "persp")
    val_flat = sum(1 for i in val_set if samples[i]["meta"]["mode"] == "flat")

    def pct(a, q):
        return float(np.percentile(a, q))

    stats = {
        "sources": len(items),
        "generated": len(samples),
        "skipped": n_skip,
        "train": len(samples) - len(val_set),
        "val": len(val_set),
        "val_persp": val_persp,
        "val_flat": val_flat,
        "band_counts": dict(band_counter),
        "mode_counts": dict(persp_counter),
        "persp_frac_target": args.persp_frac,
        "yaw_max": args.yaw_max, "pitch_max": args.pitch_max,
        "yaw_p50_abs": float(np.median(np.abs(yaws))) if yaws else None,
        "pitch_p50_abs": float(np.median(np.abs(pitches))) if pitches else None,
        "seconds": round(dt, 1), "ms_per_img": round(dt / max(1, len(samples)) * 1000, 1),
        "kept_window_w_px": {"p10": pct(kept_ws, 10), "p25": pct(kept_ws, 25),
                             "p50": pct(kept_ws, 50), "p75": pct(kept_ws, 75),
                             "p90": pct(kept_ws, 90), "min": float(kept_ws.min()),
                             "max": float(kept_ws.max())},
        "kept_boxes_total": int(len(kept_ws)),
        "manifests": man_paths,
        "far_ratio": args.far_ratio, "far_w": args.far_w, "near_w": args.near_w,
        "seed": args.seed, "val_frac": args.val_frac, "canvas": [CANVAS_W, CANVAS_H],
        "win_m": args.win_m, "fx": FX,
    }
    (out / "gen_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[stats] " + json.dumps({k: v for k, v in stats.items() if k in (
        "generated", "train", "val", "val_persp", "val_flat", "band_counts", "mode_counts",
        "kept_window_w_px", "kept_boxes_total", "seconds")}, ensure_ascii=False, indent=1), flush=True)

    # 可视化：前 N 张（含透视样本）
    vis = samples[:args.vis_n]
    persp_first = [s for s in samples if s["meta"]["mode"] == "persp"][:4]
    vis = list({s["name"]: s for s in (persp_first + vis)}.values())[:args.vis_n]
    panels = []
    for rec in vis:
        img = imread_u(out / "images_all" / (rec["name"] + ".jpg"))
        for line in (out / "labels_all" / (rec["name"] + ".txt")).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = (float(v) for v in parts[1:5])
            x1, y1 = int((cx - bw / 2) * CANVAS_W), int((cy - bh / 2) * CANVAS_H)
            cv2.rectangle(img, (x1, y1), (int(x1 + bw * CANVAS_W), int(y1 + bh * CANVAS_H)),
                          (0, 255, 0), 2)
        m = rec["meta"]
        txt = (f"{m['mode']} W={m['W_target']:.0f}px" +
               (f" yaw={m['yaw']:.0f} pitch={m['pitch']:.0f}" if m["mode"] == "persp" else ""))
        cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        panels.append(cv2.resize(img, (640, 360)))
    while panels and len(panels) % 3 != 0:
        panels.append(np.zeros_like(panels[0]))
    if panels:
        rows = [np.hstack(panels[i:i + 3]) for i in range(0, len(panels), 3)]
        imwrite_u(out / "vis_sample.jpg", np.vstack(rows), q=88)
        print(f"[vis] {out / 'vis_sample.jpg'}")
    print("OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
