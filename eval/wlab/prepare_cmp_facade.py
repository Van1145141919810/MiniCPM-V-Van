# -*- coding: utf-8 -*-
"""prepare_cmp_facade.py —— 把 Xpitfire/cmp_facade(parquet, 语义分割掩码) 转成
YOLO 检测数据集（class 0 = window）。

流程:
  parquet -> 原图(JPG) + 类别索引掩码(PNG, uint8) -> window 类像素
  -> 8 邻域连通域 -> (必要时投影切分合并区域) -> 最小外接矩形 -> YOLO txt
  -> 丢弃边长 < --min-side(默认 8px) 的框 -> 80/20 固定 seed 划分 -> data.yaml

用法:
  python prepare_cmp_facade.py            # 转换 + 统计 + 可视化
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# CMP facade 标签为 8-bit indexed（像素值=标签值）。下面名称来自本数据集实测核对：
#   3 = window（已用逐窗覆盖可视化确认，与项目旧脚本 eval/import_cmp.py 的
#   "见 label_names.txt：3 = window" 一致；注意 CMP_facade_DB_2013.pdf 正文的
#   类别列表顺序 ≠ 像素值顺序，按顺序假设 5=window 是错的）
# 其余名称为观测推断（不参与本任务，仅用于打印统计）。
CMP_CLASSES = {
    0: "unknown",
    1: "molding/细线",
    2: "facade(整片立面区域)",
    3: "window",
    4: "door?",
    5: "cornice?",
    6: "shop?",
    7: "balcony(栏杆)",
    8: "blind(百叶)",
    9: "sill?",
    10: "molding(水平带)",
    11: "pillar?",
    12: "background(天空/街道)",
}


def imread_u(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图像: {path}")
    return img


def imwrite_u(path, bgr, q=95):
    """非 ASCII 路径安全写图。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), q] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, bgr, params)
    if not ok:
        raise RuntimeError(f"编码失败: {path}")
    buf.tofile(str(p))


def imwrite_u_gray(path, arr):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".png", arr)
    if not ok:
        raise RuntimeError(f"编码失败: {path}")
    buf.tofile(str(p))


def to_pil(cell):
    """HF Image 特征 -> PIL.Image。parquet 中为 {'bytes':..., 'path':...}。"""
    if isinstance(cell, dict):
        b = cell.get("bytes")
        if b is not None:
            return Image.open(io.BytesIO(b))
        p = cell.get("path")
        if p is not None:
            return Image.open(p)
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(cell)))
    if isinstance(cell, str):
        return Image.open(cell)
    raise TypeError(f"unsupported image cell: {type(cell)}")


def label_to_ids(img):
    """标签图 -> HxW uint8 类号数组。CMP 标签是 8-bit indexed。"""
    if img.mode == "P":
        return np.array(img, dtype=np.uint8)
    if img.mode == "L":
        return np.array(img, dtype=np.uint8)
    if img.mode == "RGB":
        raise ValueError(
            "标签是 RGB 图，需要颜色->类号映射；当前脚本只处理 indexed/L 掩码。"
            "请先跑 inspect_cmp_facade.py 确认编码。")
    return np.array(img.convert("P"), dtype=np.uint8)


# ---------------- 连通域 -> 框 ----------------

def components(mask):
    """8 邻域连通域。返回 [(x, y, w, h, area)]。"""
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        out.append((x, y, w, h, area, i))
    return out, lbl


def projection_split(mask_full, comp_label, comp_bbox, med_w, med_h, ratio, min_side,
                     max_depth=2, depth=0):
    """对过大的连通域按投影谷底切分（用于 window 区域连成一片的情形）。

    返回切分后的框列表 [(x, y, w, h)]。切不开则返回整框。
    """
    x, y, w, h = comp_bbox
    sub = (mask_full[y:y + h, x:x + w] == comp_label).astype(np.uint8)
    boxes = []

    # 先决定沿哪个轴切：宽 > ratio*med_w 沿列投影切；高 > ratio*med_h 沿行投影切
    axis_is_x = True
    if w > ratio * med_w and w >= 2 * min_side:
        proj = sub.sum(axis=0).astype(np.float64)
        cuts = find_valleys(proj)
        axis_len = w
    elif h > ratio * med_h and h >= 2 * min_side:
        proj = sub.sum(axis=1).astype(np.float64)
        cuts = find_valleys(proj)
        axis_is_x = False
        axis_len = h
    else:
        return [(x, y, w, h)]

    if not cuts:
        return [(x, y, w, h)]

    # 用谷底把 [0, axis_len) 分段
    segs = []
    prev = 0
    for c in cuts:
        if c > prev:
            segs.append((prev, c))
        prev = c
    if prev < axis_len:
        segs.append((prev, axis_len))

    for a, b in segs:
        if axis_is_x:
            sx, sy, sw, sh = x + a, y, b - a, h
        else:
            sx, sy, sw, sh = x, y + a, w, b - a
        if sw < min_side or sh < min_side:
            continue
        boxes.append((sx, sy, sw, sh))

    # 若分段仍有人为合并（宽度/高度仍超标）且还能再切，则递归
    final = []
    for (bx, by, bw, bh) in boxes:
        if depth < max_depth and (bw > ratio * med_w or bh > ratio * med_h) and bw * bh > 0:
            # 用整 mask 重新算子连通域再递归（保持语义：只在有像素处切）
            sub_mask = np.zeros_like(mask_full, dtype=np.uint8)
            sub_mask[by:by + bh, bx:bx + bw] = (mask_full[by:by + bh, bx:bx + bw] == comp_label)
            sub_comps, _ = components(sub_mask)
            if len(sub_comps) > 1:
                for sc in sub_comps:
                    sub2 = projection_split(mask_full, comp_label, sc[:4], med_w, med_h,
                                            ratio, min_side, max_depth, depth + 1)
                    final.extend(sub2 if sub2 else [sc[:4]])
                continue
            sub2 = projection_split(mask_full, comp_label, (bx, by, bw, bh), med_w, med_h,
                                    ratio, min_side, max_depth, depth + 1)
            final.extend(sub2 if sub2 else [(bx, by, bw, bh)])
        else:
            final.append((bx, by, bw, bh))
    return final


def find_valleys(proj):
    """在投影上找切分位置（谷底）。返回切分列下标列表。"""
    n = len(proj)
    if n < 4:
        return []
    mx = proj.max()
    if mx <= 0:
        return []
    # 谷底：低于 25% 峰值的连续段取中间位置；两端不切
    thr = max(1.0, 0.25 * mx)
    low = proj < thr
    cuts = []
    i = 0
    while i < n:
        if low[i] and 0 < i < n - 1:
            j = i
            while j < n and low[j]:
                j += 1
            # 该低值段必须两侧都还有足够像素
            if i > 0 and j < n:
                cuts.append((i + j) // 2)
            i = j
        else:
            i += 1
    return cuts


def mask_to_boxes(ids, window_class, min_side=8, split_ratio=1.8, do_split=True,
                  stats_acc=None):
    """window 类掩码 -> 框列表 [(x1,y1,x2,y2)] + 统计信息。"""
    mask = (ids == window_class)
    npix = int(mask.sum())
    if npix == 0:
        return [], {"n_comp": 0, "n_merged": 0, "n_split_out": 0, "n_dropped_small": 0, "npix": 0}

    comps, lbl = components(mask)
    # 每图窗口中位尺寸（仅用合格连通域）
    ok = [(c[2], c[3]) for c in comps if c[2] >= min_side and c[3] >= min_side]
    if ok:
        med_w = statistics.median([o[0] for o in ok])
        med_h = statistics.median([o[1] for o in ok])
    else:
        med_w = med_h = 32.0

    boxes = []
    n_merged = n_split_out = n_dropped = 0
    for (x, y, w, h, area, cid) in comps:
        if w < min_side or h < min_side:
            n_dropped += 1
            continue
        if do_split and (w > split_ratio * med_w or h > split_ratio * med_h):
            n_merged += 1
            sub = projection_split(mask, cid, (x, y, w, h), med_w, med_h,
                                   split_ratio, min_side)
            # 递归可能因 sub_mask 全 0 返回空，兜底用原框
            if len(sub) > 1:
                n_split_out += 1
            for (bx, by, bw, bh) in sub:
                if bw < min_side or bh < min_side:
                    n_dropped += 1
                    continue
                boxes.append((int(bx), int(by), int(bx + bw), int(by + bh)))
        else:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))

    info = {"n_comp": len(comps), "n_merged": n_merged, "n_split_out": n_split_out,
            "n_dropped_small": n_dropped, "npix": npix, "med_w": med_w, "med_h": med_h}
    return boxes, info


# ---------------- 主流程 ----------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\data\cmp_facade_raw")
    ap.add_argument("--dst", default=r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\data\cmp_facade_yolo")
    ap.add_argument("--window-class", type=int, default=3)
    ap.add_argument("--min-side", type=int, default=8, help="丢弃最小边长 < 该值的框(px)")
    ap.add_argument("--split-ratio", type=float, default=1.8,
                    help="连通域宽/高超过该倍数*中位尺寸时按投影切分")
    ap.add_argument("--no-split", action="store_true", help="不做合并区域切分")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--vis-n", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    raw = Path(args.raw)
    dst = Path(args.dst)
    for sub in ["images/train", "images/val", "labels/train", "labels/val", "vis"]:
        (dst / sub).mkdir(parents=True, exist_ok=True)
    images_all = dst / "images_all"
    masks_all = dst / "masks_all"
    images_all.mkdir(exist_ok=True)
    masks_all.mkdir(exist_ok=True)

    # 1) 读 parquet
    records = []
    label_index_stats = Counter()
    for split in ["train", "eval", "test"]:
        path = raw / f"{split}.parquet"
        if not path.exists():
            print(f"[WARN] 缺少 {path}")
            continue
        df = pd.read_parquet(path)
        for i in range(len(df)):
            im = to_pil(df["pixel_values"].iloc[i]).convert("RGB")
            lb = to_pil(df["label"].iloc[i])
            if lb.size != im.size:
                lb = lb.resize(im.size, Image.NEAREST)
            ids = label_to_ids(lb)
            uq, cnt = np.unique(ids, return_counts=True)
            for u, c in zip(uq, cnt):
                label_index_stats[int(u)] += int(c)
            records.append({"split_src": split, "row": i,
                            "img": np.array(im), "ids": ids,
                            "name": f"cmp_{split}_{i:04d}"})
            if args.limit and len(records) >= args.limit:
                break
        if args.limit and len(records) >= args.limit:
            break
        print(f"[load] {split}: {len(df)} rows")

    print(f"[load] total images: {len(records)}")
    print("[label] 像素类别分布（像素值->出现像素数）:")
    for k in sorted(label_index_stats):
        print(f"   {k:3d} {CMP_CLASSES.get(k, '?'):16s}: {label_index_stats[k]:12d} px")

    # 2) 转框 + 存图/掩码
    do_split = not args.no_split
    per_img = []
    all_boxes_w = []
    all_boxes_h = []
    agg = {"n_comp": 0, "n_merged": 0, "n_split_out": 0, "n_dropped_small": 0,
           "imgs_with_window": 0, "npix": 0}
    img_sizes = Counter()
    for rec in records:
        img = rec["img"]
        ids = rec["ids"]
        h, w = img.shape[:2]
        img_sizes[(int(w), int(h))] += 1
        imwrite_u(images_all / (rec["name"] + ".jpg"), img)
        imwrite_u_gray(masks_all / (rec["name"] + ".png"), ids)
        boxes, info = mask_to_boxes(ids, args.window_class, min_side=args.min_side,
                                    split_ratio=args.split_ratio, do_split=do_split)
        for k in agg:
            if k in info:
                agg[k] += info[k]
        if info["npix"] > 0:
            agg["imgs_with_window"] += 1
        per_img.append({"name": rec["name"], "w": int(w), "h": int(h),
                        "src": rec["split_src"], "boxes": boxes, "info": info})
        for (x1, y1, x2, y2) in boxes:
            all_boxes_w.append(x2 - x1)
            all_boxes_h.append(y2 - y1)

    n_boxes = sum(len(p["boxes"]) for p in per_img)
    print(f"[convert] images={len(per_img)} boxes={n_boxes} "
          f"merged_comps={agg['n_merged']} split_out={agg['n_split_out']} "
          f"dropped_small={agg['n_dropped_small']} imgs_with_window={agg['imgs_with_window']}")

    # 3) 划分 80/20
    rng = random.Random(args.seed)
    idx = list(range(len(per_img)))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(per_img) * args.val_frac)))
    val_idx = set(idx[:n_val])
    train_idx = idx[n_val:]

    def write_split(p, split):
        src_img = images_all / (p["name"] + ".jpg")
        dst_img = dst / "images" / split / (p["name"] + ".jpg")
        if not dst_img.exists():
            dst_img.write_bytes(src_img.read_bytes())
        lines = []
        for (x1, y1, x2, y2) in p["boxes"]:
            cx = (x1 + x2) / 2.0 / p["w"]
            cy = (y1 + y2) / 2.0 / p["h"]
            bw = (x2 - x1) / p["w"]
            bh = (y2 - y1) / p["h"]
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (dst / "labels" / split / (p["name"] + ".txt")).write_text(
            ("\n".join(lines) + "\n") if lines else "", encoding="utf-8")

    for i in train_idx:
        write_split(per_img[i], "train")
    for i in val_idx:
        write_split(per_img[i], "val")

    # 4) data.yaml
    data_yaml = dst / "data.yaml"
    root = str(dst.resolve()).replace("\\", "/")
    data_yaml.write_text(
        f"# cmp_facade window detection (YOLO)\n"
        f"path: {root}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n  0: window\n",
        encoding="utf-8")

    # 5) 统计
    def pctl(vals, q):
        if not vals:
            return None
        a = np.array(vals, dtype=np.float64)
        return float(np.percentile(a, q))

    counts = [len(p["boxes"]) for p in per_img]
    with_win = [c for c in counts if c > 0]
    hist = Counter()
    for c in counts:
        if c == 0:
            hist["0"] += 1
        elif c <= 5:
            hist["1-5"] += 1
        elif c <= 10:
            hist["6-10"] += 1
        elif c <= 20:
            hist["11-20"] += 1
        elif c <= 40:
            hist["21-40"] += 1
        else:
            hist["41+"] += 1
    stats = {
        "raw_total_images": len(per_img),
        "train_images": len(train_idx),
        "val_images": len(val_idx),
        "boxes_total": n_boxes,
        "images_with_boxes": sum(1 for c in counts if c > 0),
        "images_empty": sum(1 for c in counts if c == 0),
        "boxes_per_image_mean": round(float(np.mean(counts)), 3),
        "boxes_per_image_median": float(np.median(counts)),
        "boxes_per_image_nonempty_median": float(np.median(with_win)) if with_win else 0,
        "boxes_per_image_max": int(max(counts)) if counts else 0,
        "per_image_count_histogram": dict(hist),
        "box_w_px": {"median": pctl(all_boxes_w, 50), "mean": float(np.mean(all_boxes_w)),
                     "p5": pctl(all_boxes_w, 5), "p95": pctl(all_boxes_w, 95),
                     "min": int(min(all_boxes_w)), "max": int(max(all_boxes_w))},
        "box_h_px": {"median": pctl(all_boxes_h, 50), "mean": float(np.mean(all_boxes_h)),
                     "p5": pctl(all_boxes_h, 5), "p95": pctl(all_boxes_h, 95),
                     "min": int(min(all_boxes_h)), "max": int(max(all_boxes_h))},
        "merge_stats": agg,
        "image_sizes_top": [[k[0], k[1], v] for k, v in img_sizes.most_common(10)],
        "window_class": args.window_class,
        "min_side": args.min_side,
        "split_ratio": args.split_ratio,
        "do_split": do_split,
        "seed": args.seed,
        "val_frac": args.val_frac,
        "label_pixel_counts": {str(k): int(v) for k, v in sorted(label_index_stats.items())},
        "classes": {str(k): v for k, v in CMP_CLASSES.items()},
    }
    (dst / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[stats] " + json.dumps({k: v for k, v in stats.items()
                                   if k in ("raw_total_images", "train_images", "val_images",
                                            "boxes_total", "images_with_boxes", "images_empty",
                                            "boxes_per_image_mean", "boxes_per_image_median",
                                            "per_image_count_histogram", "box_w_px",
                                            "box_h_px", "merge_stats")},
                                  ensure_ascii=False, indent=1))

    # 6) 可视化抽查
    rng2 = random.Random(args.seed + 1)
    order = [i for i in idx if per_img[i]["boxes"]][:max(1, args.vis_n)]
    for k, i in enumerate(order):
        p = per_img[i]
        img = imread_u(dst / "images_all" / (p["name"] + ".jpg"))
        for (x1, y1, x2, y2) in p["boxes"]:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        # 掩码半透明叠加（window 类红色）
        ids = cv2.imdecode(np.fromfile(str(masks_all / (p["name"] + ".png")), dtype=np.uint8),
                           cv2.IMREAD_GRAYSCALE)
        if ids is not None:
            m = ids == args.window_class
            ov = img.copy()
            ov[m] = (0, 0, 255)
            img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
        imwrite_u(dst / "vis" / f"vis_{k:02d}_{p['name']}.jpg", img, q=92)
    print(f"[vis] wrote {len(order)} images to {dst / 'vis'}")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
