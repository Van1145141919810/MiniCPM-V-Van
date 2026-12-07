# -*- coding: utf-8 -*-
"""convert_hznu.py —— 把 hznu_facade (Mendeley 10.17632/k387xkyc5f.1) 转成检测数据。

标注形态（已核实）：LabelMe 3.16.2 JSON，逐实例 polygon（label: window/tree/building/sky/door/car），
window 共 43,519 个多边形，p50 顶点数 = 4（矩形），即**每个窗一个实例多边形，不需要分水岭**。
对少量横/竖长条多边形（宽>2.5×中位且宽>2.5×高，疑似把一排/一列窗标成一片）按该图中位窗宽/高等分拆开。

产物：
  data/hznu_facade_raw/all_adjust_zhedang/   解压后的 jpg/json/txt
  data/hznu_yolo/                            YOLO 检测集（images/{train,val}, labels/{train,val}, data.yaml, stats.json）
  data/manifest_hznu.jsonl                   统一清单（image 绝对路径 + 像素框，供 make_distance_set 用）
  data/hznu_split_examples.jpg               长条拆分样例可视化
  data/hznu_stats.json                       统计

用法：
  python convert_hznu.py [--no-extract]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

WLAB = Path(r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab")
RAW = WLAB / "data" / "hznu_facade_raw"
ZIP = RAW / "hznu_facade_dataset_original.zip"
MEMBER_DIR = "all_adjust_zhedang"
MIN_SIDE = 8


def imread_size(path):
    from PIL import Image
    try:
        with Image.open(path) as im:
            return im.size  # (w, h)
    except Exception:
        return None


def imread_u(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path, bgr, q=88):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    buf.tofile(str(path))


def polys_to_boxes(shapes):
    boxes = []
    for s in shapes:
        if str(s.get("label", "")).strip().lower() != "window":
            continue
        pts = s.get("points") or []
        if len(pts) < 3:
            continue
        p = np.asarray(pts, dtype=np.float64)
        x1, y1 = float(p[:, 0].min()), float(p[:, 1].min())
        x2, y2 = float(p[:, 0].max()), float(p[:, 1].max())
        if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
            continue
        boxes.append([x1, y1, x2, y2])
    return boxes


def split_merged(boxes, min_side=MIN_SIDE, ratio=2.5):
    """把明显是“一排/一列窗”合并的长条框等分拆开。"""
    if not boxes:
        return [], {"n_band": 0, "n_split_out": 0, "n_kept_oversize": 0}
    ws = [b[2] - b[0] for b in boxes]
    hs = [b[3] - b[1] for b in boxes]
    med_w = statistics.median(ws)
    med_h = statistics.median(hs)
    out = []
    n_band = n_split_out = n_kept = 0
    for (x1, y1, x2, y2) in boxes:
        w, h = x2 - x1, y2 - y1
        is_hband = w > ratio * med_w and w > ratio * h
        is_vband = h > ratio * med_h and h > ratio * w
        if is_hband:
            n_band += 1
            k = max(2, int(round(w / med_w)))
            step = w / k
            for i in range(k):
                out.append([x1 + i * step, y1, x1 + (i + 1) * step, y2])
            n_split_out += k
            continue
        elif is_vband:
            n_band += 1
            k = max(2, int(round(h / med_h)))
            step = h / k
            for i in range(k):
                out.append([x1, y1 + i * step, x2, y1 + (i + 1) * step])
            n_split_out += k
            continue
        elif w > ratio * med_w or h > ratio * med_h:
            n_kept += 1
        out.append([x1, y1, x2, y2])
    return out, {"n_band": n_band, "n_split_out": n_split_out, "n_kept_oversize": n_kept,
                 "med_w": med_w, "med_h": med_h}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--zip", default=str(ZIP))
    ap.add_argument("--yolo-out", default=str(WLAB / "data" / "hznu_yolo"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.2)
    args = ap.parse_args(argv)
    zip_path = Path(args.zip)
    if not zip_path.exists():
        sys.exit(f"zip 不存在: {zip_path}")
    t0 = time.time()

    img_root = RAW / MEMBER_DIR
    if args.no_extract and img_root.exists():
        print(f"[zip] 跳过解压（目录已存在）: {img_root}")
    else:
        print(f"[zip] 解压 {zip_path.name} ({zip_path.stat().st_size/1e6:.1f} MB) -> {RAW}")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(RAW)
        print(f"[zip] 解压完成 {time.time()-t0:.1f}s")

    jsons = sorted(img_root.glob("*.json"))
    print(f"[conv] json 文件: {len(jsons)}")

    records = []
    split_agg = {"n_band": 0, "n_split_out": 0, "n_kept_oversize": 0}
    raw_box_total = 0
    img_missing = 0
    examples = []
    for jp in jsons:
        try:
            d = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        boxes = polys_to_boxes(d.get("shapes", []))
        if not boxes:
            continue
        ip = img_root / (jp.stem + ".jpg")
        if not ip.exists():
            img_missing += 1
            continue
        wh = imread_size(ip)
        if wh is None:
            continue
        raw_box_total += len(boxes)
        new_boxes, st = split_merged(boxes)
        for k in split_agg:
            split_agg[k] += st[k]
        if st["n_band"] and len(examples) < 6:
            examples.append((jp.stem, ip, boxes, new_boxes))
        records.append({"image": str(ip), "w": int(wh[0]), "h": int(wh[1]),
                        "boxes": [[round(v, 1) for v in b] for b in new_boxes], "src": "hznu"})
    n_boxes = sum(len(r["boxes"]) for r in records)
    print(f"[conv] 图: {len(records)}  原始多边形: {raw_box_total}  输出框: {n_boxes}  缺图: {img_missing}")
    print(f"[conv] 长条拆分: {split_agg['n_band']} 处 => {split_agg['n_split_out']} 框；"
          f"保留的非条状大框: {split_agg['n_kept_oversize']}")

    # 统一清单
    man = WLAB / "data" / "manifest_hznu.jsonl"
    with man.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[out] manifest -> {man}")

    # YOLO 数据集（80/20 固定 seed）
    yolo = Path(args.yolo_out)
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (yolo / sub).mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    n_val = max(1, int(round(len(records) * args.val_frac)))
    val_set = set(order[:n_val])
    for i, r in enumerate(records):
        split = "val" if i in val_set else "train"
        ip = Path(r["image"])
        dst = yolo / "images" / split / ip.name
        if not dst.exists():
            shutil.copy2(ip, dst)
        lines = []
        for b in r["boxes"]:
            cx = (b[0] + b[2]) / 2.0 / r["w"]
            cy = (b[1] + b[3]) / 2.0 / r["h"]
            bw = (b[2] - b[0]) / r["w"]
            bh = (b[3] - b[1]) / r["h"]
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (yolo / "labels" / split / (ip.stem + ".txt")).write_text(
            ("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    root = str(yolo.resolve()).replace("\\", "/")
    (yolo / "data.yaml").write_text(
        f"# hznu facade window detection (YOLO)\npath: {root}\ntrain: images/train\nval: images/val\n"
        f"names:\n  0: window\n", encoding="utf-8")
    print(f"[out] YOLO 集 -> {yolo} (train={len(records)-n_val}, val={n_val})")

    # 统计
    all_w = np.array([b[2] - b[0] for r in records for b in r["boxes"]], dtype=np.float64)
    all_h = np.array([b[3] - b[1] for r in records for b in r["boxes"]], dtype=np.float64)
    per_img = [len(r["boxes"]) for r in records]

    def pct(a, q):
        return float(np.percentile(a, q))

    stats = {
        "zip_bytes": zip_path.stat().st_size,
        "images": len(records),
        "window_boxes": n_boxes,
        "raw_polygon_boxes": raw_box_total,
        "split": split_agg,
        "train": len(records) - n_val,
        "val": n_val,
        "per_image_boxes": {
            "p10": pct(per_img, 10), "p50": pct(per_img, 50), "p90": pct(per_img, 90),
            "max": int(max(per_img)),
        },
        "box_w_px": {"p10": pct(all_w, 10), "p25": pct(all_w, 25), "p50": pct(all_w, 50),
                     "p75": pct(all_w, 75), "p90": pct(all_w, 90), "p99": pct(all_w, 99),
                     "max": float(all_w.max())},
        "box_h_px": {"p10": pct(all_h, 10), "p25": pct(all_h, 25), "p50": pct(all_h, 50),
                     "p75": pct(all_h, 75), "p90": pct(all_h, 90), "p99": pct(all_h, 99),
                     "max": float(all_h.max())},
        "min_side": MIN_SIDE, "split_ratio": 2.5, "seed": args.seed,
    }
    (WLAB / "data" / "hznu_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    (yolo / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[stats] " + json.dumps(stats, ensure_ascii=False, indent=1))

    # 长条拆分样例可视化
    if examples:
        panels = []
        for (stem, ip, boxes, new_boxes) in examples:
            img = imread_u(ip)
            if img is None:
                continue
            scale = min(520.0 / img.shape[1], 520.0 / img.shape[0], 1.0)
            vis = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
            for b in boxes:
                cv2.rectangle(vis, (int(b[0] * scale), int(b[1] * scale)),
                              (int(b[2] * scale), int(b[3] * scale)), (255, 0, 0), 2)
            for b in new_boxes:
                cv2.rectangle(vis, (int(b[0] * scale), int(b[1] * scale)),
                              (int(b[2] * scale), int(b[3] * scale)), (0, 255, 0), 1)
            vis = cv2.copyMakeBorder(vis, 22, 0, 0, max(0, 600 - vis.shape[1]),
                                     cv2.BORDER_CONSTANT, value=(20, 20, 20))
            cv2.putText(vis, stem, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(vis)
        if panels:
            hh = max(p.shape[0] for p in panels)
            panels = [cv2.copyMakeBorder(p, 0, hh - p.shape[0], 0, 0, cv2.BORDER_CONSTANT,
                                         value=(20, 20, 20)) for p in panels]
            imwrite_u(WLAB / "data" / "hznu_split_examples.jpg", np.hstack(panels))
            print(f"[vis] -> {WLAB / 'data' / 'hznu_split_examples.jpg'}")
    print(f"[done] {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
