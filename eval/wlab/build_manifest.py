# -*- coding: utf-8 -*-
"""build_manifest.py —— 把各来源的检测标注整理成统一 JSONL 清单（像素坐标框）。

清单每行: {"image": 绝对路径, "w": 宽, "h": 高, "boxes": [[x1,y1,x2,y2], ...], "src": 名称}

用法:
  python build_manifest.py --kind cmp  --out data/manifest_cmp.jsonl
  python build_manifest.py --kind fe   --out data/manifest_fe.jsonl --root data/facadeelements_raw/<解压目录>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread_size(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return img.shape[1], img.shape[0]


def yolo_txt_to_px(txt_path, w, h):
    boxes = []
    p = Path(txt_path)
    if not p.exists():
        return boxes
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        x1 = max(0.0, min(w - 1.0, x1)); x2 = max(0.0, min(w - 1.0, x2))
        y1 = max(0.0, min(h - 1.0, y1)); y2 = max(0.0, min(h - 1.0, y2))
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            boxes.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
    return boxes


def build_cmp(root):
    """CMP 转好的 YOLO 集: images_all + labels/{train,val}/*.txt"""
    root = Path(root)
    img_dir = root / "images_all"
    label_dirs = [root / "labels" / "train", root / "labels" / "val"]
    txts = {}
    for d in label_dirs:
        for t in d.glob("*.txt"):
            txts[t.stem] = t
    out = []
    for img in sorted(img_dir.glob("*.jpg")):
        stem = img.stem
        if stem not in txts:
            continue
        wh = imread_size(img)
        if wh is None:
            continue
        w, h = wh
        boxes = yolo_txt_to_px(txts[stem], w, h)
        if not boxes:
            continue
        out.append({"image": str(img), "w": w, "h": h, "boxes": boxes, "src": "cmp"})
    return out


def find_fe_root(root):
    """FacadeElements 解压后可能带一层目录；找到含 data.yaml 的目录。"""
    root = Path(root)
    cands = list(root.rglob("data.yaml")) + list(root.rglob("dataset.yaml"))
    if not cands:
        raise SystemExit(f"在 {root} 下没找到 data.yaml，无法确定 FacadeElements 数据集根目录")
    return cands[0].parent


def build_fe(root, only_window=True):
    ds = find_fe_root(root)
    meta = yaml.safe_load((ds / "data.yaml").read_text(encoding="utf-8"))
    names = meta.get("names")
    if isinstance(names, dict):
        names = {int(k): v for k, v in names.items()}
        names_list = [names[k] for k in sorted(names)]
    else:
        names_list = list(names)
    print(f"[fe] dataset root: {ds}")
    print(f"[fe] names: {names_list}")
    win_idx = [i for i, n in enumerate(names_list) if str(n).strip().lower() == "window"]
    if not win_idx:
        # 放宽匹配: 包含 window 字样
        win_idx = [i for i, n in enumerate(names_list) if "window" in str(n).lower()]
    if not win_idx:
        raise SystemExit(f"没找到 Window 类，names={names_list}")
    print(f"[fe] window class index: {win_idx}")
    split_dirs = []
    for split_key in ("train", "val", "valid", "test"):
        v = meta.get(split_key)
        if not v:
            continue
        cands = []
        p = Path(v)
        if not p.is_absolute():
            cands.append(ds / v)
        else:
            cands.append(p)
        # Roboflow 导出 data.yaml 里常写 ../train/images，而 zip 解压后 train 就在根下
        cands.append(ds / split_key)
        cands.append(ds / split_key / "images")
        for c in cands:
            try:
                c = c.resolve()
            except Exception:
                pass
            if c.exists() and c.is_dir():
                split_dirs.append(c)
                break
    # 兜底/补漏：直接扫目录（data.yaml 里 val 写成 ../valid/images 这类路径时容易漏）
    for s in ("train", "valid", "val", "test"):
        for c in (ds / s / "images", ds / s):
            if c.exists() and c.is_dir():
                if not any(str(c) == str(x) or str(x).startswith(str(c)) for x in split_dirs):
                    split_dirs.append(c)
                break
    split_dirs = list(dict.fromkeys(split_dirs))
    print(f"[fe] split dirs: {[str(p) for p in split_dirs]}")
    out = []
    for split_dir in split_dirs:
        if not split_dir.exists():
            continue
        # images 目录可能是 split_dir/images（Roboflow 标准）或 split_dir 本身
        if (split_dir / "images").is_dir():
            bases = [split_dir / "images"]
        else:
            bases = [split_dir]
        for base in bases:
            if not base.exists() or not base.is_dir():
                continue
            for img in sorted(p for p in base.rglob("*") if p.suffix.lower() in IMG_EXTS):
                # 标签路径：同级 images -> labels
                parts = list(img.parts)
                if "images" in parts:
                    idx = len(parts) - 1 - parts[::-1].index("images")
                    lbl = Path(*parts[:idx], "labels", *parts[idx + 1:]).with_suffix(".txt")
                else:
                    lbl = img.with_suffix(".txt")
                    if not lbl.exists():
                        lbl = split_dir / "labels" / (img.stem + ".txt")
                if not lbl.exists():
                    continue
                wh = imread_size(img)
                if wh is None:
                    continue
                w, h = wh
                boxes = []
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    parts2 = line.split()
                    if len(parts2) < 5:
                        continue
                    cls = int(float(parts2[0]))
                    if only_window and cls not in win_idx:
                        continue
                    cx, cy, bw, bh = (float(v) for v in parts2[1:5])
                    x1 = (cx - bw / 2) * w; x2 = (cx + bw / 2) * w
                    y1 = (cy - bh / 2) * h; y2 = (cy + bh / 2) * h
                    if x2 - x1 < 4 or y2 - y1 < 4:
                        continue
                    boxes.append([round(max(0, x1), 1), round(max(0, y1), 1),
                                  round(min(w, x2), 1), round(min(h, y2), 1)])
                if boxes:
                    out.append({"image": str(img), "w": w, "h": h, "boxes": boxes, "src": "fe"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["cmp", "fe"])
    ap.add_argument("--root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="最多保留多少张(0=全部)")
    args = ap.parse_args(argv)

    project = Path(r"D:\Desktop\无人系统\MiniCPM-V")
    wlab = project / "eval" / "wlab"
    if args.kind == "cmp":
        recs = build_cmp(wlab / "data" / "cmp_facade_yolo")
    else:
        root = Path(args.root) if args.root else (wlab / "data" / "facadeelements_raw")
        recs = build_fe(root)
    if args.limit:
        recs = recs[:args.limit]
    out = Path(args.out)
    if not out.is_absolute():
        out = wlab / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_boxes = sum(len(r["boxes"]) for r in recs)
    print(f"[manifest] kind={args.kind} images={len(recs)} boxes={n_boxes} -> {out}")
    w = np.array([b[2] - b[0] for r in recs for b in r["boxes"]], dtype=np.float64)
    h = np.array([b[3] - b[1] for r in recs for b in r["boxes"]], dtype=np.float64)
    if len(w):
        print("[manifest] 源图窗宽 px 分位: p10=%.1f p25=%.1f p50=%.1f p75=%.1f p90=%.1f max=%.1f"
              % tuple(np.percentile(w, [10, 25, 50, 75, 90]).tolist() + [w.max()]))
        print("[manifest] 源图窗高 px 分位: p10=%.1f p25=%.1f p50=%.1f p75=%.1f p90=%.1f max=%.1f"
              % tuple(np.percentile(h, [10, 25, 50, 75, 90]).tolist() + [h.max()]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
