# -*- coding: utf-8 -*-
"""检查 Xpitfire/cmp_facade parquet 数据集结构与标注编码。
用法: python inspect_cmp_facade.py
输出: 列名/dtype、样本结构、图像模式/尺寸、标签调色板或 RGB 颜色统计。
"""
import io
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

RAW = r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\data\cmp_facade_raw"
OUT = r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab\data\inspect"
os.makedirs(OUT, exist_ok=True)


def to_pil(obj):
    """HF Image 特征在 parquet 里是 {bytes, path} 结构；兼容 bytes / path 字符串。"""
    if isinstance(obj, dict):
        b = obj.get("bytes")
        if b is not None:
            return Image.open(io.BytesIO(b))
        p = obj.get("path")
        if p is not None:
            return Image.open(p)
    if isinstance(obj, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(obj)))
    if isinstance(obj, str):
        return Image.open(obj)
    raise TypeError(f"unsupported image cell: {type(obj)}")


def label_array(img):
    """把标签图转成 class id 数组(与 Image 同尺寸的 HxW)。"""
    if img.mode == "P":
        return np.array(img), ("P", img.getpalette())
    if img.mode == "L":
        return np.array(img), ("L", None)
    if img.mode == "RGB":
        return np.array(img), ("RGB", None)
    img2 = img.convert("P")
    return np.array(img2), ("converted-P", img2.getpalette())


def main():
    for split in ["train", "eval", "test"]:
        path = os.path.join(RAW, split + ".parquet")
        if not os.path.exists(path):
            print(f"[MISS] {path}")
            continue
        df = pd.read_parquet(path)
        print("=" * 78)
        print(f"split={split}  file={os.path.basename(path)}  rows={len(df)}")
        print("columns:", list(df.columns))
        print("dtypes:", {c: str(t) for c, t in df.dtypes.items()})
        for c in df.columns:
            v = df[c].iloc[0]
            print(f"  col '{c}': cell type={type(v)}", end="")
            if isinstance(v, dict):
                print(" keys=", list(v.keys()),
                      " lens=", {k: (len(x) if isinstance(x, (bytes, bytearray)) else x) for k, x in v.items()},
                      " ctypes=", {k: type(x).__name__ for k, x in v.items()})
            else:
                print()

        # 逐样本统计
        n = len(df)
        img_modes = Counter()
        lbl_modes = Counter()
        img_sizes = Counter()
        lbl_sizes = Counter()
        color_counter = Counter()
        palettes = {}
        for i in range(min(n, 40)):
            im = to_pil(df["pixel_values"].iloc[i])
            lb = to_pil(df["label"].iloc[i])
            img_modes[im.mode] += 1
            lbl_modes[lb.mode] += 1
            img_sizes[im.size] += 1
            lbl_sizes[lb.size] += 1
            arr, meta = label_array(lb)
            kind, pal = meta
            if kind == "P" and pal:
                triples = [tuple(pal[j:j + 3]) for j in range(0, min(len(pal), 256 * 3), 3)]
                used = np.unique(arr)
                cols = Counter({idx: int((arr == idx).sum()) for idx in used})
                color_counter.update(cols)
                palettes[split] = (meta[0], triples[:16], [int(x) for x in used])
            else:
                flat = arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr.reshape(-1, 1)
                uq, cnt = np.unique(flat, axis=0, return_counts=True)
                color_counter.update({tuple(int(x) for x in uq[j]): int(cnt[j]) for j in range(len(uq))})
        print("  pixel_values modes:", dict(img_modes))
        print("  label modes:", dict(lbl_modes))
        print("  image sizes (top):", img_sizes.most_common(5))
        print("  label sizes (top):", lbl_sizes.most_common(5))
        if split in palettes:
            kind, triples, used = palettes[split]
            print(f"  label is palette image ({kind}); used indices={used}")
            print("  palette[0:16]:", triples)
        print("  label color/idx counts (top 16):")
        for k, v in color_counter.most_common(16):
            print("    ", k, "->", v)

        # 保存一条样本到 inspect 目录，便于人工看
        im = to_pil(df["pixel_values"].iloc[0])
        lb = to_pil(df["label"].iloc[0])
        im.save(os.path.join(OUT, f"{split}_sample0_image.png"))
        lb.save(os.path.join(OUT, f"{split}_sample0_label.png"))
        # 叠加可视化（把标签做成彩色索引图，另存为纯索引数组的 png 副本）
        arr, _ = label_array(lb)
        print("  sample0 image:", im.mode, im.size, "label:", lb.mode, lb.size,
              "label unique:", len(np.unique(arr)))
        print()

    print("OK")


if __name__ == "__main__":
    sys.exit(main())
