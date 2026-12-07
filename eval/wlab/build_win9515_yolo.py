# -*- coding: utf-8 -*-
"""build_win9515_yolo.py —— 把 9515 张"单窗裁剪"数据集整理成 YOLO 单类集（class 0 = window）。

注意：这批图**每张只有一扇窗、而且框很大**（窗宽占图中位 46%），
它不是"立面场景"，直接训会把模型带成"大窗检测器"。
所以这里只整理成标准集，用于"**在有监督下测一下它到底有没有价值**"：
  1) 先在 valid 上测现有模型 → 基线
  2) 用它微调若干轮 → 再测 valid + 我们的 ladder/oblique
  3) 如果把我们基准搞坏，就不用；保持诚实结论。
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

SRC = Path(r"D:\Desktop\无人系统\MiniCPM-V\YOLO算法城市建筑窗户目标检测数据集-9515张-标注类别为窗户-窗户")
OUT = Path(__file__).resolve().parent / "data" / "win9515_yolo"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = {}
    for split in ("train", "valid", "test"):
        si, li = OUT / "images" / split, OUT / "labels" / split
        si.mkdir(parents=True, exist_ok=True)
        li.mkdir(parents=True, exist_ok=True)
        cnt = 0
        for lp in sorted((SRC / split / "labels").glob("*.txt")):
            ip = SRC / split / "images" / (lp.stem + ".jpg")
            if not ip.exists():
                continue
            lines = []
            for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                p = line.split()
                if len(p) >= 5:
                    lines.append("0 " + " ".join(p[1:5]) + "\n")   # 两类合并成 0
            if not lines:
                continue
            dst_i = si / ip.name
            if not dst_i.exists():
                try:
                    os.link(ip, dst_i)
                except Exception:
                    shutil.copy2(ip, dst_i)
            (li / (lp.stem + ".txt")).write_text("".join(lines), encoding="utf-8")
            cnt += 1
        n[split] = cnt
        print("%s: %d 图" % (split, cnt))
    (OUT / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/valid\ntest: images/test\nnc: 1\nnames: ['window']\n" % OUT,
        encoding="utf-8")
    print("总:", n, "->", OUT)


if __name__ == "__main__":
    main()
