# -*- coding: utf-8 -*-
"""build_closeup_mix.py —— 用 9515 数据集补"大窗/近距离"样本（它真正的用处）。

实测结论（先摆出来）
    dsE 在这个 640×640 单窗集上只有 mAP50=0.12 / R=0.19 —— 因为这些图的窗
    **占画面 46%**（300~600 px），正好是我们模型的已知盲区（win08 特写 0 框、v2 最后 2 秒 0 框）。
    所以它的价值不是"多 9000 张窗"，而是"**大尺度样本**"。

做法
    混合集 = 大窗裁剪 1200 张（直接原生用）+ 旧 dsC 采样 600 张（防遗忘），
    从 dsE 微调 3 轮，lr=2e-4，imgsz=1280。
"""
from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

LAB = Path(__file__).resolve().parent
SRC_NEW = LAB / "data" / "win9515_yolo"
SRC_OLD = LAB / "data" / "dsC_cmp_fe_hznu_dist"
OUT = LAB / "data" / "dsG_closeup_mix"
N_NEW, N_OLD = 1200, 600


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def main():
    random.seed(1)
    for sub in ("train", "val"):
        for k in ("images", "labels"):
            (OUT / k / sub).mkdir(parents=True, exist_ok=True)

    new_tr = sorted((SRC_NEW / "images" / "train").glob("*.jpg"))
    new_va = sorted((SRC_NEW / "images" / "valid").glob("*.jpg"))
    old_tr = sorted((SRC_OLD / "images" / "train").glob("*.jpg"))
    old_va = sorted((SRC_OLD / "images" / "val").glob("*.jpg"))
    random.shuffle(new_tr); random.shuffle(old_tr); random.shuffle(old_va)

    n = 0
    for ip in new_tr[:N_NEW]:
        lp = SRC_NEW / "labels" / "train" / (ip.stem + ".txt")
        if not lp.exists():
            continue
        link(ip, OUT / "images" / "train" / ("big_" + ip.name))
        (OUT / "labels" / "train" / ("big_" + ip.stem + ".txt")).write_text(
            lp.read_text(encoding="utf-8"), encoding="utf-8")
        n += 1
    for ip in new_va[:200]:
        lp = SRC_NEW / "labels" / "valid" / (ip.stem + ".txt")
        if not lp.exists():
            continue
        link(ip, OUT / "images" / "val" / ("big_" + ip.name))
        (OUT / "labels" / "val" / ("big_" + ip.stem + ".txt")).write_text(
            lp.read_text(encoding="utf-8"), encoding="utf-8")
    m = 0
    for ip in old_tr[:N_OLD]:
        lp = SRC_OLD / "labels" / "train" / (ip.stem + ".txt")
        if not lp.exists():
            continue
        link(ip, OUT / "images" / "train" / ("small_" + ip.name))
        (OUT / "labels" / "train" / ("small_" + ip.stem + ".txt")).write_text(
            lp.read_text(encoding="utf-8"), encoding="utf-8")
        m += 1
    for ip in old_va[:150]:
        lp = SRC_OLD / "labels" / "val" / (ip.stem + ".txt")
        if not lp.exists():
            continue
        link(ip, OUT / "images" / "val" / ("small_" + ip.name))
        (OUT / "labels" / "val" / ("small_" + ip.stem + ".txt")).write_text(
            lp.read_text(encoding="utf-8"), encoding="utf-8")

    (OUT / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['window']\n" % OUT,
        encoding="utf-8")
    tr = len(list((OUT / "images" / "train").glob("*.jpg")))
    va = len(list((OUT / "images" / "val").glob("*.jpg")))
    print("dsG_closeup_mix: train=%d（大窗 %d + 旧 %d） val=%d" % (tr, n, m, va))


if __name__ == "__main__":
    main()
