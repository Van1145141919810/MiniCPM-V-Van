# -*- coding: utf-8 -*-
"""build_finetune_set.py —— 造"域自适应微调"混合集：dsC 旧数据 7 : 新域数据 3。

新域数据 = 演示视频 v1/v2 抽帧（自动标注，已抽查）+ 水平翻转增强。
目的：让 dsC 模型认识"夜间/室内玻璃门 + 大尺度目标"，同时**不丢**原来的立面窗能力。

输出 data/dsE_finetune/{images,labels}/{train,val} + data.yaml
"""
from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

LAB = Path(__file__).resolve().parent
SRC_OLD = LAB / "data" / "dsC_cmp_fe_hznu_dist"
SRC_NEW = LAB / "data" / "domain_v1v2"
OUT = LAB / "data" / "dsE_finetune"
N_OLD_TRAIN, N_OLD_VAL = 500, 100
NEWAUG = 2          # 新域每张生成 2 个变体（原图 + 翻转）


def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(p, bgr, q=92):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    buf.tofile(str(p))


def link_or_copy(src, dst):
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def split_of(p: Path):
    # dsC 的目录结构 images/train|val
    return "train" if "train" in p.parts else "val"


def main():
    random.seed(0)
    for sub in ("train", "val"):
        for kind in ("images", "labels"):
            (OUT / kind / sub).mkdir(parents=True, exist_ok=True)

    old_imgs = sorted((SRC_OLD / "images" / "train").glob("*.jpg"))
    old_val = sorted((SRC_OLD / "images" / "val").glob("*.jpg"))
    random.shuffle(old_imgs); random.shuffle(old_val)
    n_old = 0
    for ip in old_imgs[:N_OLD_TRAIN] + old_val[:N_OLD_VAL]:
        sub = "train" if ip in old_imgs[:N_OLD_TRAIN] else "val"
        stem = "old_" + ip.stem
        link_or_copy(ip, OUT / "images" / sub / (stem + ".jpg"))
        lp = SRC_OLD / "labels" / sub / (ip.stem + ".txt")
        if lp.exists():
            shutil.copy2(lp, OUT / "labels" / sub / (stem + ".txt"))
        else:
            (OUT / "labels" / sub / (stem + ".txt")).write_text("", encoding="utf-8")
        n_old += 1

    new_imgs = sorted((SRC_NEW / "images").glob("*.jpg"))
    n_new = 0
    for k, ip in enumerate(new_imgs):
        lp = SRC_NEW / "labels" / (ip.stem + ".txt")
        if not lp.exists():
            continue
        lines = lp.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        img = imread_u(ip)
        if img is None:
            continue
        # 变体0：原图；变体1：水平翻转（框也要翻）
        for v in range(NEWAUG):
            sub = "train" if (k % 5 != 0) else "val"
            stem = "new_%s_v%d" % (ip.stem, v)
            if v == 1:
                imgv = cv2.flip(img, 1)
                out_lines = []
                for ln in lines:
                    p = ln.split()
                    if len(p) < 5:
                        continue
                    p[1] = "%.6f" % (1.0 - float(p[1]))
                    out_lines.append(" ".join(p))
            else:
                imgv = img
                out_lines = lines
            imwrite_u(OUT / "images" / sub / (stem + ".jpg"), imgv)
            (OUT / "labels" / sub / (stem + ".txt")).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            n_new += 1

    yaml = ("path: %s\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['window']\n" % OUT)
    (OUT / "data.yaml").write_text(yaml, encoding="utf-8")
    tr = len(list((OUT / "images" / "train").glob("*.jpg")))
    va = len(list((OUT / "images" / "val").glob("*.jpg")))
    print("dsE_finetune: train=%d val=%d （旧数据 %d，新域 %d）" % (tr, va, n_old, n_new))


if __name__ == "__main__":
    main()
