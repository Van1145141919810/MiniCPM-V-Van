# -*- coding: utf-8 -*-
"""make_win9515_scenes.py —— 用 9515 张"单窗裁剪图"合成"整面楼"训练场景。

为什么这么做
    新数据集（9515 张，640×640）每张只有**一扇窗**（框占画面中位 46%），
    它不是"立面场景"，不能直接当检测集用；但它是一批**窗外观样本库**。
    于是：随机取 6~14 扇窗，按 28~120 px 的尺度贴到 1920×1080 画布上，
    背景用真实立面照（hznu/CMP）的模糊拉伸版 → 得到"很多窗、目标尺度正确"的训练帧。

输出
    data/dsF_win9515_scenes/{images,labels}/{train,val} + data.yaml
"""
from __future__ import annotations

import argparse
import glob
import random
from pathlib import Path

import cv2
import numpy as np

LAB = Path(__file__).resolve().parent
SRC = Path(r"D:\Desktop\无人系统\MiniCPM-V\YOLO算法城市建筑窗户目标检测数据集-9515张-标注类别为窗户-窗户")
W, H = 1920, 1080


def imread_u(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_u(p, bgr, q=92):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    buf.tofile(str(p))


def load_windows(split="train"):
    """返回 [(crop_bgr, box_xyxy_in_crop)]，crop 已按标注框外扩 12%。"""
    out = []
    imgdir = SRC / split / "images"
    labdir = SRC / split / "labels"
    for lp in sorted(labdir.glob("*.txt")):
        ip = imgdir / (lp.stem + ".jpg")
        if not ip.exists():
            continue
        img = imread_u(ip)
        if img is None:
            continue
        h, w = img.shape[:2]
        lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            continue
        # 取面积最大的框（这些图基本只有一扇窗）
        best = None
        for line in lines:
            p = line.split()
            if len(p) < 5:
                continue
            cx, cy, bw, bh = [float(v) for v in p[1:5]]
            a = bw * bh
            if best is None or a > best[2]:
                best = (cx, cy, a, bw, bh)
        if best is None:
            continue
        cx, cy, _, bw, bh = best
        x1 = (cx - bw / 2) * w; x2 = (cx + bw / 2) * w
        y1 = (cy - bh / 2) * h; y2 = (cy + bh / 2) * h
        mx = 0.12 * (x2 - x1); my = 0.12 * (y2 - y1)
        x1 = max(0, int(x1 - mx)); y1 = max(0, int(y1 - my))
        x2 = min(w, int(x2 + mx)); y2 = min(h, int(y2 + my))
        if x2 - x1 < 24 or y2 - y1 < 24:
            continue
        out.append((img[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)))
    return out


def load_backgrounds():
    """真实立面照（模糊拉伸）当背景，另加一部分"纯墙面+噪声"。"""
    bgs = []
    for pat in (str(LAB / "data" / "hznu_facade_raw" / "**" / "*.jpg"),
                str(LAB / "data" / "cmp_facade_raw" / "*.jpg"),
                str(LAB / "data" / "win04_1920.jpg")):
        for p in glob.glob(pat, recursive=True)[:200]:
            im = imread_u(p)
            if im is None:
                continue
            im = cv2.resize(im, (W // 2, H // 2))
            im = cv2.GaussianBlur(im, (0, 0), 12)
            im = cv2.resize(im, (W, H))
            im = (im.astype(np.float32) * 0.75).astype(np.uint8)
            bgs.append(im)
    return bgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=1500)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--win-min", type=int, default=28)
    ap.add_argument("--win-max", type=int, default=120)
    ap.add_argument("--win-per-scene", type=str, default="6,14")
    ap.add_argument("--out", default=str(LAB / "data" / "dsF_win9515_scenes"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed)

    print("加载窗样本库 ...")
    wins = load_windows("train")
    print("窗样本:", len(wins))
    print("加载背景 ...")
    bgs = load_backgrounds()
    print("背景:", len(bgs))

    out = Path(a.out)
    for sub in ("train", "val"):
        (out / "images" / sub).mkdir(parents=True, exist_ok=True)
        (out / "labels" / sub).mkdir(parents=True, exist_ok=True)

    lo, hi = [int(x) for x in a.win_per_scene.split(",")]
    n_val = int(a.scenes * a.val_ratio)
    kept = 0

    def wall_color(crop):
        """从窗裁剪图的四边取中位色 = 墙面颜色"""
        e = 4
        px = np.concatenate([crop[:e].reshape(-1, 3), crop[-e:].reshape(-1, 3),
                             crop[:, :e].reshape(-1, 3), crop[:, -e:].reshape(-1, 3)])
        return np.median(px, axis=0).astype(np.uint8)

    for si in range(a.scenes):
        sub = "val" if si < n_val else "train"
        # ---- 规则网格立面（不是随机撒点）：行/列 + 等间距 ----
        rows = random.randint(3, 6)
        cols = random.randint(5, 12)
        cw, ch = W / cols, H / rows
        # 背景：真实立面照的强模糊拉伸版（与 dsC 合成集一致的分布），提亮一点避免发黑
        if bgs:
            canvas = bgs[random.randrange(len(bgs))].copy()
            k = random.uniform(0.9, 1.25)
            canvas = np.clip(canvas.astype(np.float32) * k, 0, 255).astype(np.uint8)
        else:
            ref = wins[random.randrange(len(wins))][0]
            canvas = np.tile(wall_color(ref), (H, W, 1)).astype(np.uint8)
        noise = np.random.randint(-5, 6, (H, W, 1), dtype=np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        lines = []
        for r in range(rows):
            for c in range(cols):
                if random.random() < 0.06:      # 6% 空位（有的墙没有窗）
                    continue
                crop, _box = wins[random.randrange(len(wins))]
                tw = int(cw * random.uniform(0.35, 0.72))
                s = tw / float(crop.shape[1])
                th = max(10, int(crop.shape[0] * s))
                if tw < 10 or th < 10 or tw > cw - 4 or th > ch - 4:
                    continue
                # 居中 + 抖动
                cx = int(c * cw + cw / 2 + random.uniform(-0.12, 0.12) * cw)
                cy = int(r * ch + ch / 2 + random.uniform(-0.10, 0.10) * ch)
                x = cx - tw // 2; y = cy - th // 2
                if x < 2 or y < 2 or x + tw > W - 2 or y + th > H - 2:
                    continue
                small = cv2.resize(crop, (tw, th),
                                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                canvas[y:y + th, x:x + tw] = small
                lines.append("0 %.6f %.6f %.6f %.6f\n" % ((x + tw / 2) / W, (y + th / 2) / H, tw / W, th / H))
        if len(lines) < 4:
            continue
        name = "sc_%05d" % si
        imwrite_u(out / "images" / sub / (name + ".jpg"), canvas)
        (out / "labels" / sub / (name + ".txt")).write_text("".join(lines), encoding="utf-8")
        kept += 1
        if kept % 300 == 0:
            print("  生成 %d" % kept)

    (out / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['window']\n" % out,
        encoding="utf-8")
    tr = len(list((out / "images" / "train").glob("*.jpg")))
    va = len(list((out / "images" / "val").glob("*.jpg")))
    print("dsF: train=%d val=%d -> %s" % (tr, va, out))


if __name__ == "__main__":
    main()
