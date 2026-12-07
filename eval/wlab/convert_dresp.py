# -*- coding: utf-8 -*-
"""convert_dresp.py —— 把 DRespNeT（Roboflow YOLOv8 实例分割导出）里的窗口类转成框清单。

来源: data/drespnet_raw/drespnet_yolov8_instseg.zip（725 图 640x640，MIT license，28 类）
只取两类：20 = entry_window_accessible, 21 = entry_window_blocked，统一作为 window。

产物:
  data/drespnet_raw/instseg/          解压目录
  data/manifest_dresp.jsonl           统一清单（image 绝对路径 + 像素框）
  data/dresp_stats.json               统计
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

WLAB = Path(r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab")
RAW = WLAB / "data" / "drespnet_raw"
ZIP = RAW / "drespnet_yolov8_instseg.zip"
WIN_NAMES = {"entry_window_accessible", "entry_window_blocked"}
MIN_SIDE = 8


def main(argv=None):
    t0 = time.time()
    if not ZIP.exists():
        sys.exit(f"zip 不存在: {ZIP}")
    out_root = RAW / "instseg"
    if not (out_root / "data.yaml").exists():
        print(f"[zip] 解压 {ZIP.name} -> {out_root}")
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(out_root)
    else:
        print(f"[zip] 已解压: {out_root}")

    import yaml
    meta = yaml.safe_load((out_root / "data.yaml").read_text(encoding="utf-8"))
    names = meta["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    win_ids = [i for i, n in enumerate(names) if str(n).strip() in WIN_NAMES]
    print("[conv] window class ids:", [(i, names[i]) for i in win_ids])
    if not win_ids:
        sys.exit("没找到 entry_window_* 类")

    from PIL import Image
    records = []
    n_poly = 0
    for split in ["train", "valid", "test"]:
        img_dir = out_root / split / "images"
        lbl_dir = out_root / split / "labels"
        if not img_dir.exists():
            continue
        for lp in sorted(lbl_dir.glob("*.txt")):
            ip = img_dir / (lp.stem + ".jpg")
            if not ip.exists():
                ip = img_dir / (lp.stem + ".png")
            if not ip.exists():
                continue
            try:
                with Image.open(ip) as im:
                    w, h = im.size
            except Exception:
                continue
            boxes = []
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 7:  # cls + 至少 3 个点
                    continue
                cls = int(float(parts[0]))
                if cls not in win_ids:
                    continue
                coords = np.array([float(v) for v in parts[1:]], dtype=np.float64)
                pts = coords[: len(coords) // 2 * 2].reshape(-1, 2) * np.array([w, h])
                if len(pts) < 3:
                    continue
                x1, y1 = pts[:, 0].min(), pts[:, 1].min()
                x2, y2 = pts[:, 0].max(), pts[:, 1].max()
                if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
                    continue
                boxes.append([round(float(x1), 1), round(float(y1), 1),
                              round(float(x2), 1), round(float(y2), 1)])
                n_poly += 1
            if boxes:
                records.append({"image": str(ip), "w": int(w), "h": int(h),
                                "boxes": boxes, "src": "dresp"})

    man = WLAB / "data" / "manifest_dresp.jsonl"
    with man.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    all_w = np.array([b[2] - b[0] for r in records for b in r["boxes"]], dtype=np.float64)
    all_h = np.array([b[3] - b[1] for r in records for b in r["boxes"]], dtype=np.float64)
    per_img = [len(r["boxes"]) for r in records]

    def pct(a, q):
        return float(np.percentile(a, q))

    stats = {
        "zip_bytes": ZIP.stat().st_size,
        "images_with_window": len(records),
        "window_boxes": int(len(all_w)),
        "per_image_boxes": {"p10": pct(per_img, 10), "p50": pct(per_img, 50),
                            "p90": pct(per_img, 90), "max": int(max(per_img))},
        "box_w_px": {"p10": pct(all_w, 10), "p25": pct(all_w, 25), "p50": pct(all_w, 50),
                     "p75": pct(all_w, 75), "p90": pct(all_w, 90), "max": float(all_w.max())},
        "box_h_px": {"p10": pct(all_h, 10), "p25": pct(all_h, 25), "p50": pct(all_h, 50),
                     "p75": pct(all_h, 75), "p90": pct(all_h, 90), "max": float(all_h.max())},
        "window_class_ids": win_ids,
        "window_class_names": [names[i] for i in win_ids],
    }
    (WLAB / "data" / "dresp_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[conv] " + json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"[out] manifest -> {man}  ({time.time()-t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
