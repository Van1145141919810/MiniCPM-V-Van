# -*- coding: utf-8 -*-
"""prod_check.py —— 用"生产代码本身"（mcpv.window_finder.WindowFinder.find）跑阶梯图。

和 bench_ladder 的区别：
    bench_ladder 是**拆开测**每个模型（seg / gdino），看能力上限；
    这里跑的是**操作员真正看到的那一路**：候选融合 → 选一个框 → 给距离和一句话。
    所以这才是"45 m 时按 I，屏幕上会出现什么"的答案。

前提：模型服务已在 127.0.0.1:8099 常驻（否则 find() 会自己 spawn，本沙箱下会卡）。

用法
  C:\\miniforge3\\envs\\mcpv\\python.exe eval\\wlab\\prod_check.py ^
      --images eval\\wlab\\out\\ladder\\win04_d045.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(LAB))

from lab_common import imread_u, draw_boxes, imwrite_u, match            # noqa: E402
from mcpv.window_finder import WindowFinder                             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--gt-dir", default=str(LAB / "out" / "ladder"))
    ap.add_argument("--outdir", default=str(LAB / "out" / "prod"))
    ap.add_argument("--iou", type=float, default=0.3)
    a = ap.parse_args()

    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    wf = WindowFinder(use_dot=False, use_seg=True, use_gdino=True)
    rows = []
    for p in a.images:
        img = imread_u(p)
        r = wf.find(img)                       # 生产默认：GDINO short=400
        stem = Path(p).stem
        gtp = Path(a.gt_dir) / (stem + "_gt.json")
        gt = []
        if gtp.exists():
            gt = json.loads(gtp.read_text(encoding="utf-8"))["boxes"]
        box = r.get("box")
        hit = None
        if box and gt:
            tp, fp, fn, _ = match(gt, [[box[0], box[1], box[2], box[3], 1.0]], a.iou)
            hit = bool(tp)
        print("%-16s ok=%s src=%-6s box=%s  dist=%s m  hit_gt=%s  %s"
              % (stem, r.get("ok"), r.get("source"), [round(v) for v in box] if box else None,
                 r.get("dist_m"), hit, r.get("text", "")[:60]))
        print("                 ms=%s" % r.get("ms"))
        rows.append({"case": stem, "ok": r.get("ok"), "source": r.get("source"),
                     "box": box, "dist_m": r.get("dist_m"), "hit_gt": hit,
                     "text": r.get("text"), "ms": r.get("ms"), "n_gt": len(gt)})
        # 可视化
        out = img.copy()
        if gt:
            out = draw_boxes(out, gt, (0, 255, 0), 2, False)
        if box:
            out = draw_boxes(out, [[box[0], box[1], box[2], box[3]]], (0, 0, 255), 3, False)
        imwrite_u(outdir / (stem + "_prod.jpg"), out)
    wf.close()
    (LAB / "out" / "prod_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                                   encoding="utf-8")
    print("\n写好 %s" % (LAB / "out" / "prod_results.json"))


if __name__ == "__main__":
    main()
