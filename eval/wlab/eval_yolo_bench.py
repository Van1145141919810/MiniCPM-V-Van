# -*- coding: utf-8 -*-
"""eval_yolo_bench.py —— 在 lead 的 ladder / oblique 合成基准上评估 YOLO 预测结果。

统一评测口径（lead 2026-12-05 定）：
  - 匹配 IoU >= 0.3（24~54 px 的窗，框边界有数 px 歧义，0.5 太苛刻）
  - 指标只报 recall=TP/|GT|、precision=TP/|det|、n_det 及 TP/FP/FN；不报 AP（21 个 GT 上算 AP 无意义）
  - 预测 conf 固定 0.25（--conf 可调，默认 0.25）
  - 按距离 / yaw / pitch 汇总

输入:
  --pred   yolo_predict.py 输出的 JSONL（每行一张图的 boxes）
  --gt-dir 含 *_gt.json 的目录
      ladder:  {"name","dist_m","win_px","boxes":[[x1,y1,x2,y2],...]}
      oblique: {"name","d","yaw","pitch","boxes":[...], "quads":...}
输出:
  逐图 + 按距离/yaw/pitch 汇总表；可选写 JSON。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

WLAB = Path(r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab")


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def match(gt, det, thr):
    """按 score 降序贪心一对一匹配。"""
    det = sorted(det, key=lambda b: -b[4])
    used = [False] * len(gt)
    tp = 0
    for d in det:
        best, bi = 0.0, -1
        for i, g in enumerate(gt):
            if used[i]:
                continue
            v = iou(d, g)
            if v > best:
                best, bi = v, i
        if bi >= 0 and best >= thr:
            used[bi] = True
            tp += 1
    return tp, len(det) - tp, len(gt) - tp


def new_group():
    return {"gt": 0, "det": 0, "tp": 0, "fp": 0, "fn": 0, "imgs": 0}


def add(group, n_gt, n_det, tp, fp, fn):
    group["gt"] += n_gt
    group["det"] += n_det
    group["tp"] += tp
    group["fp"] += fp
    group["fn"] += fn
    group["imgs"] += 1


def dump(group):
    p = group["tp"] / max(1, group["det"])
    r = group["tp"] / max(1, group["gt"])
    return {"imgs": group["imgs"], "gt": group["gt"], "n_det": group["det"],
            "tp": group["tp"], "fp": group["fp"], "fn": group["fn"],
            "precision": round(p, 4), "recall": round(r, 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="")
    ap.add_argument("--quiet-rows", action="store_true")
    args = ap.parse_args(argv)

    pred_path = Path(args.pred)
    if not pred_path.is_absolute():
        pred_path = WLAB / pred_path
    gt_dir = Path(args.gt_dir)
    if not gt_dir.is_absolute():
        gt_dir = WLAB / gt_dir
    preds = {}
    with pred_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            preds[Path(r["file"]).stem] = r

    by_dist = defaultdict(new_group)
    by_yaw = defaultdict(new_group)
    by_pitch = defaultdict(new_group)
    tot = new_group()
    rows = []
    has_angles = False
    for gtf in sorted(gt_dir.glob("*_gt.json")):
        gt = json.loads(gtf.read_text(encoding="utf-8"))
        name = gt.get("name") or gtf.name.replace("_gt.json", "")
        dist = gt.get("dist_m", gt.get("d"))
        yaw = gt.get("yaw")
        pitch = gt.get("pitch")
        if yaw is not None or pitch is not None:
            has_angles = True
        win_px = gt.get("win_px")
        boxes = gt.get("boxes") or []
        rec = preds.get(name)
        det = [b for b in (rec["boxes"] if rec else []) if b[4] >= args.conf]
        tp, fp, fn = match(boxes, det, args.iou)
        rows.append({"name": name, "d": dist, "yaw": yaw, "pitch": pitch, "win_px": win_px,
                     "gt": len(boxes), "n_det": len(det), "tp": tp, "fp": fp, "fn": fn,
                     "precision": round(tp / max(1, len(det)), 4),
                     "recall": round(tp / max(1, len(boxes)), 4)})
        add(by_dist[dist], len(boxes), len(det), tp, fp, fn)
        if has_angles:
            add(by_yaw[yaw], len(boxes), len(det), tp, fp, fn)
            add(by_pitch[pitch], len(boxes), len(det), tp, fp, fn)
        add(tot, len(boxes), len(det), tp, fp, fn)

    print(f"[eval] pred={pred_path}")
    print(f"[eval] gt_dir={gt_dir} iou={args.iou} conf>={args.conf} images={len(rows)}")
    if not args.quiet_rows:
        print(f"{'name':>26} {'d':>5} {'yaw':>4} {'pitch':>5} {'GT':>3} {'n_det':>5} {'TP':>3} "
              f"{'FP':>3} {'FN':>3} {'P':>6} {'R':>6}")
        for r in rows:
            print(f"{r['name']:>26} {str(r['d']):>5} {str(r['yaw']):>4} {str(r['pitch']):>5} "
                  f"{r['gt']:>3} {r['n_det']:>5} {r['tp']:>3} {r['fp']:>3} {r['fn']:>3} "
                  f"{r['precision']:>6.3f} {r['recall']:>6.3f}")

    def show(title, grp):
        print(f"\n[{title}]")
        print(f"{'key':>8} {'imgs':>4} {'GT':>5} {'n_det':>6} {'TP':>4} {'FP':>4} {'FN':>4} "
              f"{'P':>6} {'R':>6}")
        for k in sorted(grp, key=lambda x: (x is None, x)):
            g = grp[k]
            p = g["tp"] / max(1, g["det"])
            r = g["tp"] / max(1, g["gt"])
            print(f"{str(k):>8} {g['imgs']:>4} {g['gt']:>5} {g['det']:>6} {g['tp']:>4} "
                  f"{g['fp']:>4} {g['fn']:>4} {p:>6.3f} {r:>6.3f}")

    show("by distance", by_dist)
    if has_angles:
        show("by yaw", by_yaw)
        show("by pitch", by_pitch)
    p = tot["tp"] / max(1, tot["det"])
    r = tot["tp"] / max(1, tot["gt"])
    print(f"\n[overall] imgs={tot['imgs']} GT={tot['gt']} n_det={tot['det']} TP={tot['tp']} "
          f"FP={tot['fp']} FN={tot['fn']} P={p:.3f} R={r:.3f}")

    summary = {"pred": str(pred_path), "gt_dir": str(gt_dir), "iou": args.iou, "conf": args.conf,
               "overall": dump(tot),
               "by_distance": {str(k): dump(v) for k, v in by_dist.items()},
               "by_yaw": {str(k): dump(v) for k, v in by_yaw.items()},
               "by_pitch": {str(k): dump(v) for k, v in by_pitch.items()},
               "per_image": rows}
    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = WLAB / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[eval] saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
