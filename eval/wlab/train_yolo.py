# -*- coding: utf-8 -*-
"""train_yolo.py —— YOLO26 训练入口（参数固化 + 日志落盘 + 训练后 val）。

示例:
  python train_yolo.py --data data/dsB_cmp_fe_dist/data.yaml --name dsB1280 \
      --imgsz 1280 --epochs 40 --batch 4 --workers 2 --device 0 --patience 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

WLAB = Path(r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="data.yaml 路径（相对 eval/wlab 或绝对）")
    ap.add_argument("--weights", default=str(WLAB / "weights" / "yolo26n.pt"))
    ap.add_argument("--name", default="dsB1280")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4, help="-1 为自动")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="0")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--project", default=str(WLAB / "runs"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cache", default="", help="'ram' / 'disk' / 空")
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exist-ok", action="store_true")
    args = ap.parse_args(argv)

    data = Path(args.data)
    if not data.is_absolute():
        data = WLAB / data
    if not data.exists():
        sys.exit(f"[train] data.yaml 不存在: {data}")
    weights = Path(args.weights)
    print(f"[train] data={data}\n[train] weights={weights}\n[train] cfg="
          f"imgsz={args.imgsz} epochs={args.epochs} batch={args.batch} workers={args.workers} "
          f"device={args.device} patience={args.patience} freeze={args.freeze}", flush=True)
    print(f"[train] project={args.project} name={args.name}", flush=True)

    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(str(weights))
    kwargs = dict(
        data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        workers=args.workers, device=args.device, patience=args.patience,
        project=args.project, name=args.name, exist_ok=args.exist_ok,
        seed=args.seed, freeze=args.freeze or None, val=True, save=True, plots=True,
        verbose=True,
    )
    if args.cache:
        kwargs["cache"] = args.cache
    if args.resume:
        model = YOLO(str(Path(args.project) / args.name / "weights" / "last.pt"))
        kwargs.pop("seed", None)
        result = model.train(**kwargs)
    else:
        result = model.train(**kwargs)
    train_min = (time.time() - t0) / 60.0
    save_dir = Path(getattr(result, "save_dir", Path(args.project) / args.name))
    best = save_dir / "weights" / "best.pt"
    print(f"[train] DONE training in {train_min:.1f} min ; save_dir={save_dir}", flush=True)
    print(f"[train] best={best} exists={best.exists()}", flush=True)

    # 训练结束后用 best.pt 再做一次独立 val（干净报告 mAP）
    if best.exists():
        print("[val] 用 best.pt 复跑 val ...", flush=True)
        vb = YOLO(str(best))
        metrics = vb.val(data=str(data), imgsz=args.imgsz, batch=max(1, args.batch),
                         device=args.device, split="val", plots=True, project=str(WLAB / "runs_val"),
                         name=args.name + "_val")
        md = metrics.results_dict
        summary = {
            "weights": str(best),
            "train_min": round(train_min, 1),
            "mAP50": float(md.get("metrics/mAP50(B)", float("nan"))),
            "mAP50_95": float(md.get("metrics/mAP50-95(B)", float("nan"))),
            "precision": float(md.get("metrics/precision(B)", float("nan"))),
            "recall": float(md.get("metrics/recall(B)", float("nan"))),
            "imgsz": args.imgsz,
            "epochs": args.epochs,
            "batch": args.batch,
            "data": str(data),
        }
        out = WLAB / f"val_{args.name}.json"
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[val] " + json.dumps(summary, ensure_ascii=False), flush=True)
        print(f"[val] saved -> {out}", flush=True)
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
