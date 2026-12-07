# -*- coding: utf-8 -*-
"""train_twostage.py —— 两阶段微调（阶段1 冻结主干，阶段2 全解冻）+ 训练后 val。

示例:
  python train_twostage.py --data data/dsC_cmp_fe_hznu_dist/data.yaml --name dsC1280 \
      --stage1-epochs 8 --stage2-epochs 12 --freeze 10 --imgsz 1280 --batch 2 --workers 2 --device 0

阶段1: yolo26n.pt -> 冻结前 freeze 层 -> train epochs=stage1_epochs，产出 runs/<name>_stage1/weights/last.pt
阶段2: 从阶段1 last.pt 载入权重（非 resume，即继续训练语义）-> freeze=0 -> train epochs=stage2_epochs
       产出 runs/<name>_stage2/weights/{best,last}.pt
最后用阶段2 best.pt 跑 val，写 val_<name>.json（mAP50 / mAP50-95）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

WLAB = Path(r"D:\Desktop\无人系统\MiniCPM-V\eval\wlab")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", default="dsC1280")
    ap.add_argument("--weights", default=str(WLAB / "weights" / "yolo26n.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="0")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--freeze", type=int, default=10)
    ap.add_argument("--stage1-epochs", type=int, default=8)
    ap.add_argument("--stage2-epochs", type=int, default=12)
    ap.add_argument("--project", default=str(WLAB / "runs"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=0.01,
                    help="初始学习率；微调用 1e-3~5e-4，防灾难性遗忘")
    ap.add_argument("--skip-stage1", action="store_true")
    args = ap.parse_args(argv)

    data = Path(args.data)
    if not data.is_absolute():
        data = WLAB / data
    from ultralytics import YOLO

    t_all = time.time()
    result = {"name": args.name, "data": str(data), "imgsz": args.imgsz,
              "batch": args.batch, "stages": {}}

    # ---------- 阶段 1: freeze ----------
    if not args.skip_stage1:
        t0 = time.time()
        s1_name = args.name + "_stage1"
        print(f"[stage1] freeze={args.freeze} epochs={args.stage1_epochs} -> {s1_name}", flush=True)
        m = YOLO(args.weights)
        m.train(data=str(data), epochs=args.stage1_epochs, imgsz=args.imgsz, batch=args.batch,
                workers=args.workers, device=args.device, freeze=args.freeze,
                patience=args.patience, project=args.project, name=s1_name,
                seed=args.seed, lr0=args.lr0, val=True, save=True, plots=True, verbose=True)
        s1_dir = Path(args.project) / s1_name
        s1_last = s1_dir / "weights" / "last.pt"
        s1_best = s1_dir / "weights" / "best.pt"
        result["stages"]["stage1"] = {"save_dir": str(s1_dir), "last": str(s1_last),
                                      "best": str(s1_best),
                                      "minutes": round((time.time() - t0) / 60, 1)}
        print(f"[stage1] DONE {result['stages']['stage1']['minutes']} min, last={s1_last}", flush=True)
    else:
        s1_last = Path(args.weights)
        result["stages"]["stage1"] = {"skipped": True, "weights": str(s1_last)}

    # ---------- 阶段 2: 全解冻，从阶段1 last.pt 继续 ----------
    t0 = time.time()
    s2_name = args.name + "_stage2"
    print(f"[stage2] freeze=0 epochs={args.stage2_epochs} init={s1_last} -> {s2_name}", flush=True)
    m2 = YOLO(str(s1_last))
    m2.train(data=str(data), epochs=args.stage2_epochs, imgsz=args.imgsz, batch=args.batch,
             workers=args.workers, device=args.device, freeze=0,
             patience=args.patience, project=args.project, name=s2_name,
             seed=args.seed, lr0=args.lr0, val=True, save=True, plots=True, verbose=True)
    s2_dir = Path(args.project) / s2_name
    s2_best = s2_dir / "weights" / "best.pt"
    result["stages"]["stage2"] = {"save_dir": str(s2_dir), "best": str(s2_best),
                                  "minutes": round((time.time() - t0) / 60, 1)}
    print(f"[stage2] DONE {result['stages']['stage2']['minutes']} min, best={s2_best}", flush=True)

    # ---------- 最终 val ----------
    vb = YOLO(str(s2_best))
    metrics = vb.val(data=str(data), imgsz=args.imgsz, batch=max(1, args.batch),
                     device=args.device, split="val", plots=True,
                     project=str(WLAB / "runs_val"), name=args.name + "_val")
    md = metrics.results_dict
    summary = {
        "name": args.name,
        "weights_best": str(s2_best),
        "weights_last": str(s2_dir / "weights" / "last.pt"),
        "train_minutes_total": round((time.time() - t_all) / 60, 1),
        "mAP50": float(md.get("metrics/mAP50(B)", float("nan"))),
        "mAP50_95": float(md.get("metrics/mAP50-95(B)", float("nan"))),
        "precision": float(md.get("metrics/precision(B)", float("nan"))),
        "recall": float(md.get("metrics/recall(B)", float("nan"))),
        "imgsz": args.imgsz, "batch": args.batch, "data": str(data),
        "stages": result["stages"],
    }
    out = WLAB / f"val_{args.name}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[val] " + json.dumps(summary, ensure_ascii=False), flush=True)
    print(f"[val] saved -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
