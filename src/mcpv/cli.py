# -*- coding: utf-8 -*-
"""命令行入口。

    python -m mcpv.cli 图片路径
    python -m mcpv.cli 图片路径 --no-vlm        # 只跑 CV，不调模型
    python -m mcpv.cli 图片路径 --save          # 同时写 JSON + 标注图
    python -m mcpv.cli 目录 --save              # 批量
"""

import argparse
import json
import sys
from pathlib import Path

from . import config as C
from .detect import annotate, detect, load_bgr, save_all

EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def fix_console():
    """Windows 控制台默认 GBK，直接打印中文会崩。"""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def run_one(p: Path, use_vlm: bool, save: bool, quiet: bool) -> bool:
    bgr = load_bgr(p)
    res = detect(p, use_vlm=use_vlm)

    if not quiet:
        print(f"\n{p.name}  {res.image_size[0]}x{res.image_size[1]}")
        print(f"  候选 {res.n_candidates} 个 → 通过白底过滤 {res.n_passed_cv} 个"
              f"  (VLM 调用 {res.vlm_calls} 次, {res.elapsed_s:.1f}s)")
        for c in res.candidates:
            v = c.vlm_verdict or "-"
            print(f"    ({c.cx:4d},{c.cy:4d}) d={c.diameter_px:5.1f}px "
                  f"circ={c.circularity:.2f} score={c.score:6.1f} "
                  f"{'浅底' if c.white_ok else '     '}  VLM={v}")
        print(f"  ⇒ {'有目标' if res.has_target else '无目标'}")

    if save:
        paths = save_all(bgr, res)
        print(f"  已写 {paths['json']}")
        print(f"  已写 {paths['image']}")
    return res.has_target


def main(argv=None) -> int:
    fix_console()
    ap = argparse.ArgumentParser(description="红色圆形标记检测（CV + MiniCPM-V）")
    ap.add_argument("path", help="图片文件或目录")
    ap.add_argument("--no-vlm", action="store_true", help="只跑 CV，不调用模型")
    ap.add_argument("--save", action="store_true", help="输出 JSON + 标注图")
    ap.add_argument("--json", action="store_true", help="把结果打到标准输出（JSON）")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)

    p = Path(args.path)
    if not p.exists():
        print(f"[x] 路径不存在: {p}", file=sys.stderr)
        return 2

    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        if not files:
            print(f"[x] {p} 里没有图片", file=sys.stderr)
            return 2
        hits = 0
        for f in files:
            hits += run_one(f, not args.no_vlm, args.save, args.quiet)
        print(f"\n合计 {len(files)} 张，判为有目标 {hits} 张")
        return 0

    res = detect(p, use_vlm=not args.no_vlm)
    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        run_one(p, not args.no_vlm, args.save, args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
