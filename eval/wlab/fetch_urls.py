# -*- coding: utf-8 -*-
"""fetch_urls.py —— 通用"带断点续传 + 重试 + 代理"下载器。

为什么要它：figshare 直连 403，走用户 VPN 的本地代理 127.0.0.1:33210 才通；
Baidu/其它同理。python 的 urllib 不吃系统代理，必须显式给 ProxyHandler。

用法
    set HTTPS_PROXY=http://127.0.0.1:33210
    python eval\\wlab\\fetch_urls.py --dest data\\drespnet_raw ^
        --url "https://ndownloader.figshare.com/files/57445075" --name yolov8_instseg.zip
"""
from __future__ import annotations

import argparse
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parent


def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def fetch(url, out: Path, retries=40):
    out.parent.mkdir(parents=True, exist_ok=True)
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
    ctx = ssl.create_default_context()
    handlers = [urllib.request.HTTPSHandler(context=ctx)]
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"https": proxy, "http": proxy}))
        log("使用代理 %s" % proxy)
    op = urllib.request.build_opener(*handlers)
    backoff = 5
    for attempt in range(1, retries + 1):
        have = out.stat().st_size if out.exists() else 0
        hdr = {"User-Agent": "Mozilla/5.0 Chrome/131.0", "Accept": "*/*"}
        if have:
            hdr["Range"] = "bytes=%d-" % have
        try:
            r = op.open(urllib.request.Request(url, headers=hdr), timeout=60)
            total = None
            cr = r.headers.get("Content-Range")
            if cr and "/" in cr:
                total = int(cr.split("/")[-1])
            elif r.headers.get("Content-Length"):
                total = have + int(r.headers["Content-Length"])
            mode = "ab" if (have and r.status == 206) else "wb"
            if mode == "wb":
                have = 0
            t0, mark = time.time(), 0
            with open(out, mode) as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    have += len(b)
                    if have - mark >= (20 << 20):
                        mark = have
                        el = max(0.01, time.time() - t0)
                        log("%s %s / %s  %.2f MB/s"
                            % (out.name, "%.1f MB" % (have / 1e6),
                               ("%.1f MB" % (total / 1e6)) if total else "?",
                               (mark / el) / 1e6))
            if total and have >= total:
                log("%s 完成 %.1f MB ✅" % (out.name, have / 1e6))
                return True
            log("%s 提前结束（%d/%s），续传" % (out.name, have, total))
        except Exception as e:
            log("第 %d 次中断: %s: %s（已有 %d MB）→ %ds 后重试"
                % (attempt, type(e).__name__, str(e)[:90],
                   (out.stat().st_size if out.exists() else 0) >> 20, backoff))
            time.sleep(backoff)
            backoff = min(backoff * 2, 120)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    dest = (LAB / a.dest) if not os.path.isabs(a.dest) else Path(a.dest)
    ok = fetch(a.url, dest / a.name)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
