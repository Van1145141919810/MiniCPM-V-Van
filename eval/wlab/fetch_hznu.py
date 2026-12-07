# -*- coding: utf-8 -*-
"""fetch_hznu.py —— hznu_facade 稳健下载器（断点续传 + 内容校验 + 指数退避）

为什么上一版失败（2026-12-05 记）：
    Mendeley 的 `/public-files/.../file_downloaded` 在**被频繁请求 / 限流**时会
    返回 **HTTP 200 + 一段 395 字节的 JSON 报错**（不是 zip！），
    上一版脚本直接把它当文件写进 .zip，就永远卡在 0%。
    → 所以必须校验 `Content-Type: application/zip` 或长度 ≈ 1.16 GB，否则退避重试。

用法（不占 GPU）
    python eval\\wlab\\fetch_hznu.py
"""
from __future__ import annotations

import http.cookiejar
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path

TOTAL = 1161498056
URL = ("https://data.mendeley.com/public-files/datasets/k387xkyc5f/files/"
       "90af3cf1-e5cd-4a20-8cf0-ba053e404086/file_downloaded")
REF = "https://data.mendeley.com/datasets/k387xkyc5f/1"
DEST = Path(__file__).resolve().parent / "data" / "hznu_facade_raw"
NAME = "hznu_facade_dataset_original.zip"


def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def make_opener():
    cj = http.cookiejar.CookieJar()
    ctx = ssl.create_default_context()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj),
                                       urllib.request.HTTPSHandler(context=ctx))


def main(max_rounds=200):
    DEST.mkdir(parents=True, exist_ok=True)
    out = DEST / NAME
    # 清掉上一版写坏的"错文件"
    if out.exists() and out.stat().st_size < 10_000:
        log("删掉坏文件 %d 字节" % out.stat().st_size)
        out.unlink()

    op = make_opener()
    backoff = 20
    for rnd in range(1, max_rounds + 1):
        have = out.stat().st_size if out.exists() else 0
        if have >= TOTAL:
            log("完成 %d 字节 ✅" % have)
            return True
        hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0",
               "Accept": "*/*", "Referer": REF, "Accept-Language": "zh-CN,zh;q=0.9"}
        if have:
            hdr["Range"] = "bytes=%d-" % have
        try:
            r = op.open(urllib.request.Request(URL, headers=hdr), timeout=60)
            ctype = (r.headers.get("Content-Type") or "").lower()
            clen = r.headers.get("Content-Length")
            if "zip" not in ctype and not (clen and int(clen) > 100_000_000):
                body = r.read(600)
                log("第 %d 轮：不是 zip（%s, len=%s）→ 退避 %ds。内容头: %s"
                    % (rnd, ctype or "?", clen, backoff, body[:120]))
                time.sleep(backoff)
                backoff = min(backoff * 2, 300)
                continue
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
                    if have - mark >= (32 << 20):
                        mark = have
                        el = max(0.01, time.time() - t0)
                        log("%5.1f%%  %d/%d MB  %.2f MB/s（本轮）"
                            % (100.0 * have / TOTAL, have >> 20, TOTAL >> 20, (mark - 0) / el / 1e6))
            backoff = 20
        except Exception as e:
            log("第 %d 轮中断: %s: %s（已有 %d MB）→ %ds 后续传"
                % (rnd, type(e).__name__, str(e)[:90], (out.stat().st_size if out.exists() else 0) >> 20,
                   backoff))
            time.sleep(backoff)
            backoff = min(backoff * 2, 300)
    return False


if __name__ == "__main__":
    ok = main()
    log("结束 ok=%s" % ok)
    sys.exit(0 if ok else 1)
