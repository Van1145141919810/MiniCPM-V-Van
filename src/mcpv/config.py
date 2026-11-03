# -*- coding: utf-8 -*-
"""全局配置：路径、模型、阈值。

所有"魔法数字"都放这里，改参数不用翻代码。
阈值来自 2026-11-02 的实测（见 docs/02_实测日志）。
"""

from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parents[2]      # 项目根目录
SAMPLES_DIR = ROOT / "data" / "samples"
RESULTS_DIR = ROOT / "data" / "results"

# ---------- VLM ----------
VLM_HOST = "http://127.0.0.1:11434"
VLM_MODEL = "openbmb/minicpm-v4.7:1b"
VLM_TIMEOUT = 600          # 秒；冷启 6~7 s，留足余量
VLM_KEEP_ALIVE = "30m"     # 让模型常驻显存，避免每次重载

VLM_PROMPT = (
    "这是从画面里裁出来的局部。只看画面正中心的红色物体，它属于哪一种？\n"
    "A：贴在白纸或玻璃上的圆形标记\n"
    "B：其他红色物体（管道、砖、招牌、叶子、贴纸、灯）\n"
    "只回答 A 或 B。"
)

# ---------- CV 候选 ----------
RED_DIFF_MIN = 40          # 红度阈值：R - max(G,B) > 40
AREA_MIN = 80              # 候选最小面积（像素）
AREA_MAX_RATIO = 0.03      # 候选最大面积（占全图比例）
CIRC_MIN = 0.55            # 圆度 4πA/P²，1.0 = 正圆（候选门槛，别太高）

# ---------- 候选排序 ----------
# 两个实验结论相反，所以做成开关：
#   A) 白纸场景（现在这 8 张真实图）：按 score 排 + 白底门槛 ⇒ 8/8
#   B) 杂乱背景（合成集 36 张）：按圆度排、不设白底门槛 ⇒ 真点进前三 34/36
# 默认走 A，因为它是唯一有真实数据支撑的；B 留待拿到"红点在玻璃上"的真实图再切。
RANK_BY = "score"          # score | circularity
USE_WHITE_GATE = True      # True = 只有"浅色底"的候选才送 VLM

# ---------- 白底环形带（只作为特征输出，不再当门槛）----------
# score = 环带平均亮度 V̄ - 1.5 × 环带平均饱和度 S̄
# 红点贴白纸：V 高 S 低 ⇒ score 大；红砖/叶子/管道 ⇒ score 小或负
RING_INNER = 1.5           # 环带内径 = 1.5 × 半径
RING_OUTER = 2.6           # 环带外径 = 2.6 × 半径
RING_SCORE_MIN = 100.0     # 判为"浅色底"的经验阈值（仅打标，用于上报）
RING_V_MIN = 150.0         # 环带亮度下限（仅打标，不影响筛除）

# ---------- 裁剪 ----------
CROP_SCALE = 2.2           # 裁剪半宽 = 2.2 × 等效直径
CROP_MIN_HALF = 48         # 最小半宽（像素）
CROP_MAX_HALF = 240        # 最大半宽（像素）
CROP_OUT_PX = 384          # 送模型前统一放大到 384×384

# ---------- 输出 ----------
MAX_CANDIDATES = 3         # 最多送 3 个候选给 VLM
VLM_MAX_CHECK = 2          # 最多实际调用 2 次（省时间）
