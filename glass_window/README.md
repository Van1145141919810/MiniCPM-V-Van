# glass_window —— 单格窗四角插件（2026-12-25 第一版）

给 UAV_vision `tools/window_seed --window-stage inspection.py --window-corners` 用的 `observe(left_bgr, meta)` 实现。

## 文件
| 文件 | 作用 |
|---|---|
| `inspection.py` | 插件入口：`start(context)` / `observe(left_bgr, meta)` / `cancel()` |
| `quad_extract.py` | 轮廓四边形：多档阈值+Canny → 4 点凸四边形 → IoU≥0.5 聚类取面积最大（外框）→ 排序校验 |
| `test_glass_window.py` | 自测：排序/校验/observe 契约（`venv_yolo\Scripts\python.exe glass_window\test_glass_window.py`）|
| `../eval/wlab/eval_glass_quads.py` | 90 对静态玻璃样本上的评测（覆盖率/角点误差/耗时/合并框）|
| `../eval/wlab/eval_glass_static.py` | 第一轮：YOLO 检测层评测（框 vs truth）|

## 做法
1. 轮廓：多档亮度阈值 (40…190) + 4 组 Canny → `RETR_LIST` 轮廓 → `approxPolyDP(0.014·周长)` 恰 4 点且为凸 → 在画面内（角点距边 ≥7 px）。
2. 分组：按四边形 IoU≥0.5 聚类 → 每组取**面积最大**（外框；内圈玻璃边界是它的子集）。
3. YOLO 门控：`yolo26_dsE1280.pt`，**imgsz=640**（960×540 降采样后近距大窗回到训练分布），conf≥0.01；四边形 bbox 与某框 IoU≥0.3 才留。
4. 排序：满足宿主 `_provided_corners` 的和式条件（左 x 和 < 右、上 y 和 < 下）的循环排列中，取左上 x+y 最小那条 → **左上、右上、右下、左下**。
5. 输出 `polygon`（float, 输入图像素）、`boundary="frame_outer"`、`track_id`（上一帧 bbox IoU≥0.3 关联，新号 W###）、`score`（匹配框的 conf）。最多 32 项；无窗 → `[]`；参数/输入不对 → 抛错。

配置环境变量：`GLASS_WEIGHT`（默认 `eval/wlab/weights/yolo26_dsE1280.pt`）、`GLASS_IMGSZ=640`、`GLASS_CONF=0.01`、`GLASS_BOX_IOU=0.3`。

## 结果（2026-12-25 二版：阈值优先 + Canny 补 + 0.5 px 外扩；90 对静态玻璃样本，truth = 420 个合格 frame_outer 窗角）
- **覆盖率**：406/420 = **96.7%**（quad IoU≥0.5）（balcony 45/45、small 45/45、open 45/45、grid 103/105、corner 109/120、lobby 59/60）
- **角点误差**（4 角平均欧氏距离）：中位 **0.62 px**、mean 1.95、p90 5.93、**p95 6.51**、max 8.20
  → 首轮目标「中位 ≤1 px」达标；「P95 ≤2 px」**未达**（一版：中位 0.90 / p95 7.18 / max 16.79）
- 每帧输出 3–12 个四边形（中位 6，共 583）；**合并框（一个四边形盖 ≥2 个 truth）6 / 583 = 1.0%**
- **observe 耗时**（含 YOLO + 轮廓）：中位 **76.2 ms**、P95 **118.4 ms**、max 122.7 ms（预热后；首帧冷启动 7.8 s）
  → 首轮「P95 ≤200 ms」达标（静态单帧；连续 ≥5 Hz 还要联调实测）
- 宿主校验：583/583 个输出通过 `make_reply` + `session._provided_corners`（WSL，UV_branch）

### 二版的挑选规则（2026-12-25 改）
1. 每个候选带来源标签（阈值 / Canny）并经 `normalize_order` + `quad_valid` 过滤后再聚类（IoU≥0.5）
2. 每簇**优先取阈值成员里面积最大的**；只有当簇里没有阈值成员时才用 Canny 成员（Canny 只补阈值看不到的窗）
3. 选中后沿质心径向外扩 **0.5 px**（阈值轮廓落在抗锯齿外沿内侧 → 外扩让角点回中；实验 0→0.5 px：中位 0.89→0.61、p95 6.97→6.51）
4. 试过但否决：按对比度选（中位 1.08）、面积×对比度（p95 6.97）、梯度边缘吸附（多数变差，吸到玻璃内边）

## 已知限制
- 未跑通 `run_session.py --window-stage inspection.py` 端到端（宿主 WSL venv 没装 ultralytics；插件在 Windows venv_yolo 下自测）
- 未测连续帧的 `track_id` 稳定 / 有效更新率 / 最长连续成功时长（静态 90 对是独立帧）
- P95 角点误差 6.51 px 未达 2 px 目标（`corner` 斜视 5–8 px 是系统性内缩；grid 也 5–8 px）；corner 覆盖 90.8% 最低
- 少量 merged 四边形（6/583）需后续用拆分/拒绝

## 2026-12-25 晚追加（连续自测 ① + 端到端 ②）
- **`start(context)` 现在会加载模型并预热**（宿主 StageWorker startup 限时 15 s、单帧 observe 限时 2 s；
  以前模型在第一次 observe 才加载 ~10.7 s → 第一帧被判 `HOLD timeout`；预热后第一帧即达标）
- **① 连续帧自测**（`eval/wlab/glass_sequence_test.py`；6 张静态图 × 10 档中心缩放 1.0→0.55，共 60 帧）：
  - `observe` 中位 62.1 ms / P95 94.9 ms / max 112.6 ms（首帧冷启动 10.7 s）
  - 连续同目标关联 200 次（poly IoU≥0.4），其中 track_id 变号 **2 次**；空帧 1/60
- **② 端到端 run_session**（Windows venv_yolo，UV_branch_win，`--dry-run --localize-only --manifest clip_balcony.json --window-stage inspection.py`）：
  - 第一次：`HOLD timeout`（插件首帧 10.7 s > 2 s）→ 改 start 预热后 → **PATROL → SELECT（7 个候选）→ 选 idx 0 → VERIFY**
  - 下一帧：**HOLD `ambiguous_or_missing`** —— 跨帧候选不一致（下一帧出现「合并 3 格」的大四边形 W003 等）→ 待改：输出别含合并框 / 候选跨帧要更稳

## 2026-12-25 晚 ②续：去掉合并框 → 端到端 `HOLD ambiguous_or_missing` 修好
- 根因：`cloud-50` 帧输出里有一个**合并 3 格**的大四边形（W004；与选中的 W003 box IoU 0.32≥0.25）→ 宿主 `_reidentify` 的 nearby 不唯一。
- 修法（`quad_extract.extract_quads`）：一个候选框里若含 **≥2 个更小的候选**、且它们面积和 ≥ 外框面积的 1/2 → 判为合并框，剔除。
- 结果（90 对静态）：覆盖 **405/420 = 96.4%**（corner 108/120；比之前少 1 个）· 角点中位 **0.61** / mean 1.94 / p90 5.95 / **p95 6.51** / max 8.20 · **合并框 0 / 561**（原 6/583）
- 端到端 `run_session --localize-only`：**PATROL → SELECT（7 候选）→ 选 idx 0 → VERIFY → LOCATING**（collecting → low_parallax）——**无 HOLD** ✅
  （15 帧 balcony 同一机位 → 无视差 → 停在 LOCATING 属正常；要有视差的多视角 clip 才能到 POSITIONED）

## 2026-12-27 Unity 连续双目联调（详见 `docs/10_Unity连续双目联调-20261227.md`）
- **检测引擎 ONNX Runtime**（`onnx_detect.py`，默认 `GLASS_ENGINE=auto`）：同一个 `yolo26_dsE1280.pt` 导出
  `eval/wlab/weights/yolo26_dsE1280.onnx`（imgsz=640、dynamic=True）。原因：`import torch`+首次 CUDA predict 冷启动
  实测 **16–19 s** > 宿主 15 s → 随机 `HOLD startup_timeout`；ONNX 路径 `_load_model` 0.35–0.38 s + `start()` 预热
  0.56–0.61 s，**就绪 0.94–0.98 s**，首次 observe 0.16–0.23 s、后续约 0.15 s。无 onnxruntime/ONNX 时自动回退 torch。
  `test_onnx_parity.py`：16 帧 Unity 图上框数全同、逐框 IoU≥0.999、conf 最大差 7.24e-6。运行时依赖只新增 `onnxruntime`
  （本机 venv_yolo 已解包安装；权重与 ONNX 不进 git，导出命令见 `docs/10`）。
- **选中窗格时序一致性选候选**（`inspection._stabilize_selected`）：阈值 95 的右下角偶发从 y≈354 跳到 358 →
  宿主 3 边 refine + 多帧重投影 `reprojection_conflict`；现在只在 `selected_track_id` 轨迹上，在同簇真实阈值轮廓里挑
  与上一帧「去质心形状残差」最小者 → 6 帧连续求解（重投影 P95 1.77→2.09 px）。
- **漏检兜底**（`quad_extract.relaxed_quads` + `inspection._rescue_selected`）：相机右移后亮反光与右竖框粘连，
  轮廓缺口使 0.014 近似成 6–11 点 → frame8–11 等主窗候选消失。基础 `extract_quads` 不动（静态回归不变），只在选中窗格
  无形状一致候选时放宽 epsilon（0.018…0.040，阈值轮廓，面积比 ±8%，形状残差 ≤8 px）→ 插件连跑 composite 25 帧 0 丢失。
- **回放结果**（官方未改宿主 `run_session`）：`ordinary-4m` 36 帧 → SELECT→LOCATING 7→**POSITIONED 28**（ready 1 + reconfirmed 27）→ DONE；
  有效更新 35/35=5 Hz、最长连续 6.8 s、间隔 0.2 s、漏检 0；ready 时 plane 3.911 m、P95 0.35 px、cσ 0.0158 m、nσ 0.351°。
  `composite-5m` → 6 帧有效（P95 2.07 px、cσ 0.0494 m、nσ 1.563° 略超 1.5°）后 **HOLD few_matches**：宿主 `stereo.match_window`
  的 `_edge_disparity` 对竖框 NCC 只剩 2/6 个 ≥0.86 的采样，TR/TL 视差为 None 被丢弃（本地模拟：LK 顶上→下帧
  `refine_corners` 3→4 边把 BR 拉 +3.3 px 致 `reprojection_conflict`；跳过 refine→t=1.7 POSITIONED、t=1.9 LK 偏差致 `disparity_conflict`）。
  三件需文豪评估的事与完整证据表见 `docs/10`。
- **静态 90 对回归**：覆盖 405/420=96.4%、中位 0.61 / P95 6.51 / max 8.20 px、合并框 0/561（不变）；
  observe 中位 136 ms / P95 178.6 ms（ONNX CPU；原 torch GPU 约 77/122 ms）——P95 ≤200 仍达标但余量变小。
- **追加模拟（本地副本 what-if，非官方结果）**：`_edge_disparity` NCC 阈 0.86→0.82 + refine 移动 >2 px 回退 →
  composite t=1.7 POSITIONED（7 帧；P95 2.21 px、nσ 1.401°）并 reconfirmed 到 t=2.2；t=2.3 `anchor_changed`（TL 3.077 px >3）。
  把 `max_reprojection_px` 放到 4.0 → POSITIONED 保持到 t=3.0（ready 1+reconfirmed 13，hits 20），t=3.1 TL 4.09 px 再停。
  连续帧时延：composite 中位 136–149 ms / P95 157–177；ordinary 中位 172–181 / P95 184–197 / **max 222–226**（偶发 >200）。
  详见 `docs/10` §6。
- **时延优化（12-27 夜，已提交）**：`_stabilize_selected` 原先每帧重算一遍 `raw_quads_tagged`（与 `extract_quads` 重复）→
  `quad_extract.prepare_tagged` 一次算好、两处共用（`prepared=` 参数）。结果逐帧不变（49/49、71/71 条一致），时延：
  composite 中位 97.0 / P95 142.0 / max 145.8 ms；ordinary 中位 104.8 / P95 111.1 / max 151.6 ms；**over200 = 0**。
  静态 90 对 eval 指标不变（405/420、0.61、6.51、合并 0/561），observe 中位 82.7 / P95 108.5 ms（原 136/178.6）。
  官方回放结果不变（ordinary 36 行 DONE；composite 8 行 HOLD few_matches）。
- **再压 P95 ≤100 ms 的尝试**：线程池并行 17 个轮廓任务反而更慢（composite 163 / ordinary 245 ms）；
  完全关 Canny 可到 50/61.5 ms 但覆盖 405→402（不采用）。Canny 6→4 组曾在 §6.4 因收益不稳定回滚；
  **引入 overlap（§6.9）后重新 A/B 确认稳定收益，已采纳**（§6.10）：静态中位 77.6 / P95 97.9 ms；
  连续帧 composite 85.4 / P95 122.7；ordinary 88.4 / P95 98.3；max ≤138 ms、over200=0；静态指标 405/.61/6.51 不变；
  仅 ordinary 第 30 帧 tracked 四角 1–1.5 px 变化（无 truth，记录在案）。线程池仍保持回滚。
- **Canny 4→3 组（§6.11）**：`(38,95)` 对 4 个 Canny-only 真值窗非必需 → 删；静态仍 405/.61/6.51、合并 0/558；
  observe 中位 66.9 / P95 82.5 ms；官方回放结果不变；tracked 差异同上仅第 30 帧。Canny 默认现为三组 (15,45)(25,75)(30,90)。
- **Canny 3→1 组（§6.12，已提交）**：只留 `(15,45)`；静态 405/.61/6.51、合并 0/552 不变；observe 中位 56.6 / P95 71.9 ms；
  **连续帧 composite 中位 64.0 / P95 99.6 / max 102.0；ordinary 72.1 / 80.7 / 86.0；over200=0 → 两段 P95 均 ≤100 ms**。
  官方回放不变。差异：ordinary 6 帧 tracked 四角变 1–2 px（Canny-only 簇代表换成 (15,45)），Unity 无 truth 暂无法判优劣。
- **ORT 线程默认改为 4**（`GLASS_ORT_THREADS` 可覆盖）：detect 微基准默认全核 22.5 ms → threads=4 21.3 ms；端到端交替 A/B 快约 10–15%
  （composite 111–113 vs 126–134；ordinary 113–114 vs 129），仍 over200=0；静态 eval 指标不变。详见 `docs/10` §6.6。
- **detect 与轮廓提取重叠（默认开启，`GLASS_OVERLAP=0` 可关）**：选窗后单线程 executor 后台跑 detect、主线程跑 `prepare_tagged`。
  同负载 A/B 快约 10–20%：composite 中位 80.6–93.5 / P95 119–130 ms；ordinary 90.8–103.9 / P95 102–121 ms；max≤158.6 ms、over200=0；
  输出逐帧与基线一致，静态指标不变。详见 `docs/10` §6.9。
