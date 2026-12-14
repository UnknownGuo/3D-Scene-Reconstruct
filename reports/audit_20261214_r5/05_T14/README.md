# 05_T14 — 全 A 来源、解码与脚本可靠性（R5-A5）

## 1. 照片身份与真实解码

Windows `D:\colmap_fullA\photos`，1451 个文件，逐文件 SHA-256 + PIL 实际 `load()` 解码：

- expected / checked：**1451 / 1451**
- 解码失败：**0**
- 尺寸：**8192×5460 × 1451**
- 字节/哈希：`photo_decode.csv`（每行 name/bytes/sha256/width/height/decode）
- **跨主机逐文件核验**：在 Linux 上对全部 1451 张原始照片逐一重算 SHA-256 并与 Windows `photo_decode.csv` 比对：**1451/1451 完全一致，0 缺失、0 字节差异、0 哈希不匹配**。
- 负例与回归：`scratch/r2/t14_inventory.py` 的 PIL 分支已补 `im.load()`，并由 `tests/test_r5_runner.py::test_pil_rejects_truncated_pixels_with_valid_header` 证明：头合法但像素截断的 JPEG 会被判定 `FAIL` 并阻断。
- 本地局部工作区配对复核（`t14_inventory.py`，严格按参考清单核验深度+法线+单位法向）：
  - `roof15_2048`：**15/15 PASS**，0 异常，正深度 min `0.0258` / median `0.4023`，`normal_len_gt_0_9_min = 1.0`（见 `roof15_inventory.json`）。
  - `roofsouth25_2048`：**25/25 PASS**，0 异常，正深度 min `0.0835` / median `0.5608`，`normal_len_gt_0_9_min = 1.0`（见 `roofsouth25_inventory.json`）。

全 A 深度/法线清单见 R4 `T14_inventory/fullA_1451/`：1451/1451 配对、0 空、1/3 通道、2048×1355、法线单位。

## 2. PatchMatch 两遍日志（不能只看第一条 0）

`patchmatch_full.log`（16.4 MB）逐时统计：

| 阶段 | 时间 | `geom_consistency` | 写出 | 结果 |
|---|---|---|---:|---|
| photometric | 12:15–16:43 | **0**，1451 次 | photometric 1451 | 完成 |
| geometric | 16:42–22:46 | **1**，1451 次 | geometric 1451 | 完成 |

总计 `geom_consistency` 值：`0:1451`、`1:1451`；`filter_geom_consistency: 1` 共 2902 行；`Processing view` 2902；`Writing ... output` 各 1451；errors 0。**第二遍确实开启了一致性过滤**；R4 早期“整轮都是 0”的说法撤回。

`stage_logs.json` 保留小时分布、首末时间、警告/错误计数和选项值。

## 3. 融合命令与时间（来源未闭合）

- `run_fusion.cmd` 写的是 `--input_type geometric`，但 `fusion` 只运行 **16:45:03–16:58:31**，而 geometric 输出从 **16:42:40** 才开始、到 **22:46:03** 才结束。
- `RUN_SUMMARY.md` 明说正式融合是 **photometric**；`fused.ply` 162,338,746 点、4.383 GB，写于 16:58。
- 因此三项分开判定：

| 判定 | 结果 |
|---|---|
| 1451 深度/法线文件齐备 | **PASS** |
| 第二遍 geometric 来源可信 | **PASS**（`geom_consistency:1`，1451 输出） |
| 现有 `fused.ply` 可复用为最终 geometric 融合 | **FAIL/UNKNOWN**（时间早于 geometric 完成；summary 与 cmd 矛盾） |

不得仅凭一条 `geom_consistency:0` 推断第二遍失效；也不得凭脚本写了 `geometric` 就认定现有融合是 geometric。

## 4. 退出码修复与负例

旧脚本问题：

- `run_roof15.sh`：首次 fusion 0 点，`poisson_mesher` **SIGSEGV**，脚本仍打印 `EXIT=0`；`roof15_pm.log` 为空。
- `run_roofsouth25.sh`：末尾无条件 `DONE`，不检查产物。

已将 `scratch/r4/run_roof15.sh` 与 `scratch/r4/run_roofsouth25.sh` 正式收口到 `scratch/r4/run_dense_checked.sh`：

- `set -Eeuo pipefail` + `ERR` trap，逐步 `record_step` 打印起止时间、完整命令与退出码；
- 预检依赖（`colmap` / `R5_PYTHON` / `mesh_io`，缺依赖退出 `127`）、拒绝复用已有工作区（退出 `20`）、校验图像清单非空/无重复/无路径穿越（退出 `21`）；
- `stereo_fusion` 后通过 `mesh_io._header` + `_vertex_dtype` 校验 `fused.ply` 顶点数 > 0 且坐标有限（拒绝空顶点与仅头文件）；
- `poisson_mesher` 后调用未放宽的 `mesh_io.load_mesh` 校验三角网格，任何一步失败立即非零退出并阻断下游；
- `tests/test_r5_runner.py` 用伪造 `colmap` 覆盖成功、上游失败（退出 `7` 且不生成 `fused.ply`）、旧工作区拒绝（`20`）、0 顶点与仅头文件 PLY 拒绝、重复清单拒绝（`21`）、缺 `colmap` 预检（`127`）及 `a5_log_summary.py` 日志解析负例。

## 5. 归档导入依赖

已修复 `scratch/r4/c2_fullA.py`：显式把 `REPO/pipeline` 加入 `sys.path`，强制要求显式传入 `C2_MODEL`/`C2_WS`/`C2_OUTDIR`（不再硬编码 Windows 默认路径），按 `sx`/`sy` 分别缩放像素坐标，并输出全量 `per_view`（不再截断前 60）。

## 结论

**A5：1451 照片跨主机解码/哈希 PASS；第二遍 geometric 日志来源 PASS；现有全 A `fused.ply` 复用 FAIL/UNKNOWN；本地 `roof15`/`roofsouth25` 配对盘点 PASS；检查式脚本退出码与 `c2_fullA.py` 导入依赖修复 PASS（已落盘并纳入 pytest 回归）。**
