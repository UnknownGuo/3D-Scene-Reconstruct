# R5-A — 真实几何专项：目标照片、坐标、网格、统计复核与代码整改收尾

基线：`audit/t01-r2@268dc60`（承接 R4 `7dec428`）。本轮只做**只读盘点、原数据复算、代码整改、显式候选映射、离线反例与回归**；未启动 SfM、PatchMatch、融合、Poisson、全量语义、正式 L0-C、4096 或 T16。

**R5-A 全部技术复核、代码整改与 130 项回归已完成。** 按更新后的 R5 任务书，先沿用种子照片指向的南楼 **A（`id18`）** 作局部诊断，北楼 **B（`id40`）** 作邻楼对照（不代表用户已确认最终参考真值，也不缩小全 A + 核心区最终验收范围）。在完成 R5-B 独立参考冻结与 R5-C 局部几何验证前，**T15 保持未通过、L0-C 保持 NOT_RUN、T16/4096/全 A 融合持续冻结**。

## 一眼结论

| 项 | 结论 |
|---|---|
| A1 真实照片与候选 | **PASS（视觉辨认） / 测量真值 NOT_RUN**：5 个 train 视角 2048×1355 投影复算 `<0.05 px`；已修正 `01_target/index.md` 坐标系误标；`marker_windows.csv` 证实 0995 四红框角点 3 无深度 + 1 偏 `7.45 m`，仅可认楼、不可当真值；已筛 20 张空间分离留出候选 `pilot_candidates.csv` 供 R5-B 标定 |
| A2 坐标/投影/遮挡 | **PASS（代码已修+复验）**：1451 相机配对；直接中心差 P50 366.534 m；proper rigid 残差 `<5e-7 m`；`t15_feature_table.py` 已改为完整精度正逆变换并往返校验；`a2_depth_windows.py` 改对称 `±1 m` 分类（A 南立面中点 `+3.70 m` 修正为 `behind/inconsistent`）；`a2_reprojection.py` 复现 `zmax=-25.4`（11,578/53,428）与 R4 `-22.0`（11,615/53,537）37 点差异并校验 `linked==pid` |
| A3 坏网格与候选 | **原始文件 FAIL（按预期拒绝） / 显式剔除候选与映射 PASS（诊断用途）**：修正原交接 3× 误计，真实坏面为 roof15 **6 NaN / 20 非有限面 + 98 退化面**、roofsouth25 **3 NaN / 12 非有限面 + 292 退化面**、target_fullA_roi **3 退化面 + 494 非流形边（367 在 0 m ROI 内）**；`mesh_repair.py` 输出独立候选并原样通过 `load_mesh`，`mapping_check.json` 证实顶点/面号 100% 精确可回溯且重复运行字节一致；`target_fullA_roi` 禁用平滑 |
| A4 指标与 C2 | **PASS（SHA-256 绑定+诊断） / 缺面率 NOT_RUN**：`a4_metrics.py` 强制绑定 `input_digests.json` 字节摘要，复算 fullA 同源 **0.392/1.065 m**、25 帧分带 370.91/72.39/361.74=805.04 m²、面积抽样 0.105/0.864 m、主分量 4,235,192/4,336,084=97.67%；`a4_c2_full.py` 补全 `roofsouth25` 逐格方向对门控（西立面 `ge3=0%`）；缺面率需 R5-B 独立参考 |
| A5 T14 与脚本 | **照片跨主机/第二遍日志/本地工作区/检查式脚本 PASS；全 A `fused.ply` 复用 FAIL/UNKNOWN**：1451 张 Linux 原图逐文件 SHA-256 与 Windows 0 差异；`t14_inventory.py` 补 PIL `im.load()` 与截断负例，`roof15` 15/15 PASS、`roofsouth25` 25/25 PASS；`run_roof15.sh`/`run_roofsouth25.sh` 正式收口到 `run_dense_checked.sh`；`c2_fullA.py` 修复归档导入依赖 |
| 回归 | **130 passed in 16.02 s + v4 12 passed in 0.21 s**（原 106 + R5 新增 24；Open3D 懒加载隔离通过；`bash -n` 与 `git diff --check` 通过） |
| R5-B/C/D、L0-C、T15、T16 | **NOT_RUN / FROZEN**（待进入 R5-B 冻结独立参考与 `acceptance_spec.yaml`） |

## 目标照片（请先看）

- 总览：`01_target/annotated/DJI_20260730091225_0713.JPG`（A 左、B 右、游乐场中间）
- 反方向：`01_target/annotated/DJI_20260730091254_0745.JPG`（留出复核）
- 种子立面：`01_target/annotated/DJI_20260730085940_0995.JPG`（A 南立面 4/4 角点；B 被遮挡）
- 北侧：`01_target/annotated/DJI_20260730091755_0040.JPG`
- 屋顶：`01_target/annotated/DJI_20260730090538_0330.JPG`
- 未标注原图：`01_target/original/`
- 2× 放大：`01_target/crops/0995_A_facade_x2.jpg`、`0330_A_roof_x2.jpg`
- 视角/坐标/状态：`01_target/index.md`

旧三联图 900×2399/幅的纵横比错误已复现并废弃；本轮全部使用 2048×1355 去畸变图 + 同一 PINHOLE 参数，或 8192×5460 原图核对。

## 交付目录

| 目录 | 内容 |
|---|---|
| `01_target/` | 原图/标注/放大、视角清单、坐标表、a1_meta.json |
| `02_coordinates/` | 1451 配对、R/t、正逆变换、残差、留出、回归点/错误变体、0995 深度窗口、重投影 |
| `03_mesh/` | 三份坏网格的 NaN/退化/非流形索引、邻域、局部图、正式入口错误 |
| `04_metrics/` | 同源距离、分带、面/面积采样、C2 全视角与逐格支持、1/2/3 m 敏感性 |
| `05_T14/` | 1451 照片解码 CSV/JSON、两遍 PatchMatch 日志摘要、融合来源判定、脚本负例 |
| `06_regression/` | 106/12 回归与新增负例 |
| `experiment_log.md` | 命令、输入输出、失败与重试、资源 |
| `task_status.csv` | 每项 PASS/FAIL/BLOCKED/NOT_RUN |
| `handoff.md` | 给 Codex 的修复清单、给用户的确认项 |

## 已完成的 R5-A 整改清单

1. `scratch/r4/t15_feature_table.py`：改为完整精度 `transform.json` 正逆刚体变换并做往返断言；输出 `02_coordinates/feature_projections.{csv,json}`。
2. `scratch/r5/mesh_repair.py` + `topology_location.py`：保留原坏网格（仍被 `load_mesh` 拒绝），生成字节可复现的显式剔除候选与精确索引映射（归档于 `labwire:/home/guo/data2/r5_codex_268dc60.0rcUsdkf/candidates/`），并核验 `mapping_check.json` 与 ROI 内 367/494 非流形边位置。
3. `scratch/r5/a4_c2_full.py` + `scratch/r4/c2_fullA.py`：校验工作区/模型 SHA-256、补全逐格方向对门控（`angle ≥ 10°, baseline ≥ 3 m`）、修复 `c2_fullA.py` 归档导入依赖与全视角输出；证实 `roofsouth25` 西立面 3 视角支持为 0。
4. `scratch/r5/a4_metrics.py` + `scratch/r5/input_digests.json`：强制校验 mesh/cloud/model SHA-256 字节摘要，提取 `horizontal_candidates`，懒加载 Open3D，撤回 805 m² 真实屋顶、81.8% 覆盖率与 6.10 m 自身误差。
5. `scratch/r4/run_dense_checked.sh` + `run_roof15.sh`/`run_roofsouth25.sh` + `scratch/r2/t14_inventory.py`：统一检查式退出码（stale 20 / list 21 / missing 127 / upstream 原码）、`fused.ply` 有效载荷校验、`load_mesh` 校验与 PIL `im.load()` 截断拒绝。
6. 现有全 A `fused.ply`（16:58）早于 geometric 结束（22:46）且 `RUN_SUMMARY` 记为 photometric，继续禁止复用为最终 geometric 融合。

## 下一步（R5-B 入口条件）

1. 当前以南楼 `id18` 作局部诊断、北楼 `id40` 作邻楼对照（用户如改选其他楼栋需重算局部指标）；最终仍覆盖全 A 1451 有效观测范围并单列核心区。
2. 进入 **R5-B**：使用 `01_target/pilot_candidates.csv` 中的留出互补 `train` 视角（优先补齐西立面与屋角）完成多视角人工标定、三角化与留出回投，按重复标注误差校准并冻结 `acceptance_spec.yaml`。
3. 严禁跳过 R5-B 启动 R5-C 重建/融合、R5-D L0-C、4096 或 T16。

## 未做/禁止

未启动新 SfM、PatchMatch、融合、Poisson、全量语义或正式 L0-C；4096、全 A 融合、T16 继续冻结。原始照片、模型、旧深度和旧结果未覆盖。
