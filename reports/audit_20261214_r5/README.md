# R5-A — 真实几何专项：目标照片、坐标、网格与统计复核

基线：`audit/t01-r2@7dec428`。本轮只做**只读核对、原数据复算、可视化、离线反例与回归**；没有启动 SfM、PatchMatch、融合、Poisson、正式 L0-C 或 T16。

**第一交付物是 `01_target/` 的真实照片对照。请先确认目标楼 A 或 B；确认前 T15 不通过、L0-C 保持 NOT_RUN。**

## 一眼结论

| 项 | 结论 |
|---|---|
| A1 真实照片 | **PASS（交付）**：5 个 train 视角，保留纵横比 2048×1355；A 红、B 蓝、游乐场绿；0713 总览 + 0745 反方向 + 0995 种子立面 + 0040 北侧 + 0330 屋顶；目标身份 **BLOCKED**，待用户选 A/B |
| A2 坐标/投影 | **PASS（独立复验）**：1451 相机配对；直接中心差 P50 366.534 m；proper rigid 拟合中心/姿态残差 0（P90 1.7e-6°）；回归点误差 0.000366 m；identity/转置/重复/逆变换四种错误均可识别 |
| A3 网格 | **FAIL（原始文件）**：roof15 6 NaN 顶点/60 原始关联面；roofsouth25 3/36；target_fullA_roi 3 退化面 + 494 非流形边；正式 `load_mesh` 原样拒绝；修复版 **NOT_RUN（Codex）** |
| A4 指标 | **PASS（重算/诊断）**：fullA 576 面 vs 3,540,491 同源点 **0.392/1.065 m**；25 帧 805.04 m² 分带 370.91/72.39/361.74；面积抽样 0.105/0.864 m；C2 全 1451 视角、逐格、1/2/3 m 敏感性已交；缺面率 **NOT_RUN**（无独立参考） |
| A5 T14 | 文件/解码 **PASS**（1451/1451，8192×5460，0 解码失败）；第二遍 geometric **PASS**（`geom_consistency` 0:1451 与 1:1451 两遍）；现有 `fused.ply` 复用 **FAIL/UNKNOWN**（16:58 早于 22:46）；脚本退出码修复 **PASS（检查式 runner）** |
| 回归 | **106 passed + v4 12 passed** |
| R5-B/C/D、L0-C、T16 | **NOT_RUN / FROZEN** |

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

## 需要用户确认

**A=`id18`（游乐场南侧长楼）** 或 **B=`id40`（北侧楼）**。建议先看 0713 总览和 0995 南立面；确认 A 不代表认可几何质量。若选 B，A 的 C2–C4 指标全部重算。

## 需要 Codex 修复/复验

1. `local_to_colmap` 原样返回输入（R4）→ 用完整精度 R/t、明确源/目标/单位/左右乘、逆变换；防重复变换。
2. `mesh_io.load_mesh` 对原文件的拒绝是正确的；修复版必须独立命名、通过未放宽入口，并提供旧面号→新面号、孔洞/边界/退化/非流形/分量变化；禁止填零/静默删面。
3. C2 统计必须区分 tested/facing/in_frame/depth-valid/direction-valid，保留全部视角和逐格支持；3 m 不是正式阈值。
4. 面积/覆盖/距离必须绑定 mesh/cloud/input type/model/ROI；撤回 805 m² 真实屋顶、81.8% 覆盖率、6.10 m 自身误差。
5. `run_roof15.sh`/`run_roofsouth25.sh` 用检查式退出码；原脚本 SIGSEGV 后 `EXIT=0`、无条件 `DONE` 必须修。
6. 现有 `fused.ply` 不是最终 geometric 融合；如复用需重新生成并记录来源。

## 未做/禁止

未启动新 SfM、PatchMatch、融合、Poisson、全量语义或正式 L0-C；4096、全 A 融合、T16 继续冻结。原始照片、模型、旧深度和旧结果未覆盖。
