# Gate 2~3 hierarchical v4 — 30 帧 + 4 帧回归交付包

- **日期**：2026-12-08
- **代码**：`pipeline/`（Adapter / hierarchy / transforms / area / render / v4_smoke / v4_pilot34 / audit）+ `tests/test_v4.py`
- **范围**：冻结 30 帧 + 独立回归 4 帧（`g1407`、`g1673`、`g3101`、`g3173`）
- **主词表**：`configs/01_scene_vocab_v4.json`
  - SHA256：`a6d446de75584d624f455893fd22a4520dddf73b6427935d5c0eb15ca8e4469a`
  - 未混入 `window_exp`，未改阈值
- **输出目录**：`stage1_sem/pilot_v4/`；旧 `stage1_sem/pilot_30/` 只读
- **物理面积**：`UNKNOWN`；面积拒绝关闭
- **停止点**：**未启动 593 帧、未启动 3D 投票**

## 1. 闸门结论

**30 帧闸门：FAIL（不放行）。**

| 阻断项 | 结果 |
| :--- | :--- |
| **g1673 预登记红线** | **FAIL**：BG **23.218% > 20%** |
| **30 帧 rooftop 过检** | v4 均值 **2.724%** vs flat v3.0 **0.093%**；4 帧 >10%，最高 g1734 **26.872%** |
| 30 帧 concrete | 均值 **13.485%** vs flat **16.284%**（**-2.799pp**） |

g1673 失败原因：flat v3.0 的草地 12.884% 中 **90.29%**（324,950 px）被 v4 判成 BG，裸土 23.438% 中 **17.58%**（115,262 px）被 v4 判成 BG；局部 ROI 内 concrete 正常，问题在全图草地/裸土漏检。

rooftop 过检原因：part 层把高层整片屋面/立面判成 `rooftop_structures`，覆盖了原本的 concrete。该问题不是边界复核引入；g1734/g2132/g2091 均未触发边界丢弃，仅 g1317 触发 1 次。

## 2. 自动化核验

| 检查 | 结果 |
| :--- | :--- |
| 跨层 BG 逐像素相等 | **34/34 PASS** |
| CSV ↔ NPZ 逐类校验 | **102/102 PASS**（34 帧 × parent/part/label） |
| 30 帧均值复算 | 最大差 **0.0** |
| v4 vs flat 同口径复算 | 最大差 **0.0** |
| 单测 | **12/12 PASS** |
| 4 帧预登记红线 | **3/4 PASS，g1673 FAIL** |
| 渲染图 / 并排图 | 34×3 渲染、4×3 并排，全部存在 |
| 词表 SHA | PASS |

## 3. 4 帧预登记红线

| 帧 | 结果 | concrete | glass | rooftop | BG |
| :--- | :--- | :--- | :--- | :--- | :--- |
| g1407 A | **PASS** | 25.980%（≥15%） | 0 | 0.077%（≤5%） | 29.535%（≤45%） |
| g1673 A | **FAIL** | 43.711%（≥15%） | 0（≤5%） | 0 | **23.218%（>20%）** |
| g3101 A | **PASS** | 24.284%（≥10%） | 0 | 2.890% | 45.168%（≤55%） |
| g3173 B | **PASS** | 15.853%（≥10%） | 0 | 0.001%（≤5%） | 58.418%（≤65%） |

## 4. 30 帧同口径均值（不含 4 帧回归）

| 类别 | flat v3.0 | v4 label | 差值 |
| :--- | ---: | ---: | ---: |
| BG | 32.290% | 31.591% | -0.699 |
| building_facade_concrete | 16.284% | 13.485% | **-2.799** |
| building_facade_glass | 0.556% | 0.838% | +0.282 |
| balcony_railing_metal | 1.081% | 0.500% | -0.581 |
| asphalt_road | 14.595% | 14.579% | -0.016 |
| rooftop_structures | **0.093%** | **2.724%** | **+2.631** |
| sidewalk_pavement | 5.629% | 6.855% | +1.226 |
| grass_lawn | 14.869% | 14.228% | -0.641 |
| bare_soil_land | 4.234% | 3.210% | -1.024 |

逐帧并不稳定：**19/30 帧 BG 变差**，**14/30 帧 BG 变差 >1pp**，**9/30 帧 concrete 下降 >1pp**，**5/30 帧 rooftop >1%**。

### 屋顶过检帧

| 帧 | v4 rooftop | part 占父实例 | v4 concrete | flat concrete |
| :--- | ---: | ---: | ---: | ---: |
| g1734 A | **26.872%** | **76.68%** | 8.170% | 19.462% |
| g2132 B | **25.629%** | **63.21%** | 14.919% | 40.819% |
| g1317 B | **12.556%** | 42.18% | 17.210% | 29.647% |
| g2091 A | **11.739%** | 23.76% | 37.667% | 50.886% |
| g1001 A | **2.299%** | 35.25% | 4.223% | 6.510% |

## 5. 边界复核统计

| 范围 | 复核 crop | 丢弃候选 | 涉及帧 |
| :--- | ---: | ---: | :--- |
| 30 帧 | 14 | **7** | g446、g1504、g1937、g1317 |
| 4 帧回归 | 5 | **1** | g1407 2/0；g1673 0/0；g3101 2/0；g3173 1/1 |

g3173 屋顶红线仍 **PASS**（24 px，0.0009%）；g3101 仍 **NO_REGRESSION**。

## 6. 运行元数据

- 推理帧数：**34**（30 + 4）
- GPU 峰值：**6378.7 MiB**（RTX 3060 12GB）
- 推理墙钟：**1897.3 s（31 分 37 秒）**
- finalize：1.3 s
- `actual_rejects=11` 为父层候选拒绝数，**不是面积拒绝**；`area_status=unknown`、`area_prior_warnings=0`、面积拒绝关闭
- 完整 34 帧 npz/render 保留在实验机 `stage1_sem/pilot_v4/`；交付包只带汇总、核验、并排图和关键异常帧证据

## 7. 证据文件

- `run34/pilot_v4_30_summary.csv`：30 帧逐帧 + 均值
- `run34/pilot_v4_4_regression_summary.csv`：4 帧逐帧
- `run34/v4_vs_flat_label_same_caliber_30avg_4frames.csv`：同口径 30 帧均值 + 4 帧逐帧
- `run34/redline_status.json`：4 帧红线自动判定
- `run34/v4_34_checks.json`：BG 相等 + CSV↔NPZ 102 项
- `run34/v4_34_audit.json`：独立审计（`consistency_ok=true`，`gate_pass=false`）
- `run34/v4_34_run_meta.json`：显存、耗时、词表 SHA
- `run34/v4_34_deltas.json`：逐帧 BG/roof/concrete 差异与 g1673 混淆
- `run34/v4_local_diagnostics.json`：g1673/g3101 局部 ROI 诊断
- `run34/part_crop_tracking_34.json`：34 帧 L2 crop 追踪
- `compare/`：4 帧 × parent/part/label 并排图（12 张）
- `run34/render_evidence/`：g1673、g1734、g2132、g1317、g2091 关键渲染图
- `run34/logs/`：34 帧运行日志、局部诊断日志

## 8. 2 帧 smoke 历史

g3173/g3101 的 2 帧结果、跨层 BG 相等、g3173 外扩 ROI 因果与边界触发复核证据仍保留在：

- `audit_post_recheck/`
- `trace_replay_expanded/`
- `v4_acceptance_status.json`（含 `previous_2frame_smoke`）

## 9. 下一步（需人工批准）

1. 定位并修复父层草地/裸土漏检（g1673 为主）；
2. 设计并预登记 part 层 rooftop 占父实例面积比例检查，抑制整片高层屋面/立面过检；
3. 修复后重跑 30+4 与 4 帧红线，再申请 30 帧放行；
4. **不启动 593 帧、不启动 3D 投票**。

## 10. 定点诊断（2026-12-08，冻结后）

基线 `eb6d9dd`；diag2 冻结 ROI/对照见 `run34/diag2/diag2_freeze.json`（SHA256 `2498e001…`，提交 `0eac73d`）；diag3 实验冻结见 `run34/diag3/diag3_freeze.json`（SHA256 `6800b333…`，提交 `e919693`）。

- **g1673（diag3 修正）**：flat 的 317,848 草地来自 tile `[819,546,2048,1365]` 的候选（score 0.34931，box `[1197,547,2046,1361]`）；flat 的 SAM2 在**整张 2048 图**上分割，mask 382,173 px；v4 在 **tile 1024 裁剪**上分割，同一 box 的 mask 只有 57,060 px。**最早异常是 SAM2 输入域/上下文，不是 GDINO，也不是 L1 分辨率。** 2048 全图重放只把 BG 换成裸土，不能恢复草地。
- **g1734（diag3）**：同 crop 四组 prompt 都失败。单独请求 `roof solar panel` 仍拆成 `"roof"`/`"solar panel"`，覆盖反而升到 92.8%/84.7%；只 roof 86.1%；只 solar panel 79.2%；`glass curtain wall` 四组都稳定在 0.61/78.4%，只删 roof 会转成 glass 过检。热水器 tight crop 找到 5 个独立小候选（覆盖对照 15.3%–17.2%），但 crop 是人工指定，不能证明产线自动找到。
- **结论**：两条线都未到可集成的补丁；停在人工决策点。详见 `diag3_g1673_flat_roof_prompts_报告.md` 与 `diag2_g1673_g1734_g2132_报告.md`（后者 line 1 结论已被 diag3 修正）。
