# Gate 2~3 hierarchical v4 — 第 1 阶段闸门（2 帧 Smoke）报告

- **日期**：2026-12-08
- **代码**：`pipeline/adapters/grounding_sam2.py`、`pipeline/transforms.py`、`pipeline/hierarchy_v4.py`、`pipeline/area.py`、`pipeline/render_layers.py`、`pipeline/v4_smoke.py`、`tests/test_v4.py`
- **范围**：**只跑 2 帧真实 smoke（g3173 B + g3101 A）**；未跑 30 帧、未跑 593 帧、未跑 3D 投票
- **输出**：`stage1_sem/pilot_v4/`
- **flat v3.0**：已冻结为只读对照基线，未再改 `area_cap` 或参数

---

## 1. 本轮实现的架构

### 1.1 Adapter 解耦

`GroundingSam2Adapter` 只负责：

- `phrases: [...]` 数组 → GroundingDINO 的 `" . "` 拼接；
- ROI 裁剪 / resize / 可选 pad / 坐标还原；
- 框与掩码回映射到原图坐标；
- 记录 `model_wh`、`scale`、`pad`、ROI 完整变换。

层级、面积、像素仲裁、落盘、渲染均在 `hierarchy_v4.py` / `render_layers.py`，不依赖具体模型。

### 1.2 双层独立落盘

每帧 `.npz` 含：

- `parent_class_map`
- `parent_instance_map`
- `parent_conf_map`
- `part_class_map`
- `part_conf_map`
- `part_parent_instance_map`
- `label_map` / `label_conf_map`（兼容派生：部件在父实例内覆盖父层，置信度跟随获胜层）

硬断言：所有非 BG 部件像素必须有 `parent_instance_id`，且与同像素 `parent_instance_map` 一致；越界部件像素先裁剪并记录 `outside_pixels`。

### 1.3 两级推理

- 第一级：全图 + 2×2 重叠切片（0.60 重叠），提取 parent；
- 第二级：按 building 父实例框从 8192×5460 原图裁剪，提取 `glass curtain wall / balcony railing / rooftop equipment` 部件；
- 保留原图分块复查路径（本轮记录 `part_crops`、`new_candidates`）；
- 记录 8K ROI、模型实际输入尺寸、scale/pad 往返变换。

### 1.4 面积

`visible_surface_area_m2` 由深度图积分可见 3D 表面积；无深度时一律 `unknown`，不用画面占比替代。VLM `area_range_m2` 仅软告警，本轮 `actual_rejects=0`。双高度平面单测通过（z=10/20 面积比 4.0，误差 <2%）。

---

## 2. 测试结果

`tests/test_v4.py` **9/9 PASS**：

```text
PASS transform_roundtrip    非方形 crop/resize/pad 往返
PASS tile_merge             tile 接缝/重复框合并
PASS overlay_regression     ov 缩放 / 非方形 ROI 回归
PASS mock_e2e               Mock Adapter 端到端 + 双层落盘 + 独立渲染
PASS area_dual_height       双高度平面几何一致性
PASS adjacency_exact        共享边/边界面/孤立面
PASS smoothing_exact        指定面更新，其余面不变
PASS seg_summary            A/B 分区不覆盖
PASS schema_diff            四字段 schema 与现有读写端一致
```

重要修复：`face_adjacency_lean` 的 `tri` 必须是 **edge-major** `np.tile(np.arange(nf),3)`，此前 `repeat` 会让边与面错位，单测抓出并已修正生产投票代码。

`tests/test_report.json` 已落盘。

---

## 3. 2 帧真实 smoke 结果

| 帧 | parent BG | building 占全图 | part 占全图 | part 占父实例 | 父实例 | building 实例 | part 候选 | 越界裁剪像素 | 8K 复查新增 | 全屏候选 | GroundingDINO 入模 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| g3173 B | **58.92%** | 17.89% | **1.18%** | 6.59% | 3881 | 15 | 21 | 8,044 | **+5** | 0 | 800×1122 |
| g3101 A | **45.17%** | 22.65% | **3.94%** | 13.96% | 1942 | 45 | 71 | 29,414 | **0** | 0 | 1134×800 |

对比 flat v3.0：

| 帧 | flat v3 BG / building | v4 parent BG / building |
| :--- | :--- | :--- |
| g3173 | 53.05% / 16.95% | 58.92% / 17.89% |
| g3101 | 41.77% / 24.72% | 45.17% / 22.65% |

- **预登记红线**：两帧均 PASS（g3173 BG≤65%、building≥10%、roof≤5%；g3101 BG≤55%、building≥10%）。
- **但**：v4 parent BG 比 flat v3.0 分别 **+5.9 / +3.4 个百分点**；building 一帧略升、一帧略降。因此“错标改善”只算**部分通过**，不能宣称全面改善。
- 部件层新增 1.18% / 3.94%，但 rooftop 只有 24 像素，部件召回仍低。
- 父实例数量很高（3881 / 1942，building 15 / 45），说明 connected-components 仍碎片化；这是下一轮需要合并的工程点。

---

## 4. 三项独立验收状态

| 项 | 状态 | 理由 |
| :--- | :--- | :--- |
| **链路验收** | **PASS** | 9/9 单测 + Mock E2E + 2 帧 smoke + 独立渲染计数一致 + 部件父实例硬断言通过 |
| **错标改善** | **PARTIAL** | 两帧预登记红线通过，但 parent BG 比 flat v3.0 升 3~6pp；仅有 2 帧；g1407/g1673 未跑 v4 |
| **迁移验证** | **NOT_VERIFIED** | 单场景 2 帧，无跨场景/跨季节数据 |

物理面积：`UNKNOWN`（2D smoke 无深度图）；双高度平面几何单测 PASS，但实际场景面积未验证。

---

## 5. 产出

- `stage1_sem/pilot_v4/seg/{A,B}/seg_*.npz`（双层 maps）
- `stage1_sem/pilot_v4/render/`（parent / part / label 三层独立渲染 + counts CSV/JSON）
- `stage1_sem/pilot_v4/compare/`（v3.0 flat vs v4 parent/part/label 并排）
- `stage1_sem/pilot_v4/tracking/8k_part_g3173.jpg`、`8k_part_g3101.jpg`（8K 局部拆部件追踪）
- `stage1_sem/pilot_v4/v4_local_diagnostics.json`（g1673 预登记未跑；g3101 已运行）
- `stage1_sem/pilot_v4/part_crop_tracking.json`
- `stage1_sem/pilot_v4/v4_acceptance_status.json`
- `tests/test_report.json`

**停止点**：等确认 2 帧 smoke 通过后，再启动 v4 的 30 帧；本轮不跑全量。
