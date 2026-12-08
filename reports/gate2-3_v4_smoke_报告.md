# Gate 2~3 hierarchical v4 — 第 1 阶段闸门（2 帧 Smoke）报告

- **日期**：2026-12-08
- **代码**：`pipeline/adapters/grounding_sam2.py`、`pipeline/transforms.py`、`pipeline/hierarchy_v4.py`、`pipeline/area.py`、`pipeline/render_layers.py`、`pipeline/v4_smoke.py`、`tests/test_v4.py`
- **GitHub Commit**：`db4e0b2`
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

## 3. 2 帧真实 smoke 结果（补丁后重跑）

### 3.1 parent / part 主表

| 帧 | parent BG | parent building 占全图 | part 占全图 | part 占父实例 | 父实例 | 带部件父实例 | part 候选 | 越界裁剪 | 8K 复查 raw/去重后/赢得像素 | 全屏候选 | GDINO 入模 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| g3173 B | **58.42%** | 17.87% | **7.26%** | 40.64% | 3907 | 15 | 9 | 8,221 | **5 / 5 / 15,649** | 0 | 800×1122 |
| g3101 A | **45.17%** | 28.19% | **3.90%** | 13.84% | 1942 | 45 | 10 | 6,895 | **0 / 0 / 0** | 0 | 1134×800 |

### 3.2 父实例计数拆账（不合并，只过滤碎屑）

| 帧 | raw parent 候选 | 去重后候选 | 仲裁后有效实例 | 极小碎片 (<400 px) | 进入 L2 的父实例 | 总 crop 次数 | 跳过碎屑 | 细长切段实例 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| g3173 B | 57 | 46 | 3907 | **3824** | **4** | **6** | 11 | 2 |
| g3101 A | 93 | 62 | 1942 | **1890** | **6** | **7** | 39 | 1 |

说明：`valid_parent_instances` 是连通域切出的全部实例；其中绝大多数是 <400 px 碎屑，未进入 8K 部件裁剪。**未做全局形态学闭运算/合并**，避免把相邻真实主体粘连。

### 3.3 v4 兼容 `label_map` vs flat v3.0 同口径（同一 20 类、同帧同 ROI）

| 帧 | 来源 | BG | concrete | glass | balcony | road | roof | sidewalk | grass | bare |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| g3173 | flat v3.0 | 53.05% | 16.95% | 0 | 0 | 17.05% | 0 | 1.32% | 3.15% | 3.85% |
| g3173 | v4 label_map | **58.42%** | 10.61% | 0 | **2.02%** | 11.35% | **5.24%** | 1.34% | 0.63% | 5.87% |
| g3101 | flat v3.0 | 41.77% | 24.72% | 0 | 0.96% | 13.10% | 0 | 4.92% | 9.47% | 2.75% |
| g3101 | v4 label_map | **45.17%** | 24.28% | 0 | 1.01% | 8.89% | **2.89%** | 4.05% | 9.69% | 0.96% |

**判读**：v4 兼容 `label_map` 的 BG 比 flat v3.0 分别 **+5.4 / +3.4 个百分点**；building 分别 **-6.3 / -0.4 个百分点**；新增 rooftop/balcony 部件，部分来自原 flat 的 building 像素。不能把“v4 parent building”直接和“flat concrete”硬比；以上是同口径 label_map。

### 3.4 8K 复查闭环

`recheck_original_tiles` 已正式合并进 parent 候选池，与原候选一起走同一套 `dedup_candidates → area_cap → priority+score 仲裁 → connectedComponents`：

- g3173：raw **5** → 去重后保留 **5** → 最终赢得 **15,649** 像素；
- g3101：raw **0** → 去重后 **0** → 赢得 **0** 像素。

不再存在“not merged 空跑”。

### 3.5 运行边界

- 词表：`configs/01_scene_vocab_v4.json`，SHA256 **`a6d446de75584d624f455893fd22a4520dddf73b6427935d5c0eb15ca8e4469a`**；来源：**复用 71316d4 的 v4.0 词表，未使用住宅窗实验版**。
- 住宅窗补充短语（`glass window` / `residential window`，阈值 0.50）单独放在 `configs/01_scene_vocab_v4_window_exp.json`，**不参与主 smoke**。
- GPU 显存峰值：**6182.6 MiB**（RTX 3060 12GB）。
- 输出目录边界：`stage1_sem/pilot_v4/`；旧 `stage1_sem/gate3_seg/`、`pilot_30/` 只读。
- 物理面积：**UNKNOWN**（2D smoke 无深度图）；不启用面积拒绝，`actual_rejects=0`，`area_prior_warnings=0`。

## 4. 三项独立验收状态

| 项 | 状态 | 理由 |
| :--- | :--- | :--- |
| **链路验收** | **PASS** | 11/11 单测（含非建筑双父类 Mock E2E）、Mock E2E、2 帧 smoke、独立渲染 CSV↔npz 逐类交叉校验、部件父实例硬断言、recheck 合并闭环 |
| **错标改善** | **FAIL** | g3173 同口径 label_map rooftop **5.2442% > 5.00%** 预登记红线；BG 掩码相等，但屋顶红线 FAIL。只有 2 帧，g1407/g1673 未跑 v4 |
| **迁移验证** | **NOT_VERIFIED** | 单场景 2 帧，无跨场景/跨季节数据 |

**30 帧放行状态**：待人工核对；本轮未启动。

## 5. 仍待下一轮

1. 父实例碎片化（3824/1890 个 <400 px）仍是主要噪声源；本轮只过滤、不合并，下一轮可做“只对进入 L2 的碎屑做阈值/邻域合并”。
2. 部件召回仍偏弱（g3173 part 7.26% 主要来自 balcony/roof；glass 仍 0）；住宅窗实验版待单独评估。
3. g1407/g1673 未跑 v4，四帧独立回归待 30 帧放行后执行。
4. 物理面积需要深度图后才能从 UNKNOWN 转为可用；当前不阻塞 2D pilot。

## 6. 只读复核（2026-12-08，补丁后两帧）

### 6.1 两层 BG 掩码逐像素断言

| 帧 | parent BG 整数 | label BG 整数 | 总像素 | 掩码相等 |
| :--- | :--- | :--- | :--- | :--- |
| g3173 B | 1,633,090 | 1,633,090 | 2,795,520 | **True** |
| g3101 A | 1,262,682 | 1,262,682 | 2,795,520 | **True** |

依据：`np.array_equal(parent_class_map == 0, label_map == 0)` 逐像素断言；两层 BG 整数计数写入 `audit/bg_equality.json`。

### 6.2 g3173 rooftop_max=5% 红线重算

| 项 | 值 |
| :--- | :--- |
| 类映射 | `class_id=5` → `rooftop_structures` |
| ROI | 全画幅 `[0,0,2048,1365]` |
| 分母 | 2,795,520 像素 |
| parent / part / label rooftop 像素 | 0 / 146,604 / **146,604** |
| 比例 | **5.2442%** |
| 红线 | `rooftop_max=5.00%` |
| 结果 | **FAIL** |
| 仲裁证据 | 父层无 rooftop 类；rooftop 来自 part 层（priority 40，mean conf 0.4099）；最大连通域 146,390 px，bbox `[0,712,273,1365]`，parent instance 2；crop 由 2 段 8K ROI 组成，GDINO 入模 1333×612 |

证据文件：

- `deliverables/gate2-3_pilot_v4_smoke/audit/bg_equality.json`
- `deliverables/gate2-3_pilot_v4_smoke/audit/rooftop_redline_g3173.json`
- `deliverables/gate2-3_pilot_v4_smoke/audit/rooftop_g3173_overlay.jpg`

**结论**：5.24% 与旧红线同口径（同一 20 类 label_map、全幅 ROI、同一像素分母），因此 **FAIL**；不改阈值、不调词表。

**停止点不变**：基础链路 PASS、30 帧放行待核对、错标改善 FAIL、迁移 NOT_VERIFIED；本轮未跑任何 GPU 批任务。

## 7. 父实例 2 的 146,390 px 屋顶连通域定位（只读，2026-12-08）

### 7.1 实例与连通域

- 父实例 2：2048 尺度 bbox `[0,516,273,1365]`，共 **184,077 px**；
- 其中 rooftop 类 5：**146,580 px**（2048 尺度，占父实例 **79.64%**），bbox `[0,712,273,1365]`；
- 类 5 在父实例 2 外仅 **476 px**（已裁剪并记录），所以裁剪前 raw mask 估计约 **147,056 px**；
- 结论：**错误在进入父实例裁剪之前就已经存在**，不是裁剪/膨胀造成的。

### 7.2 两段 crop 同尺度证据

| 段 | 8K ROI | 模型输入 | GDINO 入模 | 屋顶像素（8K crop） | 父实例像素 | 占父实例 | 均值 conf | 新候选 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| seg0 | `[0,1728,1200,4340]` | 470×1024 | 1333×612 | 1,380,400 | 1,923,888 | 71.8% | 0.4099 | 1 |
| seg1 | `[0,2848,1200,5460]` | 470×1024 | 1333×612 | 2,345,280 | 2,421,744 | 96.9% | 0.4099 | 1 |

每个 crop 的 6 格同尺度证据（`audit/instance2_seg{0,1}_evidence.jpg`）：

1. 原图 8K crop；
2. 检测框（**派生自最终 mask；raw GDINO box 未保存**）；
3. raw mask 面板：**RAW SAM2 mask 未保存**，显示最终 post-clip mask；
4. 最终 rooftop mask 回映射到原图 crop；
5. 父实例 2（蓝）+ rooftop 轮廓（红）；
6. 最终 `label_map` 仲裁：rooftop 红、parent building 灰。

### 7.3 错误最早出现在哪一步

**可证据化的最早步骤：L2 部件模型候选 mask 本身**。它在父实例裁剪前已覆盖父实例 2 的 79.64%；裁剪只去掉 476 px，不是原因。但现有产物没有保存 raw GDINO box / raw SAM2 mask / 逐候选仲裁前记录，因此**无法进一步区分是 GDINO 框过大，还是 SAM2 把整段立面/屋面抠进来**。

缺项清单：

- 每段 crop 的 raw GDINO boxes/scores（按 phrase/class）；
- raw SAM2 mask（父实例裁剪前）；
- 逐候选的 class/score/mask（部件仲裁前）；
- 只保存了 `new_candidates` 计数，未保存候选级记录。

**最终放行错误的步骤**：part 层类别 5 以 priority 40、conf 0.4099（刚过 0.40 阈值）覆盖父层 building 像素，进入 `label_map`。这是最后一个可控闸门，但根因更早。

### 7.4 不动的边界

- 保留 `e9387f7` 的 FAIL 证据；
- 未改词表、阈值、`error_manifest.json`、冻结红线；
- 未启动 GPU 批任务。

## 8. L2 两段 crop 追踪重放（2026-12-08）

### 8.1 重放条件

- 原模型：GroundingDINO base + SAM2.1 Hiera Large；
- 原词表：`configs/01_scene_vocab_v4.json`，SHA256 `a6d446de...`（已断言一致）；
- 原阈值、原预处理（fp16 autocast、processor 输入 1333×612/1333×612）、原两段 ROI；
- **不重跑 L1**：父实例掩码直接复用 `seg_3173.npz` 的 `parent_instance_map==2`；
- 不改变候选接受逻辑：仅阈值过滤，无类别面积门卫，part 层 priority+score 仲裁。

**重放结果：完全复现原最终结果。**

| 检查 | 原值 | 重放值 | 相等 |
| :--- | :--- | :--- | :--- |
| rooftop 像素（父实例 2） | 146,580 | 146,580 | **True** |
| balcony/class3 像素 | 88 | 88 | **True** |
| `part_class_map`（父实例内） | — | — | **True** |
| `label_map`（父实例内） | — | — | **True** |

### 8.2 候选分阶段记录

| 候选 | 类/实际短语 | GDINO 原始框（model 470×1024） | 分数 | SAM2 raw mask | crop 8K | full 8K | 2048 | 父裁剪后 | 最终赢得 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| seg0_c3 | balcony / `metal balcony glass balcony balustrade` | `[25.55, 82.96, 310.30, 212.28]` | 0.4389 | 15,168 px (1024×470) | 98,754 px | 98,754 px | 6,168 px | **88 px**（外 6,080） | 88 px |
| seg1_c5 | rooftop / **`solar panel`** | `[2.03, 0.87, 432.13, 1013.51]` | **0.4098** | 360,697 px (1024×470) | 2,350,064 px | 2,350,064 px | 147,056 px | **146,580 px**（外 476） | 146,580 px |

坐标系：

- GDINO 框 / 送 SAM2 框：`model_input_xyxy`（1024 高 × 470 宽）；
- SAM2 raw mask：`model_input_mask`，1024×470；
- crop：8K crop 局部坐标；full：8192×5460 全图坐标；map：2048×1365。

### 8.3 两子块同全图网格的交/并/独占

| 集合 | bbox（2048） | 像素 |
| :--- | :--- | :--- |
| seg0 候选（class3 balcony） | `[21,489,196,566]` | 6,168 |
| seg1 候选（class5 rooftop，裁剪前） | `[0,712,273,1365]` | 147,056 |
| 交集 | 空 | **0** |
| 并集 | `[0,489,273,1365]` | **153,224** |
| seg0 独占 | `[21,489,196,566]` | 6,168 |
| seg1 独占 | `[0,712,273,1365]` | 147,056 |

rooftop-only：seg0 **0**、seg1 **147,056**、交集 **0**、并集 **147,056**、seg1 独占 **147,056**；父裁剪后 **146,580**。

### 8.4 最早异常阶段

**GDINO 框阶段。**

- 实际匹配短语为 **`solar panel`**，分数 **0.4098**；
- GDINO 原始框 `[2.03,0.87,432.13,1013.51]` 在 470×1024 模型 crop 上占 **91.5% 宽 × 99.4% 高**；
- 框已经覆盖几乎整个 crop，SAM2 只是在大框内生成 360,697 px 的 raw mask；
- 因此最早能看到异常的是 **GDINO 框过大**，不是 SAM2 回映射、父裁剪或跨段合并；
- 最终仲裁以 part priority 40、score 0.4098（刚过 0.40）接受该 mask，进入 `label_map`。

### 8.5 缺项

重放已保存 raw GDINO 框/分数/实际短语、raw SAM2 mask、crop/full/map/父裁剪/最终仲裁各阶段 mask 与 bbox/像素数，**不再缺项**。

**结论**：重放精确复现 146,580 px 屋顶；最早异常在 GDINO `solar panel` 框阶段。红线仍 **FAIL**；未改词表/阈值/红线，未跑 30 帧/593/3D。

## 9. seg1 有预算外扩 ROI 重放 + 边界触发复核（2026-12-08）

### 9.1 外扩 ROI（只用真实像素，无补黑边）

| 项 | 原 ROI | 外扩 ROI |
| :--- | :--- | :--- |
| 8K 坐标 | `[0,2848,1200,5460]` | `[0,1728,2400,5460]` |
| 边界 | x0=原图边界、y0=人为切分、x1=人为边距、y1=原图边界 | x0=原图边界、y0/ x1=外扩真实像素、y1=原图边界 |
| 入模尺寸 | 470×1024，GDINO 1333×612 | **659×1024**，GDINO **1243×800** |

外扩后候选：

- class3：`metal glass balcony balustrade`，0.4297；
- class5：`roof`，0.4281；
- class5：`solar panel`，**0.5256**，但落在**父实例 2 之外**（预裁剪 18,768 px，父内 0）。

**按原图区域比较**：旧屋顶 146,580 px，新屋顶与旧交集 **0**，旧屋顶被新结果覆盖 **0.0%**；原来覆盖整片立面的 solar panel 候选**消失**，新检出只在原立面之外（游乐设施/小屋顶）。这不是“框占比变小”的假改善，而是原立面确实不再被该候选覆盖。

### 9.2 通用边界触发复核（配置门控）

- 触发：L2 候选 **接触人为 crop 边界**；接触只触发复核，不直接拒绝；
- 决策：`mask_frac >= large_fraction (0.5)` 且 `recheck_overlap_ratio < overlap_min (0.2)` 才丢弃原候选；
- 预算：`expand_fraction=0.5`、`max_expand_factor=3.0`、`max_rechecks=2`；
- 原始候选与复核候选均留证（`boundary_rechecks`）。

本轮：

- g3173：1 次边界复核、**1 个候选丢弃**；
- g3101：2 次边界复核、**0 个丢弃**（合法贴边未误杀）。

新增单测：`boundary_recheck_decision`——小部件贴边 keep、大 mask 无重叠 drop、大 mask 有重叠 keep；**12/12 单测 PASS**。

### 9.3 两帧重跑后的红线与回归

| 检查 | 结果 |
| :--- | :--- |
| g3173 rooftop 像素 | **24 px**（原 146,604） |
| g3173 rooftop 比例 | **0.0009%**，红线 5% → **PASS** |
| g3173 原 146,580 px 立面区域 | **100% `building_facade_concrete`，0 rooftop** |
| g3101 与上一版 v4 label 差异 | 所有类 <0.001pp，**NO_REGRESSION** |
| 父层/兼容层 BG 掩码 | g3173 **1,633,090 = 1,633,090**，g3101 **1,262,682 = 1,262,682**，逐像素 **True** |

g3173 同口径 label：BG 58.418%、building 15.85%、rooftop 0.0009%；g3101 基本不变（BG 45.168%、building 24.284%）。

### 9.4 状态

| 项 | 状态 |
| :--- | :--- |
| **基础链路** | **PASS**（12/12 + Mock + 2 帧 smoke + 边界复核单测） |
| **g3173 屋顶红线** | **PASS**（0.0009% < 5%） |
| **g3101 回归** | **NO_REGRESSION** |
| **BG 同口径** | 仍比 flat v3.0 **+5.4/+3.4pp**（未解决，不冒充改善） |
| **30 帧放行** | **待人工核对，未放行** |
| **迁移验证** | **NOT_VERIFIED** |

证据：`pilot_v4/trace_replay_expanded/`、`pilot_v4/audit_post_recheck/post_recheck_metrics.json`。

**停止点**：未启动 30 帧、593 帧、3D 投票；未改词表/阈值/冻结红线。

## 10. 固定 30 帧 + 独立 4 帧回归（2026-12-08）

### 10.1 运行边界

- 30 帧清单：`docs/pilot30_frozen/pilot_30_frames.csv`；独立回归 4 帧：`g1407`、`g1673`、`g3101`、`g3173`。
- 主词表：`configs/01_scene_vocab_v4.json`，SHA256 `a6d446de75584d624f455893fd22a4520dddf73b6427935d5c0eb15ca8e4469a`；未混入 `window_exp`，未改阈值。
- 输出目录：`stage1_sem/pilot_v4/`；旧 `stage1_sem/pilot_30/` 只读。
- 30 帧均值**不含** 4 张回归帧；4 帧单独成表。
- 物理面积：**UNKNOWN**；面积拒绝未启用。
- 显存峰值：**6378.7 MiB**；34 帧推理墙钟 **1897.3 s（31 分 37 秒）**；汇总 finalize 1.3 s。

> 说明：summary 中的 `actual_rejects` 是父层候选拒绝数，不是面积拒绝；本轮 `area_status=unknown`、`area_prior_warnings=0`，面积拒绝关闭。

### 10.2 自动化核验

| 检查 | 结果 |
| :--- | :--- |
| 跨层 BG 逐像素相等 | **34/34 PASS** |
| CSV ↔ NPZ 逐类交叉校验 | **102/102 PASS**（34 帧 × parent/part/label） |
| 30 帧均值复算 | 最大差 **0.0** |
| v4 vs flat 同口径复算 | 最大差 **0.0** |
| 渲染图 / 并排图 | 34×3 渲染、4×3 并排，全部存在 |
| 单测 | **12/12 PASS**（含边界复核决策） |
| 词表 SHA | PASS |
| 4 帧预登记红线 | **3/4 PASS，g1673 FAIL** |

### 10.3 4 帧预登记红线

| 帧 | 结果 | concrete | glass | rooftop | BG | 失败项 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| g1407 A | **PASS** | 25.980%（≥15%） | 0 | 0.077%（≤5%） | 29.535%（≤45%） | — |
| g1673 A | **FAIL** | 43.711%（≥15%） | 0（≤5%） | 0 | **23.218%（>20%）** | **BG 超限** |
| g3101 A | **PASS** | 24.284%（≥10%） | 0 | 2.890% | 45.168%（≤55%） | — |
| g3173 B | **PASS** | 15.853%（≥10%） | 0 | 0.001%（≤5%） | 58.418%（≤65%） | — |

**g1673 失败定位**：不是局部 ROI 问题，也不是 part 越界。

- flat v3.0：BG 8.042%、grass 12.884%、bare soil 23.438%、concrete 43.195%；
- v4 label：BG **23.218%**、grass **3.874%**、bare soil **14.368%**、concrete 43.711%；
- 按 2048 网格最近邻对齐后，flat 草地像素 **90.29%**（324,950 px）落入 v4 BG，flat 裸土 **17.58%**（115,262 px）落入 v4 BG；
- g1673 局部 ROI `[0,751,922,1365]` 内父层以 concrete 432,217 px 为主，另有 sidewalk 30,516、grass 12,083、bare 10,159；part 为空。局部 ROI 正常，失败来自**全图草地/裸土漏检**。

### 10.4 30 帧同口径均值（不含 4 帧回归）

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

均值 BG 略低，但**逐帧并不稳定**：30 帧中 **19 帧 BG 变差**、**14 帧 BG 变差 >1pp**；**9 帧 concrete 下降 >1pp**。均值改善不能代表逐帧改善。

#### 屋顶类过检（阻断项）

30 帧中 **5 帧 rooftop >1%**，而 flat v3.0 在这些帧均为 0：

| 帧 | v4 rooftop | part 占全图 | part 占父实例 | v4 concrete | flat concrete |
| :--- | ---: | ---: | ---: | ---: | ---: |
| g1734 A | **26.872%** | 26.87% | **76.68%** | 8.170% | 19.462% |
| g2132 B | **25.629%** | 25.64% | **63.21%** | 14.919% | 40.819% |
| g1317 B | **12.556%** | 12.56% | 42.18% | 17.210% | 29.647% |
| g2091 A | **11.739%** | 11.74% | 23.76% | 37.667% | 50.886% |
| g1001 A | **2.299%** | 2.30% | 35.25% | 4.223% | 6.510% |

可视化确认：g1734/g2132 的高层整片屋面/立面被 part 层覆盖为 `rooftop_structures`（深灰），同时 concrete 大幅下降。该过检不是边界复核引入：上述帧中只有 g1317 触发 1 次边界丢弃，g1734/g2132/g2091 均未触发。

### 10.5 边界复核统计

| 范围 | 触发复核 crop | 丢弃候选 | 涉及帧 |
| :--- | ---: | ---: | :--- |
| 30 帧 | 14（g3469/g1001/g446/g1504/g1937/g1317/g2132 各 2） | **7**（g446 2、g1504 2、g1937 2、g1317 1） | g446、g1504、g1937、g1317 |
| 4 帧回归 | 5 | **1** | g1407 2 次复核/0 丢弃；g1673 0/0；g3101 2/0；g3173 1/1 |

g3173 屋顶红线仍 **PASS**（24 px，0.0009%）；g3101 仍 **NO_REGRESSION**。

### 10.6 闸门结论

**30 帧闸门：FAIL（不放行）。**

1. **g1673 预登记红线 FAIL**：BG 23.218% > 20%，由全图草地/裸土漏检造成；
2. **30 帧屋顶类严重过检**：均值 2.724% vs flat 0.093%，4 帧 >10%，最高 26.872%，并伴随 concrete 均值 -2.799pp；
3. 一致性核验全部 PASS，但质量闸门不通过；未改词表、阈值、冻结红线。

**下一步只能在人工批准后做**：定位父层草地/裸土漏检与 part 层 rooftop 过检（例如 rooftop part 占父实例面积比例的上限检查，需单独设计并预登记），修完后重跑 30+4 与红线；**不启动 593 帧、不启动 3D 投票**。
