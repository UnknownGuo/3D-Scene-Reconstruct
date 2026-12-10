# mini-A 3D 消融：A（含平滑）vs B（不平滑）

- 日期：2026-12-10
- 范围：仅 mini-A，27 帧，850,876 面
- 目的：评估 `gate3_vote.py` 末尾两轮邻接平滑对最终逐面语义结果的影响
- 约束：不重跑 2D 检测/分割；不改词表、阈值、area_cap、法向门控、投票权重、正式调色板；不覆盖任何现有文件；不改变 `gate3_vote.py` 默认行为

## 0. 结论摘要

- 现有产物/缓存中**没有保存平滑前的逐面标签**；`miniA_04_mesh_attributes.npz` 只有平滑后的 `label_id` 和 `smoothed` 标志，无法反推被平滑改写面的原标签。
- 因此 B 版做了一次**最小 3D 重算**：同一 `MINIA.obj`、同 27 帧 `seg/miniA/*.npz`、同 `poses_local.json`、同可见性/法向门控/投票权重，仅把末尾两轮平滑的 `range(2)` 改为 `range(0)`。没有加载 GDINO/SAM2，没有改 2D 产物。
- B 脚本是 `pipeline/gate3_vote.py`（HEAD `3b9fc1b`）的副本，差异只有两处：文件头说明 + `range(0)`。完整 diff 见 `gate3_vote_nosmooth.diff`。
- **验证通过**：把 B 的 `label_id / weight_best / evidence_type / confidence / class_view_count` 输入同一个 `vote_ops.smooth_edge_aware(rounds=2)`，得到的 `label_id / evidence_type / confidence / smoothed / class_view_count` 与 A **逐面完全一致**；两轮 flips 也复现为 `[207,181, 93,942]`。因此 A/B 差异可以归因于平滑，而不是投票或输入差异。
- 平滑只改非 `observed` 面：`observed` 296,094 面在 A/B 中完全不变；`unknown` 从 200,388 降到 108,232（-92,156），`inferred` 从 354,394 升到 446,550（+92,156）。
- 最终标签变化 **157,614 面（18.52%）**；`smoothed=1` 的面 **181,842**；两轮总 flips **301,123**（有面被翻两次，所以大于最终变化面数）。
- **pole / bridge 不是平滑造成的**：B（不平滑）已经有 12,501 面 pole / 366.9 m²、19,782 面 bridge / 579.3 m²；A 只是把 pole 改成 12,427 面 / 375.7 m²（-74 面，+8.8 m²），把 bridge 改成 19,973 面 / 590.6 m²（+191 面，+11.3 m²）。
- 平滑的主要作用是**把 unknown 填成 inferred**，最大汇入是 building（39,593 面 / 717.6 m²），其次是 bare_soil（9,197 面 / 83.9 m²）、tree（8,112 面 / 146.9 m²）、asphalt（7,470 面 / 119.9 m²）、sidewalk（7,065 面 / 72.7 m²）、grass（6,115 面 / 71.4 m²）、car（4,981 面 / 48.8 m²）。
- 这些数字只说明“标签怎么变”，**不说明精度提升或下降**。pole 面数略减但面积略增；bridge 面数和面积都略增；bare_soil 面数和面积都增加。不能把“可疑类面积变小”直接当成变好。

## 1. 最小重算范围

检查结果：

- `pilot_miniA_3d/miniA_04_mesh_attributes.npz` 字段：`label_id, confidence, visible_view_count, class_view_count, evidence_type, smoothed, weight_best, classes, face_count, face_order_sha1`。没有 `label_pre_smooth` / `label_raw`。
- `miniA_04_stats.json` 只有 flips 计数；`miniA_04_face_stats.csv` 只有类别汇总。
- 仓库中 `vote_ops.py` 有 `smooth_edge_aware()`，但 A 运行没有保存它的输入数组。
- 因此只能重算 3D 投票的“平滑前”状态；2D 检测/分割、mesh、位姿、词表全部复用。

B 运行命令（lab）：

```bash
export PYTHONPATH="/home/guo/data/南航读博/19.code/3D-Scene-Construct/pipeline"
export GATE_DIR="$PILOT/gate"
export TERRA_DIR="$PILOT/terra"
export SEG_OUT="$PILOT/seg"
export VOTE_OUT="$PILOT/ablation_no_smooth"
export VOTE_REGIONS=miniA
/home/guo/data/rt_venvs/gt_seg/bin/python \
  "$PILOT/ablation_no_smooth/gate3_vote_nosmooth.py"
```

- 输入 mesh：`terra/MINIA/MINIA.obj`，sha256 `aa39faf0…`
- 输入词表：`gate/gate2/01_scene_vocab.json`，sha256 `a6d446de…`
- 输入位姿：`gate/gate3/poses_local.json`，sha256 `6da94b0a…`
- 输入 2D：`seg/miniA/seg_*.npz`，27 份
- B 脚本 sha256：`74f5b210…`
- B 输出：`miniA_04_mesh_attributes.npz` sha256 `6a265ee4…`
- A 输出：`miniA_04_mesh_attributes.npz` sha256 `92e86a08…`
- `face_order_sha1`：A/B 都是 `e93402ba101bced0e72b0e4170440f15dd19b07e`

## 2. 类别统计 A vs B

`B` = 不平滑；`A` = 含两轮平滑。占比分母为 850,876 面。面积来自完整网格逐面面积求和。

| class | B faces | B share | B area m² | A faces | A share | A area m² | Δfaces A−B | Δarea A−B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 unknown | 200,388 | 23.55% | 3917.1 | 108,232 | 12.72% | 2462.9 | -92,156 | -1454.1 |
| 01 building_facade_concrete | 268,191 | 31.52% | 7416.9 | 321,737 | 37.81% | 8365.8 | +53,546 | +948.9 |
| 04 asphalt_road | 61,696 | 7.25% | 1286.2 | 71,208 | 8.37% | 1433.6 | +9,512 | +147.3 |
| 06 sidewalk_pavement | 45,467 | 5.34% | 643.0 | 51,743 | 6.08% | 685.7 | +6,276 | +42.7 |
| 07 tree_canopy | 79,571 | 9.35% | 2010.3 | 84,810 | 9.97% | 2119.6 | +5,239 | +109.3 |
| 08 shrub_hedge | 23,964 | 2.82% | 464.6 | 24,256 | 2.85% | 469.9 | +292 | +5.3 |
| 09 grass_lawn | 40,864 | 4.80% | 727.8 | 46,801 | 5.50% | 806.1 | +5,937 | +78.3 |
| 10 farmland_plot | 11,249 | 1.32% | 176.5 | 13,087 | 1.54% | 205.2 | +1,838 | +28.8 |
| 11 bare_soil_land | 60,314 | 7.09% | 1015.7 | 68,263 | 8.02% | 1094.8 | +7,949 | +79.1 |
| 13 car | 18,279 | 2.15% | 329.0 | 20,787 | 2.44% | 347.9 | +2,508 | +19.0 |
| 14 street_lamp | 1,089 | 0.13% | 18.9 | 991 | 0.12% | 18.2 | -98 | -0.6 |
| 15 traffic_utility_pole | 12,501 | 1.47% | 366.9 | 12,427 | 1.46% | 375.7 | -74 | +8.8 |
| 16 brick_compound_wall | 1,291 | 0.15% | 37.5 | 1,125 | 0.13% | 33.5 | -166 | -4.0 |
| 17 metal_fence_railing | 3,295 | 0.39% | 216.5 | 3,217 | 0.38% | 201.4 | -78 | -15.1 |
| 18 construction_site_fence | 2,935 | 0.34% | 21.3 | 2,219 | 0.26% | 16.4 | -716 | -4.8 |
| 19 pedestrian_bridge | 19,782 | 2.32% | 579.3 | 19,973 | 2.35% | 590.6 | +191 | +11.3 |

0 面类别（A/B 均为 0）：`building_facade_glass`、`balcony_railing_metal`、`rooftop_structures`、`water_pond`、`sports_court`。L2 未运行，不能把 0 当“不存在”。

## 3. 证据类型 A vs B

| evidence | B faces | B share | B area m² | A faces | A share | A area m² | Δfaces A−B | Δarea A−B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| observed | 296,094 | 34.80% | 8189.7 | 296,094 | 34.80% | 8189.7 | 0 | 0.0 |
| inferred | 354,394 | 41.65% | 7120.7 | 446,550 | 52.48% | 8574.9 | +92,156 | +1454.1 |
| unknown | 200,388 | 23.55% | 3917.1 | 108,232 | 12.72% | 2462.9 | -92,156 | -1454.1 |

关键点：平滑不改变 `observed`（代码里 `evi[weaker] != 1` 才允许翻转），只把 `unknown` 填成 `inferred`。所以 A 的 observed 比例仍是 34.80%，不是“平滑增加了观测证据”。

## 4. 平滑前后标签转移（B → A）

完整 21×21 表见 `ablation_transition_full.csv`；下面是关键类别的 top 流向（只列最终 B≠A 的面；两轮中翻回原类的面不在表内，但会计入 `smoothed`）。

### 4.1 traffic_utility_pole（B 12,501 → A 12,427；净 -74 面 / +8.8 m²）

| 方向 | 对方类别 | faces | area m² |
|---|---|---:|---:|
| B→A | building_facade_concrete | 1,021 | 21.9 |
| B→A | sidewalk_pavement | 336 | 3.2 |
| B→A | tree_canopy | 319 | 12.5 |
| B→A | asphalt_road | 317 | 7.1 |
| B→A | pedestrian_bridge | 280 | 3.0 |
| A←B | unknown → pole | 2,049 | 56.1 |
| A←B | building → pole | 200 | 5.2 |
| A←B | bare_soil → pole | 169 | 1.3 |
| A←B | bridge → pole | 122 | 1.0 |

pole 的大头在 B 已经存在；平滑把 1,021 面 pole 改成 building，同时把 2,049 面 unknown 填成 pole。净面数 -74，但净面积 +8.8 m²。不能据此说 pole 变好或变坏。

### 4.2 pedestrian_bridge（B 19,782 → A 19,973；净 +191 面 / +11.3 m²）

| 方向 | 对方类别 | faces | area m² |
|---|---|---:|---:|
| B→A | tree_canopy | 1,054 | 22.7 |
| B→A | building_facade_concrete | 957 | 15.3 |
| B→A | asphalt_road | 627 | 8.1 |
| B→A | bare_soil_land | 517 | 9.9 |
| B→A | grass_lawn | 413 | 6.0 |
| A←B | unknown → bridge | 2,202 | 44.0 |
| A←B | asphalt → bridge | 334 | 4.1 |
| A←B | tree → bridge | 313 | 10.2 |
| A←B | pole → bridge | 280 | 3.0 |

bridge 的大头同样在 B 已经存在；平滑净增加 191 面 / 11.3 m²。粉色带不是平滑“造出来”的。

### 4.3 car（B 18,279 → A 20,787；净 +2,508 面 / +19.0 m²）

| 方向 | 对方类别 | faces | area m² |
|---|---|---:|---:|
| B→A | building_facade_concrete | 1,604 | 20.6 |
| B→A | grass_lawn | 572 | 8.6 |
| B→A | asphalt_road | 539 | 7.8 |
| B→A | tree_canopy | 516 | 7.4 |
| A←B | unknown → car | 4,981 | 48.8 |
| A←B | tree → car | 316 | 6.2 |
| A←B | grass → car | 271 | 2.7 |

### 4.4 bare_soil_land（B 60,314 → A 68,263；净 +7,949 面 / +79.1 m²）

| 方向 | 对方类别 | faces | area m² |
|---|---|---:|---:|
| B→A | building_facade_concrete | 2,962 | 38.1 |
| B→A | sidewalk_pavement | 1,398 | 13.4 |
| B→A | grass_lawn | 861 | 10.0 |
| B→A | asphalt_road | 859 | 11.0 |
| A←B | unknown → bare_soil | 9,197 | 83.9 |
| A←B | sidewalk → bare_soil | 1,709 | 17.8 |
| A←B | asphalt → bare_soil | 1,026 | 23.5 |
| A←B | tree → bare_soil | 819 | 11.8 |

bare_soil 的净增加主要来自 unknown（9,197 面 / 83.9 m²），同时有 2,962 面 / 38.1 m² 流向 building。平滑**没有减少** bare_soil 的总量，反而增加了 7,949 面 / 79.1 m²。这与 2D 侧“灰棕屋顶被认成 bare_soil”的疑点方向一致，但本轮不能判断这些新增面在屋顶还是地面，也不能说它变差。

### 4.5 building_facade_concrete（B 268,191 → A 321,737；净 +53,546 面 / +948.9 m²）

| 方向 | 对方类别 | faces | area m² |
|---|---|---:|---:|
| A←B | unknown → building | 39,593 | 717.6 |
| A←B | tree → building | 3,870 | 71.6 |
| A←B | bare_soil → building | 2,962 | 38.1 |
| A←B | sidewalk → building | 1,790 | 31.4 |
| A←B | shrub → building | 1,649 | 24.7 |
| B→A | building → tree | 1,311 | 27.9 |
| B→A | building → asphalt | 781 | 11.9 |

building 是 unknown 的最大汇入（39,593 面 / 717.6 m²，占 unknown→labeled 的 42.96%）。这可能是在填阴影/立面，也可能把建筑扩到地面；仅凭统计不能判断。

### 4.6 unknown（B 200,388 → A 108,232；净 -92,156 面 / -1454.1 m²）

| 方向 | 对方类别 | faces | area m² |
|---|---|---:|---:|
| unknown→A | building_facade_concrete | 39,593 | 717.6 |
| unknown→A | bare_soil_land | 9,197 | 83.9 |
| unknown→A | tree_canopy | 8,112 | 146.9 |
| unknown→A | asphalt_road | 7,470 | 119.9 |
| unknown→A | sidewalk_pavement | 7,065 | 72.7 |
| unknown→A | grass_lawn | 6,115 | 71.4 |
| unknown→A | car | 4,981 | 48.8 |
| unknown→A | shrub_hedge | 2,532 | 42.5 |

## 5. 固定视角 A/B/diff

四个视角均为全网格 raycast，无点云采样；A/B 同视角、同调色板；diff 红=A/B 最终标签不同的面，灰=相同。图例使用正式 `gate3_vote.py` 调色板，未把 tree 改成绿色。

| 视角 | 文件 | 可见面像素 | A≠B 像素 | 可见面变化比例 |
|---|---|---:|---:|---:|
| ① 俯视全局 | `views/top_global_AB_compare.jpg` | 446,110 | 55,789 | 12.5% |
| ② 楼体西端/西北角（黄墙） | `views/nw_wall_AB_compare.jpg` | 334,392 | 36,437 | 10.9% |
| ③ 楼顶/檐口（粉带） | `views/roof_eave_AB_compare.jpg` | 401,408 | 29,217 | 7.3% |
| ④ 地面道路/树冠/车辆 | `views/ground_layer_AB_compare.jpg` | 716,558 | 139,556 | 19.5% |

说明：

- “可见面像素”是该视角下命中的像素数，不是唯一面数；同一面可在多个视角出现。
- ④ 只保留面中心 `z<-100` 的地面层；中心白色是建筑占地被剔除，不是 unknown。
- A/B/diff 三联图与单独 A、B、diff 图都在 `views/`。

## 6. 客观观察

1. **平滑的主效应是填 unknown，不是改 observed。** observed 296,094 面完全不变；unknown 减少 92,156 面，inferred 增加 92,156 面。
2. **平滑不是 pole/bridge 的来源。** B 已经有 12,501 面 pole / 366.9 m² 和 19,782 面 bridge / 579.3 m²；A 的 pole 面数 -74、面积 +8.8 m²；bridge 面数 +191、面积 +11.3 m²。也就是说，粉色带和黄色带在平滑前就存在。
3. **平滑主要把 unknown 填成 building。** building +53,546 面 / +948.9 m²，其中 39,593 面 / 717.6 m² 来自 unknown。它是最大汇入。
4. **bare_soil 增加，不是减少。** +7,949 面 / +79.1 m²，主要来自 unknown（9,197 面 / 83.9 m²）。如果 2D 侧“灰棕屋顶→bare_soil”的疑点成立，平滑不会自动修复它，反而可能扩大它；但本轮没有做 2D→3D 投影，不能把新增面定位到屋顶。
5. **car 增加。** +2,508 面 / +19.0 m²，主要来自 unknown（4,981 面 / 48.8 m²）；同时有 1,604 面 / 20.6 m² 的 car 被改成 building。净增加。
6. **小类净减少。** construction_site_fence -716 面、brick_compound_wall -166、street_lamp -98、metal_fence_railing -78、pole -74。平滑偏向更强的邻居；这可能是去掉孤立误标，也可能是抹掉真实细构件，不能仅凭面数判断。
7. **面积守恒。** 各类面积增量之和约 0（四舍五入误差 <1 m²）；平滑只重新分配面标签，不改变几何。
8. **视角差异。** 地面层视角的可见面变化比例最高（19.5%），楼顶/檐口最低（7.3%）；这与“unknown 主要在地面/植被/建筑交界处被填”一致，但不等于精度变化。

## 7. 本轮不宣称

- 不宣称平滑提升或降低了精度；A/B 只是同一投票的平滑前/后。
- 不宣称 pole/bridge 是平滑造成的；它们在 B 已经存在。
- 不宣称 bare_soil 增加就是“灰棕屋顶误标扩大”；需要 2D→3D 投影或人工逐面核对。
- 不宣称 C 版（小类至少两帧支持）或任何规则回退；本轮只做到 A/B。
- 不重跑 2D 检测/分割；不改词表、阈值、area_cap、法向门控、投票权重、正式调色板。
- 不覆盖现有 `miniA_04_*`；所有 B/对比产物都在 `ablation_no_smooth/`。

## 8. 文件清单

```
ablation_no_smooth/
├─ gate3_vote_nosmooth.py / .diff     B 脚本与唯一差异
├─ miniA_04_mesh_attributes.npz       B 逐面属性（平滑前）
├─ miniA_04_mesh_semantic.ply         B 语义 PLY（平滑前）
├─ miniA_04_mesh_evidence.ply         B 证据 PLY（平滑前）
├─ miniA_04_stats.json / face_stats.csv
├─ run_meta.json / logs/
├─ ablation_class_stats.csv           A vs B 类别表
├─ ablation_evidence_stats.csv        A vs B 证据表
├─ ablation_transition_full.csv       B→A 21×21 转移表
├─ ablation_transition_key.csv        关键类 top 流向
├─ ablation_summary.json              校验/汇总
├─ ablation_compare.py                对比脚本
├─ render_ablation_views.py           固定视角渲染脚本
└─ views/                             4 组 A/B/diff 三联图 + 单图 + view_meta.json
```

## 9. 复现

```bash
# B 重算（只跑 3D 投票，不跑 2D）
export PYTHONPATH="/home/guo/data/南航读博/19.code/3D-Scene-Construct/pipeline"
export GATE_DIR="$PILOT/gate"
export TERRA_DIR="$PILOT/terra"
export SEG_OUT="$PILOT/seg"
export VOTE_OUT="$PILOT/ablation_no_smooth"
export VOTE_REGIONS=miniA
/home/guo/data/rt_venvs/gt_seg/bin/python "$PILOT/ablation_no_smooth/gate3_vote_nosmooth.py"

# 对比表 + 平滑复现校验
/home/guo/data/rt_venvs/gt_seg/bin/python "$PILOT/ablation_no_smooth/ablation_compare.py"

# 固定视角 A/B/diff
/home/guo/data/rt_venvs/gt_seg/bin/python "$PILOT/ablation_no_smooth/render_ablation_views.py"
```
