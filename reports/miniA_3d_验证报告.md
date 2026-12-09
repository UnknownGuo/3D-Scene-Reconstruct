# mini-A：L1 整图 SAM2 补丁 + 3D 网格投票端到端验证

- **日期**：2026-12-09
- **基线**：`a02f2c6`（诊断后），主词表 `configs/01_scene_vocab_v4.json` SHA `a6d446de…`，阈值不变
- **范围**：L1 父层 + mini-A 局部 3D 投票；**未跑 L2、未跑全 A、未跑 593 帧**
- **停止点**：3D 预览已生成，等人工查看后决定下一步

## 1. L1 整图 SAM2 补丁

改动：

- `pipeline/adapters/grounding_sam2.py`
  - 新增 `detect_roi()`：只做 GDINO，输出框映射回全图坐标；
  - 新增 `segment_boxes_full()`：一次 `sam.set_image(全图)`，统一分割所有框；
- `pipeline/hierarchy_v4.py` 的 `run_parent_layer()`
  - 保留 full + 2×2 tile GDINO；
  - 8K recheck 改为只检测，框映射回 2048；
  - 所有框先在 2048 上去重，再**每帧只调用一次** `segment_boxes_full(image, boxes)`；
  - 后续 area_cap / 仲裁 / 实例保持原逻辑。

单测：**12/12 PASS**（`tests/test_report.json`）。

### g1673 单帧核验

| 项 | diag3 flat 全图 SAM2 | 补丁后 v4 L1 | 旧 v4 |
| :--- | ---: | ---: | ---: |
| ROI 草地 | 317,848 | **318,166** | 10,363 |
| tile 候选 mask | 382,173 | **381,985** | 57,060 |
| ROI 内 mask | 338,747 | **338,839** | 10,363 |

补丁后与 diag3 全图 SAM2 复现差 **<0.1%**；GPU 峰值 6,116 MiB，48.0 s。证据：
`pilot_v4/l1_fullpatch_g1673/g1673_l1full.json`。

## 2. mini-A 区域与照片

- 世界坐标 bbox：**`[172.3, -10.1, 248.3, 42.9]`**，z `[-125, -20]`
- 内容：1 栋完整长条住宅楼（约 46×23 m）+ 周边小区道路/铺装/草坪；建筑边距 ≥15 m，未切楼
- 照片：**27 张**（20–40 内），覆盖 ≥60%，8 个方位 bin，距离 84–175 m
- 2D：补丁 L1 父层，无 L2；27 帧全部输出到 `pilot_miniA_3d/seg/miniA/`
- L1 运行：**1,131.9 s / 6,132 MiB**

## 3. mini-A 3D 网格与投票

- Terra Mesh 按 bbox 裁剪为单块 `MINIA.obj`：**850,876 面 / 429,799 顶点 / 30 MB**
- `gate3_vote.py`：原配置（畸变校正、水平/竖直法向门控、多视角投票、保边平滑）
- 结果：**15.4 s**，observed **34.8%**，inferred **52.5%**，unknown **12.72%**
- 平滑翻转：**301,123 面**（207,181 + 93,942）
- 法向拒绝票数：building 2,758,406；road 726,379；sidewalk 725,751；bare 681,281；grass 295,179；farmland 218,371
- 破洞候选：**0**

### 类别面数 / 占比（Top）

| 类别 | 面数 | 面占比 | 面积 m² |
| :--- | ---: | ---: | ---: |
| building_facade_concrete | 321,737 | **37.81%** | 8,365.8 |
| tree_canopy | 84,810 | 9.97% | 2,119.6 |
| asphalt_road | 71,208 | 8.37% | 1,433.6 |
| bare_soil_land | 68,263 | 8.02% | 1,094.8 |
| sidewalk_pavement | 51,743 | 6.08% | 685.7 |
| grass_lawn | 46,801 | 5.50% | 806.1 |
| shrub_hedge | 24,256 | 2.85% | 469.9 |
| car | 20,787 | 2.44% | 348.0 |
| pedestrian_bridge | 19,973 | 2.35% | 590.6 |
| farmland_plot | 13,087 | 1.54% | 205.2 |
| traffic_utility_pole | 12,427 | 1.46% | 375.7 |
| unknown | 108,232 | 12.72% | 2,462.9 |

## 4. 产物与预览

独立目录：`stage1_sem/pilot_miniA_3d/`

- `miniA_04_mesh_semantic.ply`（18 MB）
- `miniA_04_mesh_evidence.ply`（18 MB）
- `miniA_04_mesh_attributes.npz`（5.0 MB）
- `miniA_04_face_stats.csv`、`miniA_04_class_stats.csv`、`miniA_04_stats.json`
- `mesh_crop_meta.json`、`miniA_frames.csv`、`miniA_selection.json`、`l1_run_meta.json`
- `previews/`：俯视 + 45/135/225/315° 共 5 张，**51–126 KB**，均 ≤500 KB
- `miniA_legend.jpg`：73 KB

Mac 本地交付：`deliverables/miniA_3d_preview/`（含 `.ply`、`.npz`、预览和图例；**不推 GitHub**）。

## 5. 必须正视的质量问题

- 本轮只做 L1，`building_facade_glass`、`balcony_railing_metal`、`rooftop_structures` 均为 **0**；不能据此判断部件缺失。
- `unknown 12.72%`、`inferred 52.5%`，observed 仅 34.8%；3D 预览中灰/杂色点较多，说明多视角证据不足。
- `pedestrian_bridge 2.35%`、`traffic_utility_pole 1.46%`、`street_lamp 0.12%` 在住宅区偏可疑，需人工判断是否为误标；平滑翻转 301,123 面也偏高。
- 预览为**面中心语义点云**（212,719 点，点大小 4），实际网格面色请直接打开 `.ply`。
- 未做 3D 五视图 L2、未做全 A、未做 593 帧 / 3D 投票全量。

## 6. 停止点

1. 人工在 Mac 打开 `miniA_04_mesh_semantic.ply` / `miniA_04_mesh_evidence.ply`，查看 3D 语义效果；
2. 决定下一步是**单栋 3D 五视图 L2**，还是放大到全 A 区；
3. 在人工拍板前不改阈值/词表，不跑全量。
