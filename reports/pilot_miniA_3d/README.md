# mini-A L1 + 3D 网格投票预览

- **日期**：2026-12-09
- **区域**：A 区局部，世界坐标 bbox **`[172.3, -10.1, 248.3, 42.9]`**，z `[-125, -20]`
- **范围**：1 栋完整长条住宅楼 + 周边小区道路/铺装/草坪；27 张视锥覆盖照片（20–40 内，8 个方位 bin）
- **流程**：L1 父层整图 SAM2 补丁 → 2D 父层分割（**不跑 L2**）→ Terra Mesh 按 bbox 裁剪 → `gate3_vote.py` 多视角投票 + 法向门控 + 保边平滑

## 直接打开

- `miniA_04_mesh_semantic.ply`：带语义面色的 3D 网格，建议用 CloudCompare / MeshLab / Blender 打开
- `miniA_04_mesh_evidence.ply`：证据色（绿=observed，黄=inferred，灰=unknown）
- `miniA_04_mesh_attributes.npz`：逐面 `label_id/confidence/visible_view_count/class_view_count/evidence_type/smoothed/weight_best`
- `miniA_04_class_stats.csv`：类别面数、面占比、面积、面积占比
- `miniA_04_face_stats.csv`：gate3_vote 原生类别面数/面积/置信度/视角统计
- `miniA_04_stats.json`：投票统计、法向拒绝、平滑翻转、证据比例
- `mesh_crop_meta.json`：mesh 裁剪来源块与 bbox
- `miniA_frames.csv` / `miniA_selection.json`：27 张照片筛选记录
- `previews/`：5 张 3D 预览（俯视 + 四个斜视）
- `miniA_legend.jpg`：类别颜色/面数/面占比图例

## 关键数字

| 项 | 值 |
| :--- | :--- |
| 网格 | 850,876 面 / 429,799 顶点 / 30 MB OBJ |
| 照片 | 27 张（8 方位 bin） |
| L1 推理 | 1,131.9 s，峰值 6,132 MiB |
| 投票 | 15.4 s，850,876 面 |
| 证据 | observed 34.8%，inferred 52.5%，unknown 12.72% |
| 平滑翻转 | 301,123 面（两轮 207,181 + 93,942） |
| 类别面占比 Top | building_facade_concrete 37.81%、tree_canopy 9.97%、asphalt_road 8.37%、bare_soil_land 8.02%、sidewalk 6.08%、grass_lawn 5.50% |

## 读图注意

- 本轮**只跑 L1 父层**，所以 `building_facade_glass / balcony_railing_metal / rooftop_structures` 均为 **0**；不是这些部件不存在，而是 L2 未启动。
- `unknown` 12.72%，`inferred` 52.5%，observed 只有 34.8%；3D 预览中灰/杂色点较多，说明多视角证据仍不足。
- `pedestrian_bridge 2.35%`、`traffic_utility_pole 1.46%`、`street_lamp 0.12%` 在预览中可能表现为细碎色点；需人工判断是否为误标。
- 预览是**面中心语义点云**（212,719 点，点大小 4），不是最终网格着色器渲染；实际 3D 效果请直接打开 `.ply`。
- 坐标单位：米；坐标系与 Terra/poses_local 一致。

## CloudCompare 审核文件（2026-12-10 补充）

原始 `.ply` 的 RGB 在 face 属性里，CloudCompare 导入时会出现 RGB=None/纯绿。已从原 mesh + 逐面 NPZ **直接导出**（未重跑模型、未覆盖原文件）：

- `cc_audit/miniA_semantic_cc.ply`：850,876 面 / 2,552,628 顶点；每面三个独立顶点，语义 RGB 写在 **element vertex**，带顶点法线；
- `cc_audit/miniA_evidence_cc.ply`：同几何，observed/inferred/unknown 证据色写在顶点；
- `cc_audit/miniA_face_centers_cc.ply`：带 `face_id`/`label_id` 的面中心语义点云（备用）；
- `cc_audit/miniA_cc_legend.jpg` + 两个 legend CSV：类别/证据色图例；
- `cc_audit/cc_audit_report.json`：回读核验；面数/几何/面序不变，语义 RGB 与 NPZ 调色板逐面一致，16 种颜色（证据 3 种），法线已保存。

CloudCompare 打开 `miniA_semantic_cc.ply` 后，在 Vertex 属性中应能看到 `RGB`；若仍显示纯色，检查 `Display > Colors > RGB`。

## 产物边界

- `.ply` / `.npz` **只在 Mac 本地交付目录，未推 GitHub**。
- GitHub 只推代码、单测报告、统计 CSV 和 5 张预览 + 图例。
- 未启动 593 帧、未启动全 A 区、未启动 L2 / 3D 五视图单栋；停在人工查看 3D 效果。

## 后续审计（2026-12-10）

- `audit_2d/`：5 帧（2813 / 2042 / 1734 / 1331 / 1408）2D 分割审计。含原图 vs 语义叠图、可疑区域原图/标签裁剪、`parent_instance_map` 实例与 8-连通域核对、`components_*.csv`。所有框为“最终标签区域框”，不是 GDINO 框；`area_cap` 状态对最终实例写“不可追溯”。
- `ablation_no_smooth/`：A（含末尾 2 轮邻接平滑）vs B（不平滑）3D 消融。B 为同一 mesh / 27 帧 / 位姿 / 可见性 / 法向门控 / 投票权重，仅关闭两轮平滑；含 B 脚本 diff、类别/证据/转移表、4 个固定视角 A|B|diff。B + 同一两轮平滑逐面复现 A（label/evidence/conf/smoothed/class_view 0 mismatch）。
- 这两个目录只放报告、表格、脚本和审核图；B 的 `.ply` / `.npz` 与原始数据不入库，可按 `ablation_no_smooth/README.md` 复现。
