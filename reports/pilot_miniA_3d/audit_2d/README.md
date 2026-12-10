# mini-A 第 2 步 2D 分割审计（只读）

- 日期：2026-12-10
- 范围：mini-A 5 帧（2813、2042、1734、1331、1408）
- 输入：`pilot_miniA_3d/seg/miniA/seg_{gi}.npz` + 原始 JPG
- 输出：`pilot_miniA_3d/audit_2d/`（本目录）
- 原则：不重跑 GDINO / SAM2 / 3D 投票，不改词表、阈值、area_cap、priority、平滑参数，不覆盖原始数据。

## 0. 结论摘要

- 5 帧共 **7,408** 个 `parent_instance_map` 实例，**7,408** 个最终类别 8-连通域；逐帧核对为 **1:1**，未发现一个实例分裂成多个连通域，也未发现多个实例合并成一个连通域。
- 已确认 **4 组**最终 2D 错标（§4）。
- **3 组**高度疑似/未确认，不能写成已确认错标（§5）。
- 本轮不做 2D→3D 投影，不宣称 3D 黄色面/粉色面的来源；不把跨视角像素数差异认定为同一表面的类别冲突。
- `area_cap` 状态、最终实例的获胜候选来源：**不可追溯**，统一写“不可追溯”，不反推。
- 所有框都是 **最终标签区域框**，不是 GroundingDINO 候选框。

## 1. 输入与产物

### 输入

```
BASE   = /home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem
PILOT  = BASE/pilot_miniA_3d
SEG    = PILOT/seg/miniA/seg_{gi}.npz
VOCAB  = PILOT/gate/gate2/01_scene_vocab.json   (v4.0, sha256 a6d446de…)
PHOTOS = /home/guo/data3/dji_data/溧水/倾斜摄影/小区/<flight>/<filename>
```

每个 NPZ 含：`label_map`、`conf_map`、`parent_class_map`、`parent_instance_map`、`parent_conf_map`。  
已逐帧核对 `label_map == parent_class_map`（5/5）。

### 产物

```
audit_2d/
├─ full/g{gi}_full_compare.jpg   原图 | 语义叠图 + 类别占比 + 图例
├─ full/g{gi}_original.jpg       原图（2048×1365）
├─ full/g{gi}_overlay.jpg        语义叠图（alpha=0.45，unknown 保留原图）
├─ crops/g{gi}_crops.jpg         可疑区域：原图裁剪 | 最终 2D 标签裁剪
├─ crops/g{gi}_{tag}_orig.jpg    单区域原图裁剪
├─ crops/g{gi}_{tag}_label.jpg   单区域标签裁剪（opaque palette）
├─ csv/components_all.csv        5 帧全部实例/连通域（7,408 行）
├─ csv/components_suspect.csv    class 13/15/19 + 大 context 的筛选表（232 行）
├─ csv/meta_rejected.csv         meta 中可追溯的 area_cap 拒绝项（4 行，无框坐标）
├─ csv/instance_component_check.json  实例↔连通域核对
├─ audit_manifest.json           输入/output SHA256 清单
└─ render_audit_2d.py            本次只读渲染脚本
```

## 2. 定义与核对

### 实例 vs 连通域

- `parent_instance_map`：`run_parent_layer()` 在最终 `parent_class_map` 上按类做 8-连通标记后分配的实例 ID。它是 **post-arbitration** 的实例，不是 GDINO 候选。
- 连通域：本报告对 `label_map == class_id` 重新做 8-连通标记得到的 component。`component_index` 是该类别内的 OpenCV 连通域编号，**不是全局顺序号**。
- 本轮逐帧、逐实例核对：每个实例的非零 mask 恰好 1 个 8-连通域；每个类别连通域恰好含 1 个实例 ID。结果：

| frame | instances | components | instance→多连通域 | component→多实例 |
|---|---:|---:|---:|---:|
| 2813 | 1,682 | 1,682 | 0 | 0 |
| 2042 | 1,239 | 1,239 | 0 | 0 |
| 1734 | 646 | 646 | 0 | 0 |
| 1331 | 2,536 | 2,536 | 0 | 0 |
| 1408 | 1,305 | 1,305 | 0 | 0 |

因此本轮 **实例表与连通域表是同一分区**；CSV 仍分列 `instance_id`、`component_index`、`n_components_for_instance`、`n_instances_in_component`，不把两个概念混称。若后续帧出现一个实例分裂成多个连通域，应按 component 分行记录；本轮没有出现。

### 框、状态与“不可追溯”

- 图中红框 = **最终标签区域框**：它是最终标签实例/多实例 union 的外接 bbox，不是 GDINO 框，也不是 SAM2 候选框。
- `area_cap_status = 不可追溯`：最终实例是通过了 area_cap、还是由某个未记录的候选产生，现有 `_meta.json` 没有把最终实例与候选的 area_cap 结果关联起来。`vocab_area_cap` 只是词表静态值，不是运行状态。
- `source_status = 不可追溯`：最终实例的获胜候选来源（full / tile / recheck8k）没有落盘。
- `meta_rejected.csv` 是唯一可追溯的 area_cap 拒绝清单：它来自 `seg_{gi}_meta.json` 的 `rejected`，有 class_id/score/frac/cap/source，但**没有框坐标**，所以不能画框。

## 3. 5 帧与裁剪

| frame | 原图 / 视角 | 裁剪区域 | 关键数字 |
|---|---|---|---|
| 2813 | `DJI_20260730095112_0167.JPG`，az 356.24°，angle 5.60，dist 84.71 m | `pole_roof_edge`；`cars_parking` | pole 21,929 px，conf 0.497；7 辆车 9,853 px |
| 2042 | `DJI_20260730091759_0045.JPG`，az 92.75°，angle 20.19，dist 171.97 m | `pole_facade`；`pole_curb` | pole 160,139 px，conf 0.351；pole 7,108+2,160 px，conf 0.375 |
| 1734 | `DJI_20260730091246_0736.JPG`，az 89.85°，angle 8.37，dist 123.60 m | `pole_tiny` | pole 647 px，conf 0.343 |
| 1331 | `DJI_20260730090541_0333.JPG`，az 21.51°，angle 17.57，dist 117.63 m | `bridge_lower`；`bridge_upper` | bridge 164,414 px，conf 0.558；bridge 92,710 px，conf 0.518 |
| 1408 | `DJI_20260730090708_0410.JPG`，az 163.82°，angle 12.78，dist 105.69 m | `cars`；`pole_roof_railing` | 3 辆车 3,366 px，conf 0.449；pole 7,622 px，conf 0.360 |

## 4. 已确认的最终 2D 错标

以下 4 组在“原图裁剪 + 最终标签裁剪”上都能直接看出类别与实物不符。**只确认最终 2D 标签错，不确认是 GDINO 框、SAM2 掩码还是优先级合成造成的。**

### 4.1 g2042 / class 15 traffic_utility_pole / instance 1236

- 像素：160,139（占全帧 5.73%）
- bbox：`(560, 0, 879, 671)`，单连通域，`n_components_for_instance=1`
- mean conf：0.351（阈值 0.34，仅高 0.011）
- 证据：原图裁剪显示为高层住宅的连续立面（阳台/窗列/设备平台）；标签裁剪是一大片连续黄色面状区域，不是细杆。最终 2D 标签“pole”错误。
- 补充：从 2042 全帧看，这块立面位于画面左侧建筑；目标长条楼在画面右侧。它是否落在 miniA 网格内、是否贡献 3D 黄色面，未做投影，不能确认。
- 不能说明：是 GDINO 框住了整段立面，还是 SAM2 从某个小框沿立面扩展，或两者兼有。

### 4.2 g2042 / class 15 traffic_utility_pole / instances 1237, 1239

- 像素：7,108 + 2,160（合计 9,268）
- bbox：union `(1168, 621, 1194, 1365)`；两个实例，各自单连通域
- mean conf：0.375
- 证据：原图裁剪显示为停车区/道路之间的连续路缘与铺装边线；标签裁剪是一条极细的连续黄色线，不是杆状物。最终 2D 标签“pole”错误。
- 注意：这是“多实例 union 框”，不是单个实例框；CSV 中 1237、1239 各自一行。

### 4.3 g1331 / class 19 pedestrian_bridge / instance 2515

- 像素：164,414（占全帧 9.5%，area_cap 0.10 以内）
- bbox：`(837, 609, 1902, 816)`，单连通域
- mean conf：0.558
- 证据：原图裁剪显示为建筑横向檐口/立面挑带/雨棚一类的连续水平结构；标签裁剪是贯穿画面的连续粉色条带，没有桥面、栏杆、桥墩或跨街关系。最终 2D 标签“pedestrian_bridge”错误。
- 不能说明：是检测框太宽、SAM2 沿檐口扩展，还是 priority 覆盖；原始候选未保存。

### 4.4 g1331 / class 19 pedestrian_bridge / instance 2472

- 像素：92,710
- bbox：`(1218, 299, 2048, 613)`，单连通域
- mean conf：0.518
- 证据：原图裁剪显示为斜向道路/停车带 + 下方建筑横向檐口；标签裁剪的粉色主体沿道路/停车带分布，并在底边有一段横向粉色块。没有任何可辨认的人行天桥结构。最终 2D 标签“pedestrian_bridge”错误。
- 真实类别：**未定**（道路/停车边线、建筑檐口，或两者混合），因此只确认“不是天桥”，不指定正确类。

## 5. 高度疑似 / 未确认（不列入已确认错标）

### 5.1 g2813 / class 15 / instance 1621

- 像素：21,929；bbox `(1733, 619, 1900, 1365)`；conf 0.497
- 现象：黄色条带沿屋面接缝/屋面附属设施延伸；标签裁剪为细长竖线，顶部有弯折和一个空心矩形，像杆顶/灯头，也像屋面管线/支架。
- 判断：**高度疑似错标，但未确认**。它既不是 2042 那种大片立面，也不是 1734 那种清晰的独立杆；仅凭 2D 裁剪无法排除“贴附在屋面的长条设施”。不写成“已确认”的 pole 错标。

### 5.2 g1408 / class 15 / instance 1301

- 像素：7,622；bbox `(182, 787, 210, 1262)`；conf 0.360
- 现象：极细竖向黄色条；原图裁剪可解释为屋面栏杆/女儿墙边缘，也可解释为一根贴着屋面的细杆。
- 判断：**未确认**。不列入已确认错标。

### 5.3 g1734 / class 15 / instance 611

- 像素：647；bbox `(1345, 934, 1369, 972)`；conf 0.343
- 现象：红框精确框住一根细杆 + 底部斜撑/支架，立在地面上；标签裁剪的黄色像素落在杆和支架上。
- 判断：**不能列为错标**，可能是真实杆状物/临时设备。该帧与 2042 的 169,484 px 差异只能说明两帧的最终 2D 标注量不同；**不能认定为同一表面的类别冲突**（未做投影）。

## 6. 正对照

- g2813 / class 13 / instances 1605–1611：7 辆真实车辆，9,853 px；标签裁剪蓝色块落在车辆上，类别正确。
- g1408 / class 13 / instances 1297–1299：3 辆真实车辆，3,366 px；标签裁剪蓝色块落在车辆上，类别正确。

这两组用于说明：同一套调色板和渲染流程下，小目标车辆可以正确落位；上面的 pole/bridge 错标不是“渲染颜色错”，而是最终 2D 类别错。

## 7. 本轮不宣称

- **不宣称跨视角冲突**：2042（169,484 px）与 1734（647 px）的 class 15 像素量差异，只能说明两帧的最终 2D 标注量不同；是否同一表面、是否同一物体，未做投影核对，不能认定为“同一表面的类别冲突”。
- **不宣称 3D 黄墙/粉桥来源**：本轮没有把任何 2D 像素投到 mesh 面，也没有重跑投票。3D 侧的 inferred/smoothed 统计只作背景，不用来解释 2D 标签碎片。
- **不宣称根因阶段**：原始 GDINO 框、逐候选 score、SAM2 候选掩码未保存；无法区分“检测框错”“SAM2 掩码越界”“priority 合成覆盖”。
- **不用点云预览采样解释完整语义网格的标签碎片**：本报告只讨论最终 2D label_map，不把 3D 预览的下采样当作标签碎片的解释。
- **不把 0 面当不存在**：L2 未运行，glass/balcony/rooftop 的 0 是范围事实，不是检测结果。
- **空间一致性线索（未验证）**：3D class 15 面集中在目标楼西北角；5 帧中 2813 是空间上最吻合的候选（北侧、目标楼西端/屋面边缘、21,929 px），2042 的大块 pole 在画面左侧相邻楼上，1408 在南侧。该线索只用于下一轮投影核对的排序，不作为本轮结论。

## 8. CSV 字段说明

`components_all.csv` / `components_suspect.csv`：

- `frame_id` / `filename`：帧编号与原始文件名
- `class_id` / `class_name`：最终类别
- `instance_id`：`parent_instance_map` 的实例 ID；多实例 component 写 `MULTI`
- `component_index`：该类别内 OpenCV 8-连通域编号（不是全局顺序号）
- `n_components_for_instance`：该实例跨多少个连通域（本轮全为 1）
- `n_instances_in_component`：该连通域含多少个实例 ID（本轮全为 1）
- `bbox_x0/y0/x1/y1`：最终标签连通域 bbox（2048×1365 坐标）
- `pixels` / `frame_fraction`：像素数与占全帧比例
- `mean_conf/min_conf/max_conf`：`conf_map`（逐像素获胜候选 score）的统计
- `vocab_area_cap` / `vocab_area_range_m2`：词表静态值，**不是运行状态**
- `area_cap_status`：`不可追溯`
- `source_status`：`不可追溯`
- `note`：post-arbitration component；bbox 是最终标签区域框，不是 GDINO 框

`meta_rejected.csv`：来自 `_meta.json` 的 `rejected`，是唯一可追溯的 area_cap 拒绝项；有 class_id/score/frac/cap/source，**无框坐标**。

## 9. 复现

```bash
/home/guo/data/rt_venvs/gt_seg/bin/python \
  /home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d/audit_2d/render_audit_2d.py
```

只读取 NPZ + 原图；不加载 GDINO/SAM2；不写回 `seg/`、`pilot_miniA_3d/` 的原始产物。  
`--tables-only` 只重算 CSV/manifest，不重渲染图片。

## 10. 清单

- 5 帧 × 3 张全帧图（compare/original/overlay）= 15
- 5 张裁剪审核板 + 9 组单独 orig/label = 23
- 4 个 CSV + 1 个核对 JSON + 1 个 manifest + 本 README + 渲染脚本
- 总计 44 个文件（以 `audit_manifest.json` 为准）
