# M2 结果页 — 阶段 1 全链路（L1 真实小样，2026-12-14）

> 基线：`audit/t01-r2`；执行机：labwire（3060：分割/投票/分栋/导出）+ sionna_rt22（射线）
> 纲领依据：里程碑 M2 六步；词表 `macro7-v1`（冻结 sha `29bf1c09…`）

## 结论

**阶段 1 六步链路全部打通，M2 交付。** 最终采用增广选帧（近距 340 + 中距环带 95 = **435 train 帧**，test 0 泄漏）：分割 → 3D 投票（observed **68.1%**、unknown **17.0%**）→ 独立大物体拆分（**14 栋建筑 + 115 辆车**）→ macro7 ITU 电磁导出 → **Sionna 三频射线 PASS**（屋顶对屋顶 LoS 28 路径 ×1.35/3.2/4.9 GHz；街面 NLoS 4 路径 ×3 频；**0 未判定材质面**）。

## 六步实绩

| 步骤 | 结果 |
|---|---|
| 1–2 分割 | 435 帧 Grounded-SAM-2 macro7，逐帧 npz/json/done + 摘要绑定（R10 缓存校验） |
| 3–4 投票 | 57–73 s；273,336 面绑定 `face_order_sha1`；observed 68.1% / unknown 17.0%（近距-only 为 61.7%/22.0%，环带增广 +6.4pp/−5.0pp） |
| 5 分栋 | `building_instances.py`（A-30）：16 屋顶核心 → 14 楼 accepted（2 面积门拒绝）+ 115 车（57 尺寸门拒绝）；对象包含局部网格/源面号/最佳视角叠图 |
| 6 Sionna | 9 电磁子网格（water 占位材质 + unknown 双档保守代理）；`A_L1_scene.xml` 加载 8 物体全绑定材质；三频双链路出径 |

## 已知缺口（如实移交 M3）

**L1 样区自身三栋楼的屋顶**在近距视角下被 2D 判为 hard_ground/bare_soil（混凝土屋顶≈铺装/广场），近距帧票数压过环带帧——L1 三栋楼有立面 building 标签但屋顶不达标，未生成独立实例。已做 4 组对照实验（v2 词表追加屋顶短语=全局劣化已回滚；远距掠视=无检测；中距环带=机制确认并已采纳；全量增广=全局最优但救不动 L1 屋顶票数），全档案见 `roof_disease_evidence.json`。西侧 14 栋楼群 + 全部车辆证明链路本身正确。M3 三个候选修法（提示词 A/B、3D 高度门、帧配比权重）已列出待拍板。

另：sionna_rt22 该构建的 ITU 材质不暴露可写 `thickness` 属性，"单层 + 厚度"的厚度设置顺延 M3（日志如实记录 skipped）。

## 产物位置

- 投票/分栋/导出/射线：`labwire:/home/guo/data2/colmap_dense/m2/{seg,vote_aug,instances_aug,sionna_aug}/`
- 肉眼验收：`A_04_mesh_semantic_top.png` / `_oblique.png`（7 类彩色点云）、`instances_aug_overview.png`（一栋一色）、`instance_best_view_sample.jpg`（对象包最佳视角叠图）
- 机器可读：本目录 `aug_*.json/csv` + `v1_*`（增广前基线）
