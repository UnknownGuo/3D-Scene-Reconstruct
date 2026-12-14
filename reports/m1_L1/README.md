# M1 结果页 — L1 真实小样几何载体（2026-12-14）

> 基线：`audit/t01-r2` @ `5cbd2d9`；执行机：`lab-5090`（融合/Poisson）+ `labwire`（选区/验收）
> 纲领依据：`docs/项目总目标与务实推进路线图.md` 里程碑 M1；停机线："通过 `load_mesh` + 肉眼核验主体闭合、无整面缺失、无跨空幕布，不抠女儿墙厘米级误差"

## 结论

**M1 交付达成，待肉眼终审放行。** 全流程未重跑 PatchMatch：直接复用 5090 上已核验的 1,451 张 geometric 深度/法线，仅对 L1 选区做了一次干净融合 + 双档 Poisson，总耗时 7 分钟。

## L1 选区（数据驱动，非拍脑袋）

- 东部 3 栋 ~25 m 多层住宅楼群：中心 `(96.2, 188.8)`，bbox `x[37, 155.5] × y[122, 255.5]`，含道路/停车/带状绿化（见 `selection_topview.png`、`M1_result.json`）；照片核验为典型条式多层小区场景。
- 高度检测自动排除 82 m 高层（id18 区域）与 72–84 m 塔楼群；锚点相机位姿与 `target_selected.csv` 已知值逐位一致（`43.3, 388.5, 0.0`）。
- 融合输入 = **仅 train 340 帧**（`L1_fusion_train.txt`）：屋顶 + 四立面（N 68 / S 101 / W 164 / E 7）；**test 0 泄漏**，val 43 帧留出（`L1_holdout_val.txt`）。E 象限 7 帧偏薄为已知事实，立面量化显示东立面仍闭合。

## 融合与建网（5090，COLMAP 3.12.6 CUDA）

| 产物 | 规模 | 说明 |
|---|---|---|
| `fused.ply` | 1,094,825,949 B（**40,549,100 点**，含法线 27 B/点） | `stereo_fusion --input_type geometric`，340 帧，3.16 min，min_num_pixels 3 |
| `meshed-poisson-d10t10.ply` | 138,499 V / 273,342 F | 主候选（高分辨率 + 保守 trim） |
| `meshed-poisson-d9t10.ply` | 32,594 V / 63,852 F | 保守对照 |

工作区：`lab-5090:D:\colmap_fullA\L1_2048\`（含 `build_and_fuse.log`，脚本 `scratch/m1/build_and_fuse.ps1`）；网格副本与验收产物：`labwire:/home/guo/data2/colmap_dense/m1/`。

## 验收（`scratch/m1/m1_validate.py` + `m1_metrics.py`）

| 检查 | 结果 |
|---|---|
| `load_mesh`（严格） | **d9t10 原样 PASS**；d10t10 原始 FAIL（6 退化面）→ `mesh_repair.build_candidate` 显式剔除候选 **PASS**（0 NaN 顶点、剔除 6 面、0 非流形边） |
| 楼体屋顶闭合 | 3/3 楼顶部 5 m 带覆盖率 **100%** |
| 四立面存在性 | 12/12 侧有面；两栋北立面较薄（5.9 / 14.1 m²），留肉眼复核 |
| 幕布 | **0** 张 35 m+ 悬空面、**0** 张 >12 m 拉伸面（最大边 5.56 m） |
| 碎块 | 45 个 <100 面小岛；主体连通块 270,332 面 = **98.9%** |
| 留出叠图 | 6 张 val（N/S/W 各 2，E 象限无 val）见 `overlay_*.jpg` |

肉眼证据：`d10t10_top.png`（顶视）、`d10t10_oblique_SE.png`（斜视）、`overlay_DJI_20260730085111_0486.jpg` / `overlay_DJI_20260730100235_0839.jpg`（val 原图 + 网格投影红点）。

## 未做 / 遗留

- 肉眼终审（纲领停机线的最后一步）由项目负责人执行；若两处薄北立面肉眼不过关，回退动作为把 N 象限 train 帧数提高后重融合（脚本可复现，无需重跑 PatchMatch）。
- `fused.ply` 大文件按红线留计算主机，不进 Git。
- M2 直接输入已就绪：L1 网格（COLMAP 模型系）+ 冻结 train/val 清单 + `MESH_MANIFEST` 机制（Kabsch 变换声明，见 `scratch/r2/make_l0c_mesh.py` 先例）。
