# 完整 A 区 · C2D 3D 投票 + Gate 4 Sionna 导出（端到端）

日期：2026-12-11 ｜ 机器：lab（16 核 / 31 GB / RTX 3060 12 GB） ｜ 未触碰 10% 冻结测试集 ｜ 未覆盖 mini-A 产物

## 0. 结论先行

1. **A 区 2D 已全覆盖，没有需要补跑的帧**：`A_02_frames_selected.csv` 的 319 个建模帧，`gate3_seg_v2_A_cap075/A/` 里 319 个 `seg_*.npz` 一一对应（缺 0、多 0）。
2. **5090 不可用**：`lab-5090` 是一台 Windows + WSL2 机器（RTX 5090 32 GB / 62 GB RAM），WSL 里只有 anaconda base 和 tf_gpu，没有 torch / SAM2 / GroundingDINO，项目数据也不在本地盘（只有 `D:\guomingqi` 下的旧 gate0-3 目录）。所以 L1 与投票都在 lab 的 3060 上跑——**实测投票只要 99 s、RSS 5.3 GB**，DECISIONS 里"31 GB 扛不住 15M 面"的担心在 v2 代码上不成立。
3. **C2D 在 A 区跑通**：16,168,872 面 / 8,140,888 顶点 / 367,790 m²，319 帧，H=3 时 99.3 s，平滑翻转 4.18M + 1.38M，post 降级 990,836 面。
4. **Half the mesh is unknown**：observed 18.35%（67,486 m²）/ inferred 30.28%（111,361 m²）/ **unknown 51.37%（188,943 m²）**。mini-A 的 unknown 只有 12.7%，A 区放大 19 倍后暴露的是**覆盖问题**，不是投票 bug（旧的 A 基线跑 unknown 55.13%，同一量级）。
5. **Gate 4 导出并实测加载通过**：9 个材质子网格（含 unknown 两个几何回退子网格、水面自定义 RadioMaterial），`srt.load_scene()` 0.7 s 成功，9 个对象 9 个材质全部正确，单链路 RT 2.1 s 出 4 条路径、PL 78.84 dB。
6. **玻璃 = 0.77 m²（65 面）**：整片 A 区几乎没有玻璃标签——L1 父层从不输出 `building_facade_glass`，这是 2D 范围问题，不是 3D 丢面。

## 1. 输入复用与执行环境

| 项 | 值 |
|---|---|
| 建模帧 | `stage1_sem/gate3/A_02_frames_selected.csv` 319 帧（greedy 69 + backfill 250） |
| 2D seg | `stage1_sem/gate3_seg_v2_A_cap075/A/seg_*.npz` 319 个，键 `label_map/conf_map/score_map` |
| 位姿 | `stage1_sem/gate3/poses_local.json` → `A.frames` 1451 条，K/wh/D 齐全 |
| 网格块 | `gate3/need_blocks.txt` 的 A 组 14 块（约 1.2 GB OBJ 文本） |
| 词表 | `stage1_sem/gate2/01_scene_vocab.json`（20 类，含 `default_em_material`） |

**关于 deduped_boxes**：这批 npz 只存了 `label_map/conf_map/score_map`，没有框；`_meta.json` 也从未生成。**没有重跑 L1**，因为 319/319 帧都已有 npz，重跑 319 帧（3060 上约 20–30 min）只为补元数据不划算，且可能与旧产物产生标签漂移。要补这一项需要单独一轮"重跑 + 逐帧比对"。

## 2. H 阈值扫描（相对局部地面放开 building 的屋顶阈值）

三组同输入、只改 `GATE_HEIGHT_MIN_M`：

| H | building m² | 占比 | unknown m² | 占比 | [0,1.5) | [1.5,3) | [3,6) | [6,20) | [20,∞) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3.0** | **87,757** | **23.86%** | **188,943** | **51.37%** | 226 | 379 | **7,351** | 11,457 | 8,312 |
| 4.5 | 83,843 | 22.80% | 190,791 | 51.88% | 221 | 300 | 3,604 | 11,457 | 8,312 |
| 6.0 | 81,192 | 22.08% | 192,132 | 52.24% | 221 | 300 | 1,067 | 11,437 | 8,312 |

（band 列为 `|nz|>0.5` 的 building 面积 m²。）

- 楼脚地面（0–1.5 m）在三个 H 下都只有 ~220 m²，**门控早就把地面挡住了，H 不再影响这一项**；
- H 真正控制的是 **3–6 m 的矮楼/裙房屋顶**：3→6 时从 7,351 m² 掉到 1,067 m²（少 85%）。
- 因此选 **H = 3.0**：在"楼脚地面"已经安全的前提下，最大化保住 1–3 层屋顶。H=6 会把裙房顶判成 unknown，得不偿失。

## 3. 全 A C2D 投票结果

命令（不覆盖 mini-A，输出到独立目录）：

```bash
PYTHONPATH=$REPO/pipeline \
VOTE_OUT=$S/fullA_c2d/h3 SEG_OUT=$S/gate3_seg_v2_A_cap075 VOTE_REGIONS=A \
GATE_HEIGHT_CLASSES=building_facade_concrete GATE_HEIGHT_MIN_M=3 \
MIN_CLASS_FRAMES=2 MIN_FRAMES_MODE=post \
python vote_variant.py
```

| 指标 | 值 |
|---|---|
| 面 / 顶点 / 面积 | 16,168,872 / 8,140,888 / 367,790 m² |
| 用时 / 峰值 RSS | 99.3 s / 5.3 GB |
| 平滑翻转 | 4,183,692 + 1,381,658 |
| post 降级（cv<2 小类） | 990,836 面 |
| observed / inferred / unknown | 18.35% / 30.28% / **51.37%** |

### 类别面积（前 10）

| 类 | 面积 m² | 占比 | observed 占比 |
|---|---:|---:|---:|
| building_facade_concrete | 87,757 | 23.86% | 39.1% |
| tree_canopy | 35,158 | 9.56% | 28.6% |
| asphalt_road | 20,104 | 5.47% | 36.0% |
| grass_lawn | 16,937 | 4.61% | 43.6% |
| construction_site_fence | 8,026 | 2.18% | 90.4% |
| farmland_plot | 3,653 | 0.99% | 12.5% |
| shrub_hedge | 2,978 | 0.81% | 6.0% |
| bare_soil_land | 2,212 | 0.60% | 14.6% |
| balcony_railing_metal | 849 | 0.23% | 0.0% |
| sidewalk_pavement | 476 | 0.13% | 16.0% |

`construction_site_fence` 有 8,026 m² 且 90% 是 observed——A 区外围的施工围挡是真实存在的大面积高置信类别，不是误检放大。

### 高度分层（相对局部地面）

| zrel | 面积 m² | building% | unknown% |
|---|---:|---:|---:|
| 0–1.5 | 66,033 | 4.21% | 40.2% |
| 1.5–3 | 35,889 | 11.27% | 54.7% |
| 3–6 | 60,656 | 26.92% | 55.8% |
| 6–10 | 69,121 | 30.31% | 49.5% |
| 10–20 | 45,152 | 37.30% | 44.8% |
| 20–50 | 57,548 | 35.01% | 51.3% |
| >50 | 33,302 | 20.01% | 75.0% |

## 4. Gate 4 导出与核对表

规则与 mini-A 完全一致（observed/inferred 均按**面积**计）：观测/推断面按 `default_em_material` 切 6 类 ITU 材质；unknown 拆两个独立回退子网格（`|nz|<0.5` 或 `z≥local_ground+2.5` → wall_or_high；其余 → low_flat）；水面用自定义 `radio-material`（ε=78, σ=1.0）占位。

| 子网格 | 材质 | 面数 | 面积 m² | 占比 | observed% | inferred% | unknown% |
|---|---|---:|---:|---:|---:|---:|---:|
| itu_concrete | concrete | 4,968,046 | 108,573.28 | 29.52% | 38.36% | 61.64% | 0 |
| itu_glass | glass | 65 | 0.77 | 0.0002% | 0% | 100% | 0 |
| itu_metal | metal | 274,827 | 9,252.63 | 2.52% | 80.67% | 19.33% | 0 |
| itu_wood | wood | 1,495,461 | 38,135.91 | 10.37% | 26.80% | 73.20% | 0 |
| itu_medium_dry_ground | medium_dry_ground | 915,243 | 16,936.81 | 4.61% | 43.56% | 56.44% | 0 |
| itu_very_dry_ground | very_dry_ground | 286,068 | 5,864.44 | 1.59% | 13.30% | 86.70% | 0 |
| itu_water | custom (ε=78, σ=1.0) | 4,173 | 83.03 | 0.023% | 0% | 100% | 0 |
| unknown_wall_or_high | (默认 concrete) | 7,022,555 | 159,411.25 | 43.34% | 0% | 0% | 100% |
| **unknown_low_flat** | (默认 medium_dry) | 1,202,434 | 29,532.14 | 8.03% | 0% | 0% | 100% |
| 合计 | | 16,168,872 | 367,790.26 | 100% | | | |

水面 4,173 面全部是 inferred（孔洞填补/平滑写入），没有一帧直接观测到水面——引用这条时要注明。

unknown 分流明细：

| band | 面数 | 面积 m² | 子网格 |
|---|---:|---:|---|
| 竖直/斜（abs(nz)<0.5） | 4,203,414 | 108,497.02 | unknown_wall_or_high |
| 高处（z>=ground+2.5） | 2,819,141 | 50,914.24 | unknown_wall_or_high |
| 低处平（abs(nz)>=0.8） | 889,282 | 24,642.54 | unknown_low_flat |
| 低处 0.5–0.8 中间带 | 313,152 | 4,889.60 | unknown_low_flat |
| 合计 | 8,224,989 | 188,943.39 | |

## 5. Sionna 2.2.0 加载实测

```
load_scene OK in 0.7s
objects: 9   materials: 9 (7 ITU + unknown×2 + water)
  itu_concrete  eps=5.24   sigma=0.123087
  itu_metal     eps=1      sigma=1e7
  itu_wood      eps=1.99   sigma=0.018
  itu_glass     eps=6.31   sigma=0.0193
  it_medium_dry eps=13.23  sigma=0.2697
  itu_very_dry  eps=3      sigma=0.00352
  water_placeholder eps=78 sigma=1.0  (RadioMaterial)
bbox [117.3,-261.6,-115.7] .. [387.8,238.7,-23.0]
rss 1.09 GB
solve 1 link (Tx 210,-4,-45.31 → Rx 195,-6.5,-108.73, 3.2 GHz, depth 2):
  2.1 s, 4 paths, PL 78.84 dB
```

**坑（已修）**：Sionna 的 scene loader 把 id 以 `mat-itu_` 开头的 BSDF 直接改写成 `itu-radio-material`（type = id 后缀）。水面材质原名 `mat-itu_water_placeholder` 因此被解析成非法 ITU 类型 `water_placeholder`。改名为 `mat-water_placeholder` 后正常，得到 `RadioMaterial(ε=78, σ=1.0)`。

## 6. 预览

`preview_fullA.png`（1900×1425，1.3 MB）：左上俯视、右上西南斜视、左下 unknown 高亮（红=51.4%）、右下类别面积条形图 + 20 类图例。

## 7. 风险与下一步

1. **unknown 51.4% 是 A 区最大的不确定性**。Sionna 里这 18.9 万 m² 全靠几何回退（43.3% 当混凝土、8.0% 当干地面）。mini-A 上已量化过：LoS 段几乎无感，楼后阴影区可到 ±2.3 dB / ±25 ns；A 区阴影面积更大，这个量级只会更显著。
2. **玻璃 0.77 m²**：与 mini-A 一样，L1 父层不产 `building_facade_glass`。要在 Sionna 里体现幕墙，必须先补 L2 或换 2D 模型，不能在 3D 端"补"。
3. **observed 只占 18.35%**：A 区 19 倍于 mini-A 后，单帧覆盖摊薄。若要在 A 区做定量结论，建议先按"voxel 覆盖 ≥5 视角"裁剪出高置信子区，再做统计。
4. **A 与 mini-A 的帧几乎不重叠**（27 帧里只有 4 帧在 A 的 319 帧中）。两套结果的差异不能直接归因于规则，还叠了帧选择差异——引用时要说明。
5. 下一步可选：(a) 用 A 区场景跑 3 频 × 3 组 unknown 的 RT 敏感性；(b) 补 L2 玻璃；(c) 裁剪高置信子区做统计。

## 8. 产物

lab `stage1_sem/fullA_c2d/{h3,h45,h6}/`：`A_04_mesh_attributes.npz`、`A_04_mesh_semantic.ply`、`A_04_mesh_evidence.ply`、`A_04_stats.json`
lab `stage1_sem/fullA_gate4/`：`fullA_C2D_scene.xml`、`meshes/*.ply`（9 个，339 MB）、`export_manifest.csv`、`unknown_split.csv`、`class_to_submesh.csv`、`manifest.json`、`summary_stats.json`、`preview_fullA.png`
脚本：`scripts/fullA_export.py`、`scripts/compare_h.py`、`scripts/fullA_stats.py`、`scripts/render_fullA.py`、`scripts/fullA_loadtest.py`
