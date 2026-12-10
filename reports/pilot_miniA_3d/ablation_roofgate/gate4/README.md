# Gate 4 导出清单与核对表（C2D + unknown 几何分流）

- 底图：`ablation_C2_D/miniA_04_mesh_attributes.npz`（sha `81f20918…`）
- 网格：`pilot_miniA_3d/terra/MINIA/MINIA.obj`（sha `aa39faf0…`），850,876 面 / 19,227.51 m²
- 词表：`pilot_miniA_3d/gate/gate2/01_scene_vocab.json`（sha `a6d446de…`）
- 生成：`scripts/gate4_export.py --write`（可重复，输出确定性）
- 场景：`gate4/miniA_C2D_scene.xml` + `gate4/meshes/*.ply`（18 MB）

## 1. 分流规则

**观测/推断面**：按词表 `default_em_material` 直接落到 6 类 ITU 材质。
**unknown**：不混入正式材质网格，按几何拆两个独立子网格（独立材质名，便于进 Sionna 一键切换）：

| 条件 | 子网格 | 默认材质 |
|---|---|---|
| `|nz| < 0.5`（竖直/斜）或 `z >= local_ground + 2.5 m`（高处） | `unknown_wall_or_high` | `itu_type=concrete` |
| 其余低处（`|nz| >= 0.5`，含 0.5–0.8 中间带） | `unknown_low_flat` | `itu_type=medium_dry_ground` |

`local_ground` 与 C2 门控用的是同一个估计（2 m 栅格最小 z → 邻域填充 → 3×3 中值 → 25 m 最小值滤波），
mini-A 上范围 −110.70…−109.59，起伏 1.08 m。
**0.5–0.8 中间带**在规则里没有单列，本清单按“低处”处理（84.69 m²，占 unknown 的 2.3%），已在 `unknown_split.csv` 单独列行。

## 2. 导出核对表（`export_manifest.csv`）

| 子网格 | 材质 id | 面数 | 面积 m² | 面积占比 | observed | inferred |
|---|---|---:|---:|---:|---:|---:|
| itu_concrete | `mat-itu_concrete` | 526,520 | 11,159.42 | 58.04% | 295,857 | 230,663 |
| itu_glass | `mat-itu_glass` | **0** | 0.00 | 0% | 0 | 0 |
| itu_metal | `mat-itu_metal` | 2,419 | 48.79 | 0.25% | 2,386 | 33 |
| itu_wood | `mat-itu_wood` | 99,691 | 2,517.39 | 13.09% | 29,423 | 70,268 |
| itu_medium_dry_ground | `mat-itu_medium_dry_ground` | 34,436 | 721.03 | 3.75% | 10,052 | 24,384 |
| itu_very_dry_ground | `mat-itu_very_dry_ground` | 50,620 | 1,056.11 | 5.49% | 20,861 | 29,759 |
| itu_water | （自定义占位） | **0** | 0.00 | 0% | 0 | 0 |
| unknown_wall_or_high | `mat-unknown_wall_or_high`（type=concrete） | 120,427 | 3,399.44 | 17.68% | 0 | 0 |
| unknown_low_flat | `mat-unknown_low_flat`（type=medium_dry_ground） | 16,763 | 325.32 | 1.69% | 0 | 0 |
| **合计** | | **850,876** | **19,227.51** | 100% | | |

校验：面数与面积逐项相加 = 网格总数（脚本内 assert，见 `manifest.json.totals`）。

unknown 分流明细（`unknown_split.csv`）：

| 分带 | 面数 | 面积 m² |
|---|---:|---:|
| `|nz|<0.5` 竖直/斜 | 83,367 | 2,559.56 |
| `z>=ground+2.5` 高处 | 37,060 | 839.88 |
| 低处 `|nz|>=0.8` 平 | 11,443 | 240.63 |
| 低处 0.5–0.8 中间带 | 5,320 | 84.69 |
| 合计 | 137,190 | 3,724.76 |

## 3. 场景结构与加载（已实测）

`miniA_C2D_scene.xml` 里每个子网格一个 `<shape type="ply" id="sm_<submesh>">`，bsdf 按上表绑定。
加载（sionna-rt 2.2.0，实测 0.1 s）：

```python
import sionna.rt as srt
scene = srt.load_scene(".../gate4/miniA_C2D_scene.xml")
scene.objects        # sm_itu_concrete, sm_itu_metal, ..., sm_unknown_wall_or_high, sm_unknown_low_flat
scene.radio_materials  # itu_concrete, itu_metal, ..., unknown_wall_or_high, unknown_low_flat
```

材质名比对象名少了 `sm_` 前缀，这是刻意的：Sionna 不允许材质名与对象名重名（第一次尝试同名直接 `ValueError`）。

## 4. unknown 一键切换（实测可用）

```python
# 换成 very_dry_ground
m = srt.ITURadioMaterial("unknown_wall_dry", itu_type="very_dry_ground")
scene.add(m)
scene.objects["sm_unknown_wall_or_high"].radio_material = m

# 换成完全吸收（做“这批未知面到底影响几 dB”的对照）
a = srt.AbsorberRadioMaterial("unknown_wall_absorber")
scene.add(a)
scene.objects["sm_unknown_wall_or_high"].radio_material = a
```

注意 `ITURadioMaterial.itu_type` 是只读属性，只能换对象材质、不能原地改类型。

## 5. 必须知道的三件事

1. **玻璃子网格是 0 面**。2D 只跑了 L1 父层，`building_facade_glass` 从未出现；你人工复核时判成窗的那 2 个面也只是标注，不在 C2D 标签里。所以 Sionna 场景里没有玻璃——玻璃幕墙的影响只能靠补 L2 / 换 2D 才能体现。
2. **金属只剩 48.79 m²（0.25%）**。C2D 把 pole/bridge/fence/灯全删了，剩下的是 `car`。如果后面发现真实栏杆/灯杆被误删，需要回看 S3 的逐面判断，而不是在 Gate 4 补。
3. **水面 0 面**，`itu_water` 在 Sionna 2.2.0 里也不存在。清单里保留了 `mat-itu_water_placeholder` 的位置，等全 A 区真有水面时再给自定义 `RadioMaterial`（ε/σ 由你定），现在不套 `wet_ground`。

## 6. 文件

```
gate4/
├─ export_manifest.csv      9 个子网格：材质、面数、面积、证据拆分、来源类
├─ unknown_split.csv        unknown 按几何分带的明细
├─ class_to_submesh.csv     20 类 → 子网格 + 面数/面积
├─ manifest.json            规则、输入 sha、总计、校验
├─ miniA_C2D_scene.xml      Sionna/Mitsuba 场景
└─ meshes/
   ├─ itu_concrete.ply            526,520 面
   ├─ itu_metal.ply                 2,419
   ├─ itu_wood.ply                 99,691
   ├─ itu_medium_dry_ground.ply    34,436
   ├─ itu_very_dry_ground.ply      50,620
   ├─ unknown_wall_or_high.ply    120,427
   └─ unknown_low_flat.ply         16,763
```
