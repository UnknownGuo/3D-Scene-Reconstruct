# Sionna RT 对 unknown / 缺失材质的处理（源码 + 实测）

- 环境：`/home/guo/data/rt_venvs/sionna_rt22`，`sionna-rt 2.2.0`，Mitsuba 3 CUDA
- 结论先说：**Sionna 没有“材质回退”。形状没有合法 radio material 时，加载场景直接报错。**
  “unknown 怎么处理”因此是导出端必须显式决定的事，不是 Sionna 会替你补的。

## 1. 源码证据（site-packages/sionna/rt/scene.py）

`Scene._load_scene_objects()`（1030–1106 行）：

```python
bsdf = s.bsdf()
if bsdf is None:
    raise ValueError(f'Found shape "{s.id()}" without an associated radio material ...')
if not isinstance(bsdf, sionna.rt.RadioMaterialBase):
    raise ValueError(f'Found shape "{s.id()}" with associated material "{bsdf.id()}", '
                     'which is not a radio material. Please use either the naming conventions '
                     'for built-in ITU radio materials (e.g., `<bsdf ... id="mat-itu_concrete"`) '
                     'or directly use a radio material plugin ...')
```

`_add_scene_object()` 还有一道：`if not scene_object.radio_material: raise ValueError(...)`。

`scene_utils.process_xml()` 只做一件事：把 `id` 以 `mat-itu_` / `itu_` 开头的 bsdf 改写成
`itu-radio-material` 插件；**其它名字原样保留**，随后在 `_load_scene_objects` 里因“不是 radio material”而报错。
也就是说，只有“符合命名约定”或“显式插件”两条路，没有第三条默认路。

## 2. 实测（7 个最小场景，`load_scene_from_string`）

| # | 形状的 bsdf | 结果 |
|---|---|---|
| 1 | 完全没有 `<bsdf>` | ❌ `ValueError: Found shape "plane" with associated material ""` |
| 2 | `<bsdf type="diffuse" id="mat-unknown"/>` | ❌ `ValueError ... material "mat-unknown", which is not a radio material` |
| 3 | `<bsdf type="diffuse" id="unknown"/>` | ❌ 同上（没有 `mat-` 前缀也不认） |
| 4 | `<bsdf type="diffuse" id="mat-itu_concrete"/>` | ✅ 加载成功，`scene.radio_materials = ["itu_concrete"]`，对象 → `itu_concrete` |
| 5 | `<bsdf type="diffuse" id="mat-itu_concret"/>`（拼错） | ❌ `RuntimeError: failed to instantiate bsdf plugin "itu-radio-material"`（不是静默降级） |
| 6 | `<bsdf type="itu-radio-material" ... type=vacuum>` | ❌ 插件实例化失败（vacuum 不可当“无材质”用） |
| 7 | `<bsdf type="absorber-radio-material"/>` | ✅ 可加载（完全吸收材质） |

脚本：`scripts/probe_sionna.py`、`scripts/probe_sionna2.py`；输出 `/tmp/sionna_material_probe.json`。

## 3. 材质是“按形状”而不是“按三角面”

- 每个 `SceneObject`（Mitsuba shape）只带**一个** radio material；`load_scene(..., merge_shapes=True)`
  是默认值，会把**同材质**的形状合并（加速求交）。
- 因此“逐面语义标签 → EM 材质”必须落成：**按材质把网格切成 K 个子网格，每个子网格一个
  `mat-itu_<type>`**。没有“同一 mesh 里逐三角面不同材质”的入口（除非自己写插件/多 shape）。

对本项目的影响：`miniA_04_mesh_attributes.npz` 的 per-face `label_id` 不能直接喂给 Sionna；
Gate 4 需要先做 per-material 分组导出（7 组 + unknown 组 = 8 个 shape）。

## 4. 词表里的 `itu_water` 在 Sionna 2.2.0 里不存在

`from sionna.rt.radio_materials.itu import ITU_MATERIALS_PROPERTIES` 的 19 个类型：

```
asphalt_concrete, brick, carpet_tile, ceiling_board, chipboard, clear_acrylic,
concrete, floorboard, glass, marble, medium_dry_ground, metal, plasterboard,
plywood, vacuum, very_dry_ground, vinyl_tile, wet_ground, wood
```

- `concrete / glass / metal / wood / medium_dry_ground / very_dry_ground` → ✅ 都有
- `water` → ❌ **没有**。`itu_water` 会在导出/加载时失败。
- 可选替代：`wet_ground`（ITU 湿地面，ε≈25、σ≈0.15 量级），或自定义
  `sionna.rt.RadioMaterial(name, relative_permittivity=..., conductivity=...)` 给水体单独参数。

mini-A 里 `water_pond` 面数为 0，本轮不受影响；但全 A 区有水面，必须在 Gate 4 前定掉。

## 5. `unknown` 的五种可选处理（EM 后果不同，不评价精度）

| 方案 | 做法 | EM 后果 |
|---|---|---|
| A. 归入 `itu_concrete` | unknown 面与建筑合并成一个 shape | 最“硬”的默认：反射强、几乎不透射；unknown 以立面为主时与真实情况接近 |
| B. 归入 `itu_very_dry_ground` / `medium_dry_ground` | 与土壤/草地合并 | 反射弱、吸收多；unknown 若多是立面，会低估建筑反射 |
| C. 单独 `RadioMaterial`（自定义 ε/σ） | 导出 `mat-unknown` 插件 | 可控，但需要一个“未知材质”的物理假设 |
| D. `absorber-radio-material` | 完全吸收、投射硬阴影 | unknown 12–19% 面积会变成“黑体”，遮挡严重，通常不可接受 |
| E. 直接删除 unknown 三角面 | 不出现在场景里 | 网格破洞，射线穿透/漏射，破坏遮挡关系 |

数据侧（本轮）：unknown 面积按分组（A / C2 / C2D，m²）

| | roof | facade | ground | other | 合计 |
|---|---:|---:|---:|---:|---:|
| A | 77.8 | 1,358.5 | 74.0 | 952.6 | 2,462.9 |
| C2 | 30.1 | 1,356.7 | 74.0 | 843.6 | 2,304.4 |
| C2D | 41.4 | 2,386.1 | 203.0 | 1,094.3 | 3,724.8 |

即 **unknown 的 59%（A）/ 64%（C2D）在立面上**，不是地面。这直接影响 A/B 两种默认的取舍：
立面为主时，A（concrete）与几何更一致；B（干地面）会把立面反射压低。

## 6. 必须由你决定的事（Gate 4 前置）

1. unknown 用 A / B / C / D / E 哪种；若是 C，给 ε、σ 初值。
2. `water_pond` 用 `wet_ground` 还是自定义材质。
3. 导出粒度：按材质切 7–8 个 shape（推荐，也是 Sionna 唯一自然用法）。
