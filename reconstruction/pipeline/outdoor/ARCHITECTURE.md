# LoD1 到 LoD2.2 的代码入口

这里有两条可独立复跑的路径。选入口时先看手中有哪些输入。

| 已有输入 | 运行入口 | 主要结果 |
| --- | --- | --- |
| 带定位的重叠 JPEG 航片 | [run_outdoor.sh](run_outdoor.sh) | 观测、粗模、屋面结构修订、`assembly/Scene.blend` 与浏览页 |
| 地形、建筑底座、其他对象的冻结交换件和坐标变换 | [assemble_release.py](assemble_release.py) 的 `--stage 1` | LoD1 的 `model.blend`、焊接 `rt/` 和两个读取报告 |
| 上一行输入加逐栋审定的替换件与决策台账 | 同一入口的 `--stage 2 --lod22 …` | 逐栋晋级或回退后的 LoD2.2 双端场景 |

航片流水线的 `--through coarse` 包含本地结构修订。`--through refined` 用于原来的单栋流程。两者都不会自动生成对象交换版的 `ready.json` 和 `decisions.json`。整景交付入口复用已经完成的逐栋评审。它不重新估计屋型，也不从文件存在与否推断晋级。归档保留候选生成与历史试验的代码。生产包不从归档加载脚本。

## 修改一处功能时从哪里开始

| 职责 | 代码位置 | 约束 |
| --- | --- | --- |
| 航片、相机与深度 | [ingest.py](ingest.py)、[dense.py](dense.py)、[observation.py](observation.py) | 原始帧、建模帧和已注册帧分开核对 |
| 调度与回执 | [plan.py](scene_pipeline/plan.py)、[contracts.py](scene_pipeline/contracts.py)、[receipts.py](scene_pipeline/receipts.py) | 计划声明命令与产物。依赖签名由调用者提供，执行器校验完整产物集 |
| 粗模装配 | [lod1/](scene_pipeline/lod1/) | 地形规则在 `ground.py`，树车安置在 `placement.py`，可见实体与候选在 `solids.py`，旧 V5 的目录绑定在 `v5.py` |
| 屋面证据与分段 | [roofs/](scene_pipeline/roofs/) | 读取、拟合、分组、轮廓、分段判定各自独立。数字结果与拒绝原因一起传给结构修订 |
| 建筑结构修订 | [buildings/](scene_pipeline/buildings/) | 无改动时引用父批次。发生改动时另建装配目录，复核实测地面、水体、树车冲突和材质重投影 |
| 粗模 Blender 读写 | [delivery/](scene_pipeline/delivery/) | `surface.py` 处理网格与岸线，`writer.py` 写场景，`reader.py`、`checks.py` 独立复开检查 |
| 冻结对象与晋级 | [lod22/](scene_pipeline/lod22/) | `snapshot.py` 绑定输入版本，`decisions.py` 对齐全部建筑，`support.py` 核实地形变更后的支撑复查 |
| 双端交付 | [welded/](scene_pipeline/welded/) | `meshes.py` 统一编译，`compiler.py` 写清单，`release.py` 协调两个原生读取器并核对结果 |

原有脚本名和命令行保留。调整业务逻辑请优先修改对应模块。新增 Python 子模块自动纳入 [版本表](scene_pipeline/revisions.py)。无论是否重建网格，改变代码后使用新批次，避免覆盖旧回执。原有 `receipts/` 与 `timeline/` 的字段、签名方式各自保留。

## 数据交接

1. 航片示例和准备步骤见 [项目说明](../../README.md)。`map/` 的七个输入由 `MAP_INPUTS` 定义。格网按行、列索引，三维场景使用局部 XYZ 米制坐标，Z 向上。材质重投影必须保持地面高程不变。
2. 对象交换件使用 [exchange.py](scene_pipeline/welded/exchange.py) 的编码。顶点和三角面分别为 N×3 与 M×3。每面有材质、证据和分组。地形根目录下的 `SITE/` 包含 `Terrain.npz` 和摘要回执。建筑、其他对象和替换根目录下分别有 `SITE/ready.json` 与对应 ID 的 NPZ，坐标变换单独传入。
3. 第二阶段的 `SITE/decisions.json` 要覆盖底座的整个建筑集合，包含未晋级的对象。替换集必须与获批 ID 一致。缺行、重复、摘要变化和地形版本不符会中止。已拒绝的对象继续使用LoD1 网格和拒绝原因。无建筑时使用完整的空台账。
4. `rt/manifest.json` 保留对象、面范围、来源、原型和晋级信息。闭合实体保留焊接网格，材质标签按面保存。地形另有统一拓扑和分组索引。`model.blend` 直接使用这一版网格，复开时核对浏览、编辑、来源三个视图层。材质参数是工程等效值。

## 用冻结对象装配

以下命令从 `reconstruction/pipeline/outdoor/` 执行。将变量设为本地获授权的输入和可执行文件路径。`TERRAIN`、`BASE`、`OBJECTS`、`LOD22` 指向包含场景子目录的父目录。带车辆模板部件的交换件沿用 `OBJECTS` 的同级 `library/`。

```bash
common=(--site "$SITE" --terrain "$TERRAIN" --base "$BASE" --objects "$OBJECTS"
        --geo-transform "$GEO_JSON" --blender "$BLENDER" --rt-python "$RT_PYTHON")
python assemble_release.py "${common[@]}" --stage 1 --dest "$RUN/lod1"
python assemble_release.py "${common[@]}" --stage 2 --lod22 "$LOD22" --dest "$RUN/lod22"
```

`--rt-python` 指向装有 Sionna RT 2.2 的独立解释器。两次运行使用互不覆盖的目标。只有 `rt_check.json`、`blend_check.json`、几何摘要与加载参数验证一致后才生成最终的 `DEST/SITE/`。失败保留 `DEST/.SITE.assembling/`，查明原因后应换新目录重跑。可选 `--trace-root` 或 `P12_TRACE_ROOT` 在交付目录之外保存按清单摘要索引的私有 `links.json`，其中包含本地路径和原始元数据，禁止随场景公开。

## 离线回归

在已按项目说明准备好依赖的环境中，可分别执行 Python 测试与独立双端检查。

```bash
source runtime.sh
"$V" -B -m unittest discover -v -s .
"$V" -B check_welded.py --blender "$BLENDER" --rt-python "$RT_PYTHON"
```

第二条检查用临时合成数据覆盖 LoD1、LoD2.2 和无建筑三种情况，验证原型、逐栋替换、回退网格、Sionna 加载、Blender 复开、频率切换和对象族移除。它不运行真实航片、七景复验或 PathSolver 路径传播。实际 A6、绕射、净空、墙脚接触及未参与调参场景仍需使用各自的基线独立验收。
