# LoD1 到 LoD2.2 的代码入口

从航片运行整景流程，或从已有交换件独立复跑交付。各入口共用同一份双端编译器。

| 已有输入 | 运行入口 | 主要结果 |
| --- | --- | --- |
| 带定位的重叠 JPEG 航片 | [run_outdoor.sh](run_outdoor.sh) 的 `--through coarse` | 观测、粗模、屋面结构修订、`assembly/Scene.blend` 与浏览页 |
| 同一航片目录，可复用同版本粗模批次 | 同一入口的 `--through lod22` | LoD1 交换件、逐栋评审与 LoD2.2 双端场景 |
| 地形、建筑底座、其他对象的冻结交换件和坐标变换 | [assemble_release.py](assemble_release.py) 的 `--stage 1` | LoD1 的 `model.blend`、焊接 `rt/` 和两个读取报告 |
| 上一行输入加逐栋审定的替换件与决策台账 | 同一入口的 `--stage 2 --lod22 …` | 逐栋晋级或回退后的 LoD2.2 双端场景 |

## 从原始 JPEG 直接交付

先按[项目说明](../../README.md)准备航片、配准与分割依赖、车辆库和 Blender。以下命令在 `reconstruction/pipeline/outdoor/` 执行。几何环境使用 Python 3.12 和 [requirements-lod22.txt](requirements-lod22.txt)，包含原有粗模依赖、Manifold3D 和含 CGAL 自交检测的 libigl。另备 Sionna RT 2.2.x 独立解释器。目录变量应使用绝对路径。

```bash
source runtime.sh
"$V" -m pip install -r requirements-lod22.txt
bash run_outdoor.sh --id my_site --batch r01 --images "${PHOTOS:?}" \
  --through lod22 --rt-python "${RT_PYTHON:?}" \
  --lod22-work "${RUN:?}/private" --dest "$RUN/delivery"
```

此入口在结构修订后进入整景评审，不运行原来的单栋工具。原命令的默认停止点仍为 `refined`。整景 ID 要以字母或数字开头，只用英文字母、数字和下划线。照片、批次根目录、私有工作目录、交付目录应互不嵌套。工作目录必须是新路径。更换版本或遇到缺少去畸变相机摘要的旧回执时，新建批次从航片重跑。

| 本地路径 | 如何复核 |
| --- | --- |
| `$RUN/private/run_meta.json` | 代码摘要、依赖版本、模式列表与晋级参数 |
| `$RUN/private/lod1/exchange.json` | 结构回执、完整和可见清单、候选对象与三角面分母 |
| `$RUN/private/lod22/my_site/reviews/` | 各栋的固定观测、原网格残差、各模式结果和拒绝原因 |
| `$RUN/private/lod22/my_site/decisions.json` | 全部可见建筑、替换数、拒绝原因计数、联合碰撞与回退后复查 |
| `$RUN/delivery/my_site/` | `model.blend`、焊接 `rt/scene.xml`、加载参数、两份独立读取报告和 `tire_clearance.json` |
| `$RUN/private/complete.json` | 两端校验通过后，关联运行参数、来源、决定和最终文件的摘要 |

原始图像、相机、派生场景、私有台账与本地路径均留在获授权的工作环境。导出失败时可利用私有工作目录中的已完成交换件重试下方的独立装配，不覆盖失败现场。工作目录中的 `lod1/{terrain,base,objects}`、`lod1/geo_transform.json` 和 `lod22` 分别对应独立装配参数。

## 候选如何进入场景

建模帧先核对来源、相机、深度、分割与融合回执。相机中心和点云共同扣除西南角 XY，Z 保持配准高程。相机深度为光轴米制深度，像素中心为半像素。固定每栋的观测、邻楼遮挡和地形三角形对角线之后再提案。评审用建模帧内的固定分组，不能视为独立盲测。

| 算法组 | 进入同一轮比较的模式 |
| --- | --- |
| 主屋型和交叉翼 | `planes` 内部比较平、单坡、双坡、四坡，另有 `compound_hip`、`parallel`、`cylinder`、`cylinder_rim`、`terrace` |
| 既有面重拟合、女儿墙和机房 | `plates`、`refit`、`relief` |
| 分片包络与谷线 | `learn`、`learn_valley`、`compound`、`compound_valley` |
| 局部补面和边缘约束 | `local`、`seat`、`complete`、`carve`、`edge`、`edge_full`、`edge_local`、`preserve_edge`、`preserve_complete`、`preserve_seat` |

上述 23 种模式来自归档的屋面拟合、分片和局部修正算法。生产模块直接使用本次观测和 LoD1 网格，不读取试验目录中的拟合成品。多部件接触合并仅发生在候选副本。原墙脚、下表面和悬挑净空受到保护，不能安全拼接时记录失败。没有启用会重挤整墙的历史回退、按楼号选取的射线补片诊断或 LoD2.3 要素。

候选先核对拓扑、自交、平面、接地、占路占水、相邻体积交叠和自由空间早截。达到证据条件且有改进的方案，先比较截断到 1 米的平均三维残差，再比较可见性变化、面数和模式名。全部楼体同时替换后再次检查碰撞。冲突双方中参与替换的对象都回退。无证据可以保留 LoD1，回执损坏和读取错误则中止。单栋评审通过也必须经过最终双端复开。工程决策记录见 [DECISIONS.md](DECISIONS.md)。

## 修改一处功能时从哪里开始

| 职责 | 代码位置 | 约束 |
| --- | --- | --- |
| 航片、相机与深度 | [ingest.py](ingest.py)、[dense.py](dense.py)、[observation.py](observation.py) | 原始帧、建模帧和已注册帧分开核对 |
| 调度与回执 | [plan.py](scene_pipeline/plan.py)、[contracts.py](scene_pipeline/contracts.py)、[receipts.py](scene_pipeline/receipts.py) | 计划声明命令与产物。依赖签名由调用者提供，执行器校验完整产物集 |
| 粗模装配 | [lod1/](scene_pipeline/lod1/) | 地形规则在 `ground.py`，树车安置在 `placement.py`，可见实体与候选在 `solids.py`，旧 V5 的目录绑定在 `v5.py` |
| 屋面证据与分段 | [roofs/](scene_pipeline/roofs/) | 读取、拟合、分组、轮廓、分段判定各自独立。数字结果与拒绝原因一起传给结构修订 |
| 建筑结构修订 | [buildings/](scene_pipeline/buildings/) | 无改动时引用父批次。发生改动时另建装配目录，复核实测地面、水体、树车冲突和材质重投影 |
| 粗模 Blender 读写 | [delivery/](scene_pipeline/delivery/) | `surface.py` 处理网格与岸线，`writer.py` 写场景，`reader.py`、`checks.py` 独立复开检查 |
| 结构修订到对象交换件 | [bridge/](scene_pipeline/bridge/) | 按复开三角面逐项核对地形、建筑、树车和原型，不修补开口车辆模板 |
| 候选构造 | [candidates/](scene_pipeline/candidates/) | `generate` 对每种模式产出候选或拒绝原因，无晋级权 |
| 观测域与几何评审 | [assessment/](scene_pipeline/assessment/) | `prepare` 固定样本，`evaluate_prepared` 复用相同基准 |
| 整景运行与选择 | [pipeline.py](scene_pipeline/lod22/pipeline.py)、[review.py](scene_pipeline/lod22/review.py) | `observations.py` 转坐标，`policy.py` 判定，`conflicts.py` 复查整景 |
| 冻结对象与晋级 | [lod22/](scene_pipeline/lod22/) | `snapshot.py` 绑定输入版本，`decisions.py` 对齐全部建筑，`support.py` 核实地形变更后的支撑复查 |
| 双端交付 | [welded/](scene_pipeline/welded/) | `meshes.py` 统一编译，`compiler.py` 写清单，`release.py` 协调两个原生读取器并核对结果 |

原有脚本名和命令行保留。调整业务逻辑请优先修改对应模块。新增 Python 子模块自动纳入 [版本表](scene_pipeline/revisions.py)。无论是否重建网格，改变代码后使用新批次，避免覆盖旧回执。原有 `receipts/` 与 `timeline/` 的字段、签名方式各自保留。

## 数据交接

1. 航片示例和准备步骤见 [项目说明](../../README.md)。`map/` 的七个输入由 `MAP_INPUTS` 定义。格网按行、列索引，三维场景使用局部 XYZ 米制坐标，Z 向上。材质重投影必须保持地面高程不变。
2. 对象交换件使用 [exchange.py](scene_pipeline/welded/exchange.py) 的编码。顶点和三角面分别为 N×3 与 M×3。每面有材质、证据和分组。地形根目录下的 `SITE/` 包含 `Terrain.npz` 和摘要回执。建筑、其他对象和替换根目录下分别有 `SITE/ready.json` 与对应 ID 的 NPZ，坐标变换单独传入。
3. 第二阶段的 `SITE/decisions.json` 要覆盖底座的整个建筑集合，包含未晋级的对象。替换集必须与获批 ID 一致。缺行、重复、摘要变化和地形版本不符会中止。已拒绝的对象继续使用LoD1 网格和拒绝原因。无建筑时使用完整的空台账。
4. `rt/manifest.json` 保留对象、面范围、来源、原型和晋级信息。闭合实体保留焊接网格，材质标签按面保存。地形另有统一拓扑和分组索引。`model.blend` 直接使用这一版网格，复开时核对浏览、编辑、来源三个视图层。材质参数是工程等效值。

## 轮胎离地净距

保留 `assembly/qa.json` 中的四点接触误差。常规几何环境下，`diagnostics/health.json` 的 `tire_clearance` 使用 Blender 复开后记录的世界坐标三角面。双端装配另从焊接版 PLY 回读，在交付目录写出 `tire_clearance.json`。报告中的 `manifest_sha256` 对应 `rt/manifest.json`，`result` 按车和轮胎列出结果。两次测量共用 [clearance.py](scene_pipeline/clearance.py)。

每辆可见车辆含四轮，计入复核车辆，排除未交付候选。按实际三角面投影逐片裁剪，保留竖直胎侧，排除水面与竖直岸壁。每轮的 `min_clearance_m` 是重叠区域内轮胎与地面的最小垂向高差，负值表示局部穿地。无重叠时该值为 `null`。核对 `negative` 时始终保留 `expected` 分母，并同时检查 `identified` 和 `fully_covered`。缺少标签或覆盖不完整时标为 `UNVERIFIED`，已观测的负值照计。无车时标为 `N/A`。覆盖完整时，有负值标为 `REVIEW`，否则为 `CLEAR`。此项诊断不移动网格，不替代车辆支撑验收。

`a5_vehicle_contact` 单列 A5 的车辆接地子项。穿地、全覆盖轮胎的最小净距超过 `road.contact_m`，或预设接触点的绝对误差超过该值，均记为 `FAIL`。证据不足且未见已知超差时记为 `UNVERIFIED`，无车记为 `N/A`。前两种情况的 `review_required` 为真，生成的双端文件保留供复核。核对 `rt/manifest.json`、`tire_clearance.json` 和私有 `complete.json` 中的子项结果。`paired_export` 只记录双端出件与回读状态，不能据此判定整景验收。

复核旧的本地交付时可只读调用以下命令。先加载 `runtime.sh`，将 `RT_DIR` 指向含 `manifest.json` 的焊接目录。旧件如无明确车轮标签，不靠材质名猜测部件。

```bash
"$V" -B - "$RT_DIR" <<'PY'
import json, sys
from pathlib import Path
from coreio import load
from scene_pipeline.welded.tires import from_welded
rt = Path(sys.argv[1])
print(json.dumps(from_welded(rt, load(rt / "manifest.json")), indent=2))
PY
```

## 用冻结对象装配

由主线生成的 LoD2.2 决定绑定评审时的对象交换。保留 `BASE` 父目录里的 `exchange.json`。地形、建筑、树车等继承对象的回执或坐标变换发生改变时，重新生成交换件并评审。禁止用另一套障碍物复用旧决定。无交换记录的历史格式仍走原有核验路径。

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
"$V" -B check_welded.py --blender "$BL" --rt-python "$RT_PYTHON"
"$V" -B check_lod22.py --blender "$BL" --rt-python "$RT_PYTHON" --paths
```

`check_welded.py` 从冻结交换件开始。`check_lod22.py` 构造合成 COLMAP 相机、点云、深度和实体，实际写入并复开粗模，再从该检查点用正式 Bash 命令跑晋级、回退和无建筑三组。两端检查还覆盖频率切换和移除整车。`--paths` 额外运行 PathSolver，输出参数、有效路径数、直达、绕射及 0.25 毫米接收点微扰结果。无建筑时不考核建筑绕射。这些合成检查没有运行真实航片空三、稠密立体或模型推理。七景回归、实景 A6 和独立评分需另行验收。
