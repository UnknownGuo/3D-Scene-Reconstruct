# 从冻结上游自动生成可编辑粗模和 Sionna RT 场景

已有米制配准、逐帧深度与掩膜、融合点、V5 对象装配和车辆模板时，可在新目录从头重建地表、建筑与车辆。运行过程不读取照片，也不消费开发时的手工选点、局部修补或上次输出。原始航片处理见[室外重建入口](../README.md)。旧版场景需要先核对掩膜语义、点索引、相机坐标和装配字段。

[公开航拍场景复跑报告](../../reports/outdoor-20261225/README.md)提供三处同视角对照图、逐轮净距和逐栋相交记录，并说明另两组数据尚缺的上游条件。

## 安装和离线自检

在本目录下执行。验证环境为 Linux x86-64、CPython 3.12、g++ 13、Blender 5.2.2 LTS。安装 Bash、tmux 和 g++。另装 Blender。加载电磁场景需要系统 LLVM，验证时使用 Sionna RT 2.2.0 的 CPU 后端。请保留 Python 断言。

```bash
python3.12 -m venv ~/.venvs/recon-geometry
~/.venvs/recon-geometry/bin/python -m pip install -r requirements/geometry.txt
python3.12 -m venv ~/.venvs/recon-rt
~/.venvs/recon-rt/bin/python -m pip install -r requirements/sionna.txt
export PY="$HOME/.venvs/recon-geometry/bin/python"
export SIONNA_PY="$HOME/.venvs/recon-rt/bin/python"
export BLENDER="$(command -v blender)"
export UPSTREAM=/absolute/path/to/frozen-input
source ./env.sh
"$PY" tests/test_core.py
./run.sh --help
```

仅建模或仅导出时可略过电磁环境安装。仓库不分发实景数据、输入锁、模型或模板。离线测试使用合成数据，不能代替实景复跑。

## 准备场景并启动

复制 [sites.example.json](examples/sites.example.json) 到私有数据区。为每一处添加独立的 `id`，仅使用英文字母、数字、短横线和下划线。清单中所有文件路径相对于 `UPSTREAM`。运行时只提供哈希锁，不需要列举场地或手工挑选对象。

| 输入 | 约定 |
|---|---|
| `config`、`split` | 米制 `block_rect_xy_m_local = [xmin, xmax, ymin, ymax]`，格距 0.5 m。分组元数据 `photos[]` 以 `rel_path` 标识图像，仅读取 `group=modeling` 的配准记录。可选 `rename` 映射帧名到分组键。 |
| `geometry`、`cloud` | `frames[]` 按 `domain.json` 的 `views` 排列，含 `name, R, t, center, K, shape`。点包含 `xyz, indices`，减去局部偏移后每格点数需与格网完全吻合。 |
| `depth`、`masks` | 每帧分别提供 `<含扩展名帧名>.geometric.bin` 与 `<帧名主干>.npz`，后者含帧名及实例检测记录。 |
| `assembly` | V5 的 `V5.blend`、`inventory.json`、`domain.json`、`land.npz`、`grid.npz`、`plane.npz`、`material_views.npz`、`built.npy`、`evidence.npz`、`water.npz`、`car_masks.json`、`proposal_index.json`。 |
| `templates` | 每种车辆提供带车身、四轮分组和接触点的 `<template>.npz`，SHA-256 必须与清单 `asset` 相同。 |

第一次运行先冻结。后续同一份数据可直接执行最后一条。

```bash
"$PY" tools/freeze.py /private/sites.json "$UPSTREAM" /private/sites.lock.json
./start.sh --lock /private/sites.lock.json
```

`start.sh` 通过 tmux 创建独立空目录，打印日志和产物位置。可用环境变量 `REPLAYS` 指定父目录。前台运行用 `./run.sh --lock /private/sites.lock.json --out /private/new-run`。输出必须为空，放在输入根之外或其 `pilots/` 内。默认并发三个场景，大场景建议 `--jobs 1`。开始与结束时均校验输入和生产源码。仅 `out/COMPLETE.json` 表示整批完成。

- 默认同时交付 `<id>/model.blend` 和 `<id>/rt/scene.xml`。只需编辑模型用 `--mode blender`。电磁模式 `--mode em` 仍会生成并复开原生模型。`--export-only` 跳过 Sionna 加载，保留网格检查。
- 自动处理离群点、断差两侧、局部车位、坡面车轮接地与封闭车体、坡屋顶、临街墙线和墙脚。保留疑似对象的独立图层。对比两次同代码复跑可执行 `"$PY" tests/repro.py /path/run1/out /path/run2/out /private/repro.json`。
- 浏览视图与电磁视图分开。按 `source` 阅读 `observed`、`inferred`、`placeholder` 和 `unknown`。原观测三角面才可标作观测，重建面和对象代理属于推断。对未确定区域保留缺口标注。

## 复用现有室外粗模缓存

[室外流程](../pipeline/outdoor/run_outdoor.sh) 已生成 `assembly/Scene.blend` 时，可选用 [tools/outdoor.py](tools/outdoor.py) 转换这一批任务的数值缓存。先按上文设置环境变量，安装可选的相机解析依赖。在 `UPSTREAM` 下保留原任务目录，选择一个新的私有中转目录。

```bash
"$PY" -m pip install -r requirements/outdoor.txt
"$PY" tests/test_outdoor.py
"$PY" tools/outdoor.py "$UPSTREAM" outdoor/jobs/area_01/run_01 \
  pilots/imported/area_01 --id area_01 --templates assets/vehicles
./start.sh --jobs 1 --lock "$UPSTREAM/pilots/imported/area_01/outdoor.lock.json"
```

- 每个任务需要 `source.json`、`alignment.json`、`dense_plan.json`、`depth.json`、`undistorted.json`、`semantic.json`，以及原有的 `masks/`、`mvs/sparse/`、`mvs/stereo/depth_maps/`、`geometry/extent.json`、`geometry/legacy_masks/votes.npz` 和完整 `assembly/`。只接受米制、0.5 米格距、去畸变后的 PINHOLE 相机。没有缓存时先运行室外流程。
- 分组先于文件读取。已配准帧须全部属于 `role=model`。脚本核对相机、掩膜和几何深度的帧名与摘要，不访问照片，不重新计算相机位姿或深度。上游范围、对象清单、模板选择和原生网格沿用已有结果。
- 按原索引重新投票。投影点与深度相差不超过 0.60 米时，每帧每类别最多计一次。至少两票且唯一领先才能给点赋类。车辆须具备清单中的机位关联，投影中心落入唯一实例，拒绝多车共用同一轮廓。没有匹配的视角不补造掩膜。
- 中转目录的 `provenance.json` 保存来源摘要与计数。`outdoor.lock.json` 可直接复跑。若有多个任务，合并各自 `recipe.json` 的 `scenes` 列表，使用同一个模板目录，再执行上面的 `tools/freeze.py` 和 `start.sh`。输出仍依赖原始数值缓存。请将中转目录、清单、图片和产物留在私有存储。
- 通过转换和网格检查只说明接口可用。请分开查看 `native_qa.json` 中的轮地净距、去占位面后的支撑、墙脚与地表接缝及对象相交记录。建模机位上的检查不能用作独立验收。

## 读取电磁导出

复制整个 `rt/`，保留相对路径。在 Sionna 环境中执行以下代码。

```python
from pathlib import Path
import json
import numpy as np
import mitsuba as mi

mi.set_variant("llvm_ad_mono_polarized")
from sionna.rt import load_scene

base = Path("/path/run/out/area_01/rt").resolve()
meta = json.loads((base / "manifest.json").read_text())
scene = load_scene(str(base / "scene.xml"), merge_shapes=False)
assert set(scene.objects) == {s["name"] for s in meta["objects"].values()}
with np.load(base / "faces.npz") as faces:
    for uid, item in meta["objects"].items():
        name = item["name"]
        if item["role"] == "vehicle":
            parts = faces[name + "_part"]
            assert parts.size == scene.objects[name].mi_mesh.face_count()
            print(uid, item["source"], np.bincount(parts))
```

按 `manifest.json` 中的 `objects[uid]` 找到 `name`、父对象、类别、角色、来源、材料、面属性和检查结果。`xml_id` 含 Mitsuba 前缀，Sionna 使用 `name`。单位为米，Z 向上，局部 XYZ 加上 `offset` 回到配准坐标。不同场景不可直接拼接。车身 `part=0`，1–4 分别对应后左、后右、前左、前右。车身和四轮各自闭合。

屋盖、实墙、敞棚和立柱分别保留。浏览占位、显示裙边和疑似件剔除。只有观测或推断面进入场景。未知采用 `mark_only`，不会自动补实。`gaps.json` 解释 `gaps.npz` 的位标记、覆盖率和开边，`lower_walls.json` 标记低墙证据不足的区段。空白处不能直接判为通视。材质和厚度仅为代理值，需按应用标定。

```bash
"$SIONNA_PY" tools/check_rt.py /path/rt
"$SIONNA_PY" tools/check_rt.py --native /path/run/out/*/rt --report /private/rt-check.json
```

第二条命令需要完整输出，可核对复开后的几何与载入的网格缓冲。检查不调用信道求解器，不证明整景无缝或无线信道精度。
