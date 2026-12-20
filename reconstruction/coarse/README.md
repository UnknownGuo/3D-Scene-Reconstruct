# 从已配准的上游成果装配整区模型

[run.py](run.py) 对应第一版整区流程。它从已绑定的网格、点云、地形与相机出发，按对象构建可编辑场景。需要处理一批原始航片时，请用[室外测区入口](../README.md)。这里保留 A 区后续几何与浏览算法作为分阶段复现代码。

## 第一版输入与复开

在本目录使用 Python 3.12、[固定版本依赖](requirements.txt)、支持 C++17 的 g++ 和 Blender。整区文件用 Blender 5.0.1 验证。使用 `RECON_BLENDER` 指定该二进制文件的绝对路径。生成图版需要可用的中文字库，可用 `SCENE_FONT` 指定字体。

复制 [area_A.example.json](configs/area_A.example.json) 生成本地 `configs/area_A.json`。第一版按配置文件所在目录解析相对路径。请保持上游输入之间的清单、坐标系与面序号一致。示例仅描述输入位置。真实数据不在仓库内。

| 字段 | 依赖 |
| --- | --- |
| `root` | 包含 `bound/` 下网格及清单、`terrain/survey.*`、`product/` 下逐面分类和清单、`semantic/verified_seg/` 下分割及逐帧校验记录 |
| `cloud`、`coverage` | 带同名 JSON 的训练点云、覆盖栅格和统计摘要 |
| `csv`、`split`、`dense` | 训练清单、分组表、与之绑定的 `train_workspace.json` |
| `cameras`、`photos` | 可供 pycolmap 读取的注册模型、本地训练影像目录 |
| `library` | 米制车辆库，包含 `library.json` 及该文件声明的模板。可指向备齐资产的 `reconstruction/pipeline/assets/vehicles/` |
| `id`、`tile_m`、`class_names` | 场景标识、米制分块大小及与面标签对应的类别顺序 |

详见 [prepare.py](src/prepare.py) 的输入核对与 [fixture.py](tests/fixture.py) 的合成数据构造。以下命令从 `reconstruction/coarse/` 运行，`--dest` 必须是新的目录。

```bash
source ../.venv/bin/activate
export SCENE_CONFIG="$PWD/configs/area_A.json"
bash bin/test.sh
python run.py --config "$SCENE_CONFIG" --dest runs/sample01
python run.py --config "$SCENE_CONFIG" --dest runs/sample01 --verify-only
```

`bin/test.sh` 需要真实模板库。两套端到端用例分别覆盖空场景和含跨块建筑、车辆及树木的场景。完整装配输出为 `runs/sample01/products/<id>/scene.blend`，运行和复开记录留在本批目录。复开时保留工作目录、配置和原文件，不要手工修改摘要。

## 后续版本的适用范围

- [v2/src](v2/src/) 包含车辆融合、车体姿态、楼体分层、树冠、道路和水岸模块。[clockwork.py](v2/src/clockwork.py) 在导入时检查 `work/A/evidence.json`、`work/A/train.json`、训练分组和分割索引。验证命令为 `source v2/env.sh` 后运行 `python -m unittest discover -v -s v2/tests`。需要原批次绑定的本地配置，建议使用绝对路径。第一版独立运行生成的目录需与后续批次的工作目录和摘要对应。
- [v3/src](v3/src/) 使用第二版的训练几何、第一版近地采样和相机深度。`source v3/env.sh` 会切换到 `v3/`。`python -c 'from pilot3 import controls; controls()'` 检查平面、阶跃和屏障。浏览版还有单独的 [打包](v3/src/packbrowse.py) 与 [复开](v3/src/reopenbrowse.py) 脚本。
- [v3/closure/src](v3/closure/src/) 提供显示层地形补齐、几何检查和导出。保留与实测层的界线。带固定场景名、0.5 米网格、批次计数或历史判定摘要的模块仅用于复现对应试验，迁移后需另做标定。
- `RECON_DENSE` 可指定早期稠密重建目录。可选 GPU 工具另需原分割程序与版本清单、`RECON_SEG_PYTHON`、SAM 2 和相应离线模型。部分树冠处理用到 Open3D 或 manifold3d。这些工具不在第一版单元测试的依赖中。

本次以原有五份文件副本验证导出后的对象、拓扑和可编辑性。V1、V2、V3、浏览版、显示补齐版分别有 1,997、2,101、2,329、2,526、2,822 个 Blender 对象。计数包含地形分块等，不能用作建筑召回率。没有用独立留出照片重新评测。
