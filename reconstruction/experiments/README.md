# 整景重建和单栋精修：实验源码归档

**用途**：复查已有实验、测试与失败条件，不替代 `reconstruction/pipeline`。当前结论和分景表见[开发记录](../../reports/scene-reconstruction/README.md)。这里的源码按产生结果的实验族分开保存，内部的编号表示迭代版本，不是所有编号都通过验收。旧版报告模板是当时的渲染代码，不是最新统计依据。

## 无数据检查

在仓库根目录，用 Python 3.11+、Bash 和带 `node:module.stripTypeScriptTypes` 的 Node.js（例如 24+）运行：

```sh
python3 -B reconstruction/experiments/verify.py
python3 -B reports/scene-reconstruction/test_results.py
```

前者对照 `source.sha256` 核对文件集，解析 Python、Shell、JS、TS（先去类型，不做类型检查）、JSON；C++、CSS 和 HTML 仅核文件及摘要。不执行实验脚本、不安装依赖。请勿在 `pilots` 里生成缓存或输出。后者从逐站及分景表重算汇总，检查参考组、失败数和不同样本分母。两者通过都不是几何或信道验收。

`conftest.py` 限定在本目录内，只阻止 pytest 在常规自动发现时导入 `pilots/` 内的历史脚本。部分脚本导入时就会发起作业；请勿直接对该目录执行 pytest。归档不改动原有 `tests/`，下方方案也不替代任何实景验收。

## 从哪读起

- [LoD2.2 建筑开发](pilots/lod22-buildings-20261226-oK5insXI/)：多视投影、屋面和闭合检查。`replay.sh` 是原始私有复跑入口；`experiments` 保留开发变体，`final/checks` 是附加复查。
- [几何审查](pilots/geometry-audit-20261226-cwGkYpb8/)：`src`、`tests` 和 `upgrade` 包括屋面、拓扑、地理配准与候选筛选。
- [七景粗模与建筑](pilots/product12-20261226-Oc24T5Uq/)：`src` 的对象交换、观测和 RT 导出，`objects`、`terrain`、`buildings` 各自的装配与测试，`revision2` 是水面和交付复核。`tests` 中的材质假设不是实测标签。
- [整景首轮、D5 和 R3](pilots/stage2-fullscene-20261227/)：`integrate.sh`、`round2`、`round3_1227` 相互独立。展示和仿真不可混用；`native11` 为本轮测量主版，`matched9` 为早期对照，`stem13`、收坡和试装均未并入。
- [局部 LoD3](pilots/lod3-20261226-9IRZIujT/)：单栋 `agent`、171 栋批次、180 栋精修和六栋消融。批次分母不同，禁止跨批合并为识别率。

## 第三轮代码索引

从 [R3 目录](pilots/stage2-fullscene-20261227/round3_1227/) 进入。`land/motion.py` 做有界顶点调整，`land/bind7.py` 分开标记地形与表面来源。`vision` 处理投影和冲突；`vision_drivers` 只含判读驱动与测试。`arch`、`green`、`lamp` 做独立候选；`join/roads10.py` 实现照路判断。`join/assemble11.py`、`join/pairmesh11.py`、`join/pack11.py` 组装主版。`checks/physical11.py`、`checks/test_rf_n12.py`、`checks/test_extra12.py` 保留真实碰撞和分材丢失的失败条件。`delivery/make14.py` 核对两组对照与去重交集，`checks/test_review14.py` 防止再次混用分母。

## 复现边界

这是**源码与匿名实测表**，不是开箱即跑的数据包。运行几何实验需要另备获授权的本地输入和冻结中间件，包括相机、深度、掩膜、场景、资产、视觉权重、回执、外部基线与现场配置。实验环境包括 Linux、Python 3.12、NumPy/SciPy、OpenCV、CGAL、Blender 5.2.2 和独立的 Sionna RT 2.2.0 环境。原程序按私有工程内的 `pipeline/pilots/<实验目录>` 和同级上游组织相对路径。不要把这个目录当作生产安装目录，也不要用已有输出目录复跑。

- 公开副本保留相对结构；把七景的 `sample-config/sites.json` 放到独立工作区的 `inputs/sites.json`，把 R3 的 `vision_drivers` 脚本放到相应工作区的 `private`，其余私有输入由操作者提供。未收录带坐标和帧清单的显示配置、凭据、个人代理启动器、外部依赖、重复运行副本及生成的网页。
- 仅使用可信的本地代码树。部分历史几何适配器会加载上游 Python 代码，部分在线判读入口会传输画面，需要相应授权。不要执行来历不明的脚本或载入不可信模型。在线判读、下载、GPU 任务和生成大文件均不属于上面的离线检查。
- 公开副本去掉机器特定路径和代理默认值，个别入口改为读取 `SFM_GATE1`、`PI_EXACT`、`FX_MODELS`、`COLMAP_ENV`；归档版本拒绝覆盖旧装配目录，限定原始导出模式。保留否决断言、测试分母及历史失败。源码摘要只对应公开副本，不能替代私有运行时的生产者摘要。
