# 3D-Scene-Construct（丽水小区 City V2）

## 当前室外粗模流程

[七景整景开发结果与逐站射频记录](reports/scene-reconstruction/README.md) · [实验源码与离线检查](reconstruction/experiments/README.md)。第三轮为开发对照，尚未通过整体验收。

从 [reconstruction/README.md](reconstruction/README.md) 开始，包含航片输入检查、相机与稠密几何、语义投票、地形与水面、建筑和植被装配、可编辑 Blender 导出，以及单栋建筑的本地精修工具。只需粗模时请指定 `--through coarse`。安装、外部资产清单和不依赖实景数据的测试命令见该说明。下方保留早期实验记录。

已有冻结上游时，使用[自动粗模与 Sionna RT 导出](reconstruction/coarse_auto/README.md)从空目录批量生成可编辑场景、网格与来源标注。

[五组公开航拍数据的粗模复跑结果](reports/outdoor-20261225/README.md)包含三处场景的新旧模型对照、Sionna RT 读回检查、车辆与墙脚明细，以及两组仅完成上游建图的试验记录。

[全区第二代粗模与建筑自主精修研发方案](docs/building-refinement/README.md)（方案 D，4B 修订版）包含六个模块的分工、逐轮几何检查与跨楼续修规则。可从[阶段 0 最小校准任务单](docs/building-refinement/stage-0.md)开始阅读。阶段 0 尚未执行。

按 `v2.md` + `v2补丁.md` 实施的观测驱动 3D 场景重建工程。唯一源码仓库（Mac 严禁存放代码）。

- 阶段大产物目录：`/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/`（`sfm_branch/`、`stage1_sem/`）
- 闸门推进：Gate 0 冒烟与选区 → Gate 1 并行支线 COLMAP+RTK → Gate 2 词表 → Gate 3 分割+ZBuffer+投票 → Gate 4 实例+Sionna
- 硬规则见各 gate 目录脚本头注释与 Mac 侧报告。

## 跨场景通用粗模（2026-12 第二轮，T01–T13 已交付）

同一套程序只换场地配置，在水库、村庄农田、B 区三个不同类型样块上从原始航片生成可编辑轻量 Blender 粗模。

- 源码：`cross_scene/`（entry 冻结校验、T05 稀疏+米制导出、T06 双机稠密编排、T07 语义 v1–v4、正向 3D 投票、T08 水陆语义门槛、T09 地形护栏+回测、T10 对象装配、T11 Blender 构建/验证、T12 留出 PnP 定位、T13 冻结复跑）
- 报告：`reports/跨场景通用粗模/`（进度、两轮外审处置、五项必查终判）
- 网站构建源：`website/roadmap-v1/`（七节点树 + 脱敏图允许清单；线上 https://3d.mingqiguo.com/）
- 关键踩坑账本见 `DECISIONS.md` 跨场景小节（X1–X12）
- 数据与中间件不入库（runs/、fused.ply、freeze 清单含精确位置，仅存实验室主机）
