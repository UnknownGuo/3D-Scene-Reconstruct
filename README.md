# 3D-Scene-Construct（丽水小区 City V2）

## 当前室外粗模流程

从 [reconstruction/README.md](reconstruction/README.md) 开始，包含航片输入检查、相机与稠密几何、语义投票、地形与水面、建筑和植被装配、可编辑 Blender 导出，以及单栋建筑的本地精修工具。只需粗模时请指定 `--through coarse`。安装、外部资产清单和不依赖实景数据的测试命令见该说明。下方保留早期实验记录。

[全区第二代粗模与建筑自主精修研发方案](docs/building-refinement/README.md)（评审稿）说明方案 D 的实施顺序、六个模块的分工及对照实验与验收方法。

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
