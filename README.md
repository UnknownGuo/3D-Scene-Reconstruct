# 3D-Scene-Construct（丽水小区 City V2）

按 `v2.md` + `v2补丁.md` 实施的观测驱动 3D 场景重建工程。唯一源码仓库（Mac 严禁存放代码）。

- 阶段大产物目录：`/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/`（`sfm_branch/`、`stage1_sem/`）
- 闸门推进：Gate 0 冒烟与选区 → Gate 1 并行支线 COLMAP+RTK → Gate 2 词表 → Gate 3 分割+ZBuffer+投票 → Gate 4 实例+Sionna
- 硬规则见各 gate 目录脚本头注释与 Mac 侧报告。
