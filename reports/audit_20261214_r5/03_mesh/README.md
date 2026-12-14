# 03_mesh — 坏网格定位与正式入口复验（R5-A3）

## 结论

三份原始 PLY 均被**未放宽**的 `pipeline/mesh_io.py::load_mesh` 拒绝；原文件保留，未做 NaN 填零、静默删面或截区域。

| 文件 | `load_mesh` | 原始异常 | 位置 |
|---|---|---|---|
| `roof15_2048/meshed-roof15.ply` | **FAIL** `mesh has non-finite vertex coordinates` | 6 个 NaN 顶点，原始面索引中 **60 个唯一关联面** | 相邻有限点 `(2.53, 348.32, -60.35)`，在 id18 内 |
| `roofsouth25_2048/meshed-roofsouth25.ply` | **FAIL** 同上 | 3 个 NaN 顶点，**36 个唯一关联面** | 相邻有限点 `(-52.14, 260.55, -83.65)`，在候选区外 |
| `target_fullA_roi_poisson.ply` | **FAIL** `mesh contains 3 degenerate faces` | 无 NaN；3 个零面积面 + **494 条非流形边** | 493/494 非流形边中点在外扩 5 m 内 |

Codex 审查表中的 20/12 个“关联面”与本轮原始 PLY 解析的 60/36 个唯一面不一致；顶点号（6/3）与邻域位置一致。本轮以**原始顶点/面索引**为准，完整列表在 `roof15_bad_vertices.csv`、`roof15_bad_faces.csv`、`roofsouth25_bad_*.csv`；若 Codex 的统计做了去重/聚合，应在修复说明中给出映射。

## 原始坏点/坏面

### roof15

NaN 顶点号：`400726, 400986, 400999, 401000, 401345, 401346`。每个顶点的原始关联面数为 7/6/5/5/4/4，合计 31 个 incidence，去重后 60 个面（含一个三顶点全 NaN 的面）。局部图 `roof15_bad_region.png` 红点为坏顶点/面邻域。

### roofsouth25

NaN 顶点号：`868438, 868491, 868492`；关联面 6/5/5，去重后 36 个面。邻域 `(-52.14, 260.55, -83.65)` 在候选区外，说明该 NaN 不一定污染目标楼，但仍使整份网格不可读。

### target_fullA_roi_poisson

- 退化面索引：`844881, 1111536, 1643561`，面积均为 0。
- 非流形边：**494**，其中 **493** 条中点位于 5 m 外扩框内，1 条在外；局部图 `target_nonmanifold.png`。
- 这不是 NaN 问题；即使 `allow_degenerate=True` 能跳过退化面，494 条非流形边仍会传播到语义/平滑环节。

## 生成与写读链

- `roof15`/`roofsouth25` 的 Poisson 命令为 `--PoissonMeshing.trim 10`，未显式指定 depth；`target_fullA_roi_poisson` 为 Open3D Poisson depth 10、scale 1.1（本地诊断）。
- `roof15_run.log` 首次运行的 fusion 明确 **0 points**，Poisson 随后 **SIGSEGV**，但脚本仍打印 `EXIT=0`；当前 `meshed-roof15.ply` 是之后另一次成功命令的产物，缺少对应日志/退出码。故障至少跨“融合输入为空 → Poisson 段错误 → 脚本退出码失真”三层，不能仅归因于 Poisson 写出 NaN。
- `roofsouth25_run.log` 末行无条件 `DONE`，不检查 Poisson 产物；需修复。
- 本轮未重新建网；正式修复归 Codex。最小方案应是：保留原文件；从**有限、非空**的融合点云重新局部 Poisson（或对目标网格做局部重建），输出独立文件名；保存旧面号→新面号映射、孔洞面积、边界环、退化面/非流形边/连通分量变化；新文件必须原样通过 `load_mesh`，不得放宽入口。

## 正式入口复验命令

```python
from pipeline.mesh_io import load_mesh
load_mesh(".../meshed-roof15.ply")          # ValueError: non-finite vertex
load_mesh(".../meshed-roofsouth25.ply")     # ValueError: non-finite vertex
load_mesh(".../target_fullA_roi_poisson.ply")  # ValueError: 3 degenerate faces
```

原始文件 SHA-256/大小见 `bad_meshes.json`；坏点/面 CSV 为原始索引，未清理。

## 结论

**A3：FAIL（原始文件仍应拒绝；修复版 NOT_RUN，待 Codex）**。本轮只复现和定位，未修改 `pipeline/mesh_io.py` 或验收阈值。
