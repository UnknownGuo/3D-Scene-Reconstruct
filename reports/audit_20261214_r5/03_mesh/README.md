# 03_mesh — 坏网格定位、显式剔除候选与正式入口复验（R5-A3）

## 结论

1. **三份原始 PLY 保持原样且继续被未放宽的 `pipeline/mesh_io.py::load_mesh` 拒绝**（未做 NaN 填零、静默删面或截区域）。
2. **修正 268dc60 文字误报**：原交接正文把坏面写成了 `60/36`（同一张坏面按 3 个顶点重复计数），经 `bad_meshes.json`、逐面 CSV、`a3_details.py`、`mesh_repair.py` 与独立脚本 `mapping_check.py` 四重复核，**真实受 NaN 影响的唯一面数为 `20`（roof15）与 `12`（roofsouth25）**，此外另有 `98` 与 `292` 个退化面。
3. **显式面剔除候选已生成并通过未放宽 `load_mesh`**：由 `scratch/r5/mesh_repair.py` 输出独立文件（`*_face_exclusion_candidate.ply` + `*_mapping.npz`），重复运行字节级完全一致，归档于实验室持久目录 `/home/guo/data2/r5_codex_268dc60.0rcUsdkf/candidates/`。候选仅用于诊断/对照，**不宣称原网格通过或已修复几何完整度**。

| 文件 | 原文件 `load_mesh` | 原始异常（修正后） | 候选剔除/保留面 | 候选 `load_mesh` | 位置与风险 |
|---|---|---|---|---|---|
| `roof15_2048/meshed-roof15.ply` | **FAIL** `non-finite vertex` | 6 NaN 顶点、**20** 非有限面、**98** 退化面（共 118） | `1,047,558 → 1,047,440` | **PASS** | 邻域 `(2.53, 348.32, -60.35)` 在 id18 内；新增 180 边界边 / 37 闭合环 / 投影孔洞面积 `0.0891 m²`；非流形边 0 |
| `roofsouth25_2048/meshed-roofsouth25.ply` | **FAIL** `non-finite vertex` | 3 NaN 顶点、**12** 非有限面、**292** 退化面（共 304） | `2,679,367 → 2,679,063` | **PASS** | 邻域 `(-52.14, 260.55, -83.65)` 在候选区外；新增 530 边界边 / 116 闭合环 + 1 非规则组 / 投影面积 `0.0474 m²`；非流形边 0 |
| `target_fullA_roi_poisson.ply` | **FAIL** `3 degenerate faces` | 0 NaN、**3** 退化面、**494** 非流形边 | `4,336,087 → 4,336,084` | **PASS** | **367/494（74.3%）**非流形边在 0 m ROI 内，**404/494（81.8%）**在 2 m 外扩内；候选保留 494 非流形边，**禁止启用平滑** |

## 独立映射与拓扑复核

`mapping_check.json` 独立复算确认三组候选均满足：

- `w == v[candidate_vertex_to_source]` 且 `candidate_vertex_to_source[g] == f[candidate_face_to_source]`（顶点与面号 100% 精确可回溯、严格递增）。
- `len(excluded_source_faces) + len(retained_faces) == original_faces`，无静默丢面或坐标篡改。
- 连通分量数量不变（`roof15` 146、`roofsouth25` 250、`target_fullA_roi` 1,093）；详细前后对比见 `repair_summary.json`、`topology_location.json`。

### 持久归档大文件（实验室主机，不入公开库）

目录：`/home/guo/data2/r5_codex_268dc60.0rcUsdkf/candidates/`

| 文件 | SHA-256 |
|---|---|
| `roof15_face_exclusion_candidate.ply` | `db69e53e5a938d46263ae931f202158aeff0dba7db53f6a5a4345b7d428ce383` |
| `roof15_mapping.npz` | `8b4a24c73f37fa490c6990d1000796d019896a474b462daed8546c4957f2572e` |
| `roofsouth25_face_exclusion_candidate.ply` | `e8a52ecbe14637eb90482c7e1df093fc0b842055d9cbfb0534a4efc52a04d400` |
| `roofsouth25_mapping.npz` | `10dbafa559d810a162e9401f179289c0758d1d723a79e4626cc563b9afc0f3c2` |
| `target_fullA_roi_face_exclusion_candidate.ply` | `a595153d15f08b8c9a0d24e014a2df91cab40bf42ec3c4536e92ef62d4c24f7a` |
| `target_fullA_roi_mapping.npz` | `6bade3e1fa009fcc19bbd863d1694e514889f3212e0b50c9670080d39cd5ca7e` |

## 生成与写读链

- `roof15`/`roofsouth25` 历史脚本未检查退出码（`roof15_run.log` 首次 fusion 0 点、Poisson SIGSEGV 后仍 `EXIT=0`；`roofsouth25_run.log` 无条件 `DONE`），现已由 `scratch/r4/run_dense_checked.sh` 统一接管并校验融合点云与最终网格 `load_mesh`（见 `05_T14/README.md` 与 `tests/test_r5_runner.py`）。
- 本轮未修改 `pipeline/mesh_io.py` 或放宽验收阈值；未启动重新建网（若后续需要重新建网，须待 R5-B 冻结独立参考并在 R5-C 单独放行）。

## 交付文件

- `bad_meshes.json`、`mesh_details.json`（严格 JSON `allow_nan=False`）、`*_bad_vertices.csv`、`*_bad_faces.csv`、`*_bad_region.png`、`target_nonmanifold.png`
- `repair_summary.json`、`mapping_check.json`、`topology_location.json`

## 结论

**A3：原始文件 FAIL（按预期被 `load_mesh` 拒绝）；显式剔除候选与精确映射复核 PASS（仅作诊断候选，不代表目标楼几何验收通过；`target_fullA_roi` 仍含 367/494 ROI 内非流形边，禁用平滑）。**
