# R5-A experiment log

Baseline `7dec428`; Linux `_r5` worktree at `393177c` (pipeline same; docs only ahead). Windows `lab-5090` read-only. No SfM/PatchMatch/fusion/Poisson/formal L0-C.

## A1 — photos

- `a1_view_search.py`: projected A/B/playground centres for all 1451 images; found 0713/0745/0040/0330/0995.
- `a1_annotate.py`: full-frame 2048×1355, no resize/crop; A red/B blue/playground green; N arrow; 0995 A south facade 4/4 corners; 0330 roof arrow; 2× crops.
- Old 3-panel figure failure reproduced: 2048 camera width applied to 8192 original, each panel 900×2399 (aspect 0.375), while actual projection assumed 900×~595. Discarded.
- Visual check 0713: A left, B right, playground green ring, aspect normal.

## A2 — coordinates

- `a2_transform.py`: 1451 pairs; first merge of region A/B gave 214 duplicate basenames and 0.2 m outliers; fixed by using only region A. Fit R/t = chain exactly; residuals 0; regression point 0.000366 m.
- `a2_depth_windows.py`: 11×11 on 0995; north 127.03→108.56, playground 173.50→123.96, old 147.51→105.42; south 113.21→116.92 visible.
- `a2_reprojection.py`: parsed points3D tracks; 2 m ROI = 11,578 points / 53,428 obs; per-obs 0.290/0.624 px; per-point 0.294/0.493; point field 1.227/2.027.

## A3 — meshes

- `a3_bad_meshes.py`: raw PLY parse; roof15 6 NaN, 60 unique associated faces; roofsouth25 3/36; target 3 degenerate, 494 nonmanifold; `load_mesh` rejects all.
- `a3_details.py`: bad-region plots; target 493/494 nonmanifold midpoints inside 5 m pad; degenerate areas 0.
- `a3_nonmanifold_plot.py`: target nonmanifold map.
- Codex table’s 20/12 faces differs from raw 60/36; likely dedup/aggregation; vertex indices and neighborhoods agree. No repair/rebuild.

## A4 — metrics

- `a4_metrics.py`: fullA 576 faces vs 3,540,491 points → 0.392/1.065/3.145 m, 8 faces >2 m; union bands 370.91/72.39/361.74=805.04; area sample seed 851 100k → 0.105/0.864; fullA Poisson main 4,235,195/4,336,087=97.67% (1,093 comps after cleanup).
- `a4_c2_full.py` on Windows: all 1451 views; facing/in_frame/valid_3m/grazing; 1/2/3 m sensitivity; per-cell CSVs; roof in_frame 58, valid3 46, ge3 65.8% at 3 m (27.4% at 1 m, 49.0% at 2 m). 3 m is diagnostic only.
- Missing-surface rate NOT_RUN (no independent reference).

## A5 — T14 provenance

- `a5_photo_decode.py`: 1451/1451 actual PIL `load()`, 8192×5460, 0 fail; truncated sample size passes but load fails.
- `a5_log_summary.py`: two passes, 0:1451 and 1:1451; photometric 12:15–16:43, geometric 16:42–22:46; 1451 photometric + 1451 geometric writes; 0 errors.
- Fusion 16:45–16:58 vs geometric end 22:46; summary says photometric; existing fused not final geometric.
- `checked_run.sh`: successful step + stale 20 + missing 127 + upstream 7; first version hit unbound `$tmp` in EXIT trap, fixed; final `ALL NEGATIVE TESTS PASS`.

## Regression

- `pytest tests/ -q`: 106 passed in 17.65 s.
- `pytest tests/test_v4.py -q`: 12 passed in 0.21 s.
- No production code/threshold change.

## Resources

- Windows 5090: 127.3 GB RAM, RTX 5090 32 GB, D: 404 GB free; fullA workspace 141.9 GB.
- Linux (`labwire`): 16-core CPU, 31 GB RAM, RTX 3060 12 GB; CPU-only verification (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''`).
- No original photo/model/depth overwritten; no new SfM/PatchMatch/fusion/Poisson/L0-C launched.

## R5-A 独立复核与收尾整改（268dc60 之后）

- **跨主机原图校验**：Linux 对 1451 张原始照片逐文件计算 SHA-256 与 Windows `05_T14/photo_decode.csv` 比对 → `1451/1451` 完全一致，0 缺失、0 字节差、0 哈希差。
- **A1/A2 坐标与标注审计**：
  - 独立二进制复读 `colmap80_2048/sparse` 1451 相机与 5 张标注图投影：1451 相机 `max_center_err = 4.79e-7 m`、`max_rot_err = 9.85e-13`，5 张图投影最大圆整差 `0.035–0.046 px`；修正 `01_target/index.md` 将 COLMAP 坐标误标为 `terra_local_metric` 的错误。
  - `scratch/r5/marker_depth_audit.py` 输出 `01_target/marker_windows.csv`（66 行）：0995 上 4 个红框角点 3 个无深度、1 个偏 `+7.446 m`，明确标注点不能作测量真值。
  - 筛出 20 张空间分离（>15 m）留出 `train` 候选视角 `01_target/pilot_candidates.csv` 供 R5-B 标定。
  - 修复 `scratch/r4/t15_feature_table.py`（读取 `transform.json` 完整精度 `chain_R`/`chain_t` + 往返校验）、`scratch/r5/a2_depth_windows.py`（对称 `±1 m` 分类，`a_south_mid` `+3.70 m` 改判 `behind/inconsistent`）、`scratch/r5/a2_reprojection.py`（校验 `linked==pid`，双口径复现 `zmax=-25.4` 11,578/53,428 与 R4 `-22.0` 11,615/53,537，消除 37 点悬疑）。
- **A3 坏网格修正与显式剔除候选**：
  - 纠偏原交接文字 3× 误计（`60/36` → 真实 `20/12` 非有限面 + `98/292` 退化面）。
  - `scratch/r5/mesh_repair.py` 对 `roof15`/`roofsouth25`/`target_fullA_roi` 生成独立 `*_face_exclusion_candidate.ply` + `*_mapping.npz`（重复运行两次 `cmp` 字节 100% 相等，3 组候选均通过未放宽 `pipeline/mesh_io.py::load_mesh`，原始 3 份坏文件仍按原错误拒绝）。
  - `mapping_check.json` 独立复核精确顶点/面号对应、新边界边与闭合环投影面积（`roof15` 0.0891 m²、`roofsouth25` 0.0474 m²、`target_fullA_roi` 0.0 m²）；`topology_location.json` 定位 `target_fullA_roi` 494 条非流形边中 367 条（74.3%）在 0 m ROI 内、404 条（81.8%）在 2 m 内，明确禁用平滑。
  - 大文件（212 MB，46 个文件）持久归档至 `labwire:/home/guo/data2/r5_codex_268dc60.0rcUsdkf` 并通过 `sha256sum -c SHA256SUMS`。
- **A4 字节摘要绑定与局部方向对 C2**：
  - `scratch/r5/a4_metrics.py` + `scratch/r5/input_digests.json` 强制校验 mesh/cloud/model SHA-256 字节摘要，提取 `horizontal_candidates`，懒加载 Open3D，复跑耗时 23.79 s、峰值 RSS 2.65 GiB，输出 `04_metrics/metrics.json`（`diagnostic_only: true`）。
  - `scratch/r5/a4_c2_full.py` 校验 workspace/model 摘要与 `fusion.cfg`，复跑 `roofsouth25` 输出 `04_metrics/roofsouth25_C2_full_support.json`：证实西立面 `ge3=0%`（仅 2 视角朝向）。
- **A5 T14 本地盘点与脚本检查式收口**：
  - `scratch/r2/t14_inventory.py` 补 PIL `im.load()` 与截断负例测试；复核 `roof15_2048`（15/15 PASS，3.10 s，241 MiB）与 `roofsouth25_2048`（25/25 PASS，5.68 s，292 MiB）。
  - `scratch/r4/run_dense_checked.sh` 统一接管 `run_roof15.sh` 与 `run_roofsouth25.sh`；`scratch/r4/c2_fullA.py` 修复归档导入路径、各向异性缩放与全视角输出。
- **最终回归（labwire）**：
  - 修复 `tests/test_r5_metrics.py` Open3D 进程隔离（防止污染 `test_vote_import_is_lazy`）及 `tests/test_r5_mesh.py`/`scratch/r5/marker_depth_audit.py` 的相对路径依赖。
  - `pytest tests/ -q -ra`：**130 passed in 16.02 s**（峰值 RSS 238 MiB）；`pytest tests/test_v4.py -q -ra`：**12 passed in 0.21 s**；`bash -n` 全部通过；原始 3 份坏网格均被 `load_mesh` 拒绝。
