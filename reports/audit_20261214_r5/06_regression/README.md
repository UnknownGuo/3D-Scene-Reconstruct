# 06_regression — 回归与负例（R5-A 收尾复核）

基线 `audit/t01-r2@268dc60`，独立验证在实验室隔离目录执行（`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''`），不修改 `pipeline/` 生产阈值，不启动新重建。

| 项目 | 实测 |
|---|---|
| `python -m pytest tests/ -q -ra` | **130 passed in 16.02 s**（原 106 + R5 新增 24 项，max RSS 238 MiB，见 `pytest.log`） |
| `python -m pytest tests/test_v4.py -q -ra` | **12 passed in 0.21 s**（独立子集，不重复累加，见 `pytest_v4.log`） |
| `bash -n scratch/r4/run_{dense_checked,roof15,roofsouth25}.sh` | **PASS**（0 语法错误） |
| `mesh_io.load_mesh` 原文件负例 | roof15 / roofsouth25（`non-finite vertex`）、target_fullA_roi（`3 degenerate faces`）均按原错误拒绝（见 `finalcheck.log`） |
| `mesh_io.load_mesh` 显式剔除候选 | 3 组候选 PLY 均原样通过，重复运行字节完全一致 |
| `git diff --check` | 0 空白/格式问题 |

历史 106 项及 v4 12 项仅作基线；R5-A 新增 4 个测试模块共 24 项回归，发现并修复了 `a4_metrics.py` 顶层导入 Open3D 污染 `test_vote_import_is_lazy` 以及 `test_r5_mesh.py` 相对路径依赖问题。

## R5-A 新增 24 项回归覆盖

1. `tests/test_r5_geometry.py`：完整精度正逆变换、回归点 `(-4.5,339,-27.5) → (261.412213,90.439289,-27.483931)`、identity/转置/重复变换负例、5 类对称深度窗口分类、逐格方向角（≥10°）与基线（≥3 m）门控。
2. `tests/test_r5_mesh.py`：坏顶点关联面剔除与顶点/面索引压缩、非法/越界/空面输入拒绝、非连续退化面剔除。
3. `tests/test_r5_metrics.py`：跨来源 `target50` 拒绝、ROI/pad 漂移拒绝、`input_type` 错配拒绝、缺摘要与字节篡改（`images.bin` / `cloud`）拒绝、无效面计数、平地/平台/重复面/邻楼 2 m 缓冲分带反例（Open3D 子进程隔离）。
4. `tests/test_r5_runner.py`：checked runner 负例、真实 `run_roof15.sh`/`run_roofsouth25.sh` 包装脚本在伪造 `colmap` 下的成功/上游失败(`7`)/旧目录拒绝(`20`)/空融合与仅头 PLY 拒绝/重复清单(`21`)/缺 `colmap`(`127`)、`a5_log_summary.py` 时间戳与选项解析负例、PIL 截断 JPEG 像素解码拒绝。

## 未做

- 未修改 `pipeline/` 生产代码或放宽验收阈值。
- 未启动 SfM / PatchMatch / 融合 / Poisson / 正式 L0-C / 4096 / T16。
- 未把 R5-A 诊断收尾记为 T15 通过。
