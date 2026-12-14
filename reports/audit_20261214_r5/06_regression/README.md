# 06_regression — 回归与负例（R5-A）

Baseline `7dec428`; Linux worktree `_r5` at `393177c` (same pipeline, docs difference only).

| 项目 | 实测 |
|---|---|
| `python -m pytest tests/ -q` | **106 passed in 17.65 s** |
| `python -m pytest tests/test_v4.py -q` | **12 passed in 0.21 s** |
| `git diff --check` | 本轮报告/scratch 提交前检查 |
| `mesh_io.load_mesh` 原文件 | roof15 / roofsouth25 / target_fullA_roi 均按原错误拒绝 |
| `scratch/r5/checked_run.sh` | 成功 0；预存 20；缺依赖 127；上游失败 7 |

历史 106 项及 v4 12 项仅作基线；R5-A 新增的是诊断/负例，不改生产验收阈值。

## 本轮新增负例

1. 坐标：identity / transpose / double / inverse 四种错误变体均产生与期望不同的回归点（`02_coordinates/transform.json`）。
2. 遮挡：0995 北立面、游乐场、旧点入画但 11×11 窗口正深度中位数显著小于相机 Z，判为遮挡；A 南立面中点为可见/近表面（`02_coordinates/depth_windows.json`）。
3. 网格：原始 PLY 的 NaN/退化面/非流形边被 `load_mesh` 拒绝；未放宽入口。
4. 指标：fullA_mesh vs target50 点云的 6.10 m 保留为跨来源错配负例；同源正确值 0.392/1.065 m。
5. 脚本：预存产物、缺依赖、上游非零均非零退出，且下游不执行。

## 未做

- 未修改 `pipeline/` 或验收阈值。
- 未启动 SfM/PatchMatch/融合/Poisson/正式 L0-C。
- 未把诊断完成记为 T15 通过。
