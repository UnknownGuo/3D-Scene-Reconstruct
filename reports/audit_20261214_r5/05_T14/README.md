# 05_T14 — 全 A 来源、解码与脚本可靠性（R5-A5）

## 1. 照片身份与真实解码

Windows `D:\colmap_fullA\photos`，1451 个文件，逐文件 SHA-256 + PIL 实际 `load()` 解码：

- expected / checked：**1451 / 1451**
- 解码失败：**0**
- 尺寸：**8192×5460 × 1451**
- 字节/哈希：`photo_decode.csv`（每行 name/bytes/sha256/width/height/decode）
- 负例：把一张原始 JPEG 截断到 2/3，PIL 仍能 `Image.open` 返回 **8192×5460**，但 `load()` 失败：`image file is truncated (119 bytes not processed)`。这证明只读 `im.size` 不足以签解码完整性；本轮已对全部 1451 张实际解码。

深度/法线清单见 R4 `T14_inventory/fullA_1451/`：1451/1451 配对、0 空、1/3 通道、2048×1355、法线单位。

## 2. PatchMatch 两遍日志（不能只看第一条 0）

`patchmatch_full.log`（16.4 MB）逐时统计：

| 阶段 | 时间 | `geom_consistency` | 写出 | 结果 |
|---|---|---|---:|---|
| photometric | 12:15–16:43 | **0**，1451 次 | photometric 1451 | 完成 |
| geometric | 16:42–22:46 | **1**，1451 次 | geometric 1451 | 完成 |

总计 `geom_consistency` 值：`0:1451`、`1:1451`；`filter_geom_consistency: 1` 共 2902 行；`Processing view` 2902；`Writing ... output` 各 1451；errors 0。**第二遍确实开启了一致性过滤**；R4 早期“整轮都是 0”的说法撤回。

`stage_logs.json` 保留小时分布、首末时间、警告/错误计数和选项值。

## 3. 融合命令与时间（来源未闭合）

- `run_fusion.cmd` 写的是 `--input_type geometric`，但 `fusion` 只运行 **16:45:03–16:58:31**，而 geometric 输出从 **16:42:40** 才开始、到 **22:46:03** 才结束。
- `RUN_SUMMARY.md` 明说正式融合是 **photometric**；`fused.ply` 162,338,746 点、4.383 GB，写于 16:58。
- 因此三项分开判定：

| 判定 | 结果 |
|---|---|
| 1451 深度/法线文件齐备 | **PASS** |
| 第二遍 geometric 来源可信 | **PASS**（`geom_consistency:1`，1451 输出） |
| 现有 `fused.ply` 可复用为最终 geometric 融合 | **FAIL/UNKNOWN**（时间早于 geometric 完成；summary 与 cmd 矛盾） |

不得仅凭一条 `geom_consistency:0` 推断第二遍失效；也不得凭脚本写了 `geometric` 就认定现有融合是 geometric。

## 4. 退出码修复与负例

旧脚本问题：

- `run_roof15.sh`：首次 fusion 0 点，`poisson_mesher` **SIGSEGV**，脚本仍打印 `EXIT=0`；`roof15_pm.log` 为空。
- `run_roofsouth25.sh`：末尾无条件 `DONE`，不检查产物。

已在本轮 `scratch/r5/checked_run.sh` 提供检查式 runner：拒绝预存产物（20）、缺依赖（127）、上游非零（原样返回）、空/缺产物（30）；成功必须存在非空产物。模拟负例实测：

```text
PASS ok
REFUSE stale (20)
MISSING nope (127)
FAIL fail (7)
ALL NEGATIVE TESTS PASS (stale=20 missing=127 upstream=7)
```

`run_roof15.sh`/`run_roofsouth25.sh` 的正式修复应由 Codex 用同一模式落盘；Hermes 未改生产脚本、未重跑。

## 5. 归档导入依赖

R4 的 `c2_fullA.py` 归档后直接运行缺 `colmap_io`；本轮把 `colmap_io.py` 与脚本放在同一目录并显式 `sys.path`，Windows 实测可运行。正式归档需把 `pipeline/` 作为包或提供明确的 `PYTHONPATH`，不能依赖当前工作目录。

## 结论

**A5：文件/解码 PASS；第二遍来源 PASS；现有融合复用 FAIL/UNKNOWN；脚本退出码修复 PASS（检查式 runner），原脚本待 Codex 落盘。**
