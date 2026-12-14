# M3 结果页 — 跨区复验（L2）+ 全 A 粗建模 + RF 敏感性摸底

> 基线：`audit/t01-r2`；病根与规则见 DECISIONS A-32 ~ A-35；本页只放结果与可复核物证。

## 0. 一页结论

| 项 | 结果 |
|---|---|
| L2 跨区复验（同参数） | L2 冻结 313 帧（254 近距 + 59 环带；与 L1 435 帧零交集）；训练视角隔离稠密（254 参考，排除 1197）→ PatchMatch geometric → 融合 → Poisson d10t10 → 分块投票 → 分栋：**见 §2** |
| 全 A 粗建模 | 全 1175 train（435+313+427）分割；5090 独立 train-only geometric 融合（1175 帧，13.55 min，167,833,879 点）→ Poisson d10t10 → **87,779 面 / 44,256 顶点，严格 `load_mesh` 直接 PASS**；100 m 分块投票（断点续跑）→ 全 A 语义网格 + 对象清单：**见 §3** |
| 《RF 精细建模优先级清单》 | ✅ `reports/m3/RF_priority_list.md`（点链路 4 场景 + 航迹 dev 12 点/频×4 场景） |
| 冻结保护 | 全流程仅 train；L1∪L2 与 val/test 零交集；测量参考表的 frozen_test 拆分未参与摸底 |

## 1. 先行已入账（另一会话 12-14 夜 → 12-15 晨，DECISIONS A-32~A-35）

- 分块投票 + 断点恢复（`vote_blocks.py`）：L1 435 帧 34 块 302,104,595 命中，16 项属性逐值零差异；恢复后同样零差异（A-32）
- 屋顶层级推断（`roof_evidence.py`）：L1 273,336 面中 6,930 面改判推断建筑、328 面回 unknown（A-33）
- 可见几何掩码 + 全局首次相交多视角（`visible_masks.py`、A-34）：L1 16 核心 → 15 栋接受、115 车接受
- L2 训练视角稠密隔离（`train_workspace.py` / `dense.py`、A-35）

## 2. L2 跨区复验（待补数字）

## 3. 全 A 分块扩展（待补数字）

## 4. RF 敏感性

见 `RF_priority_list.md`；数据 `rf_sensitivity.json`、`flight_sensitivity.json`、`rx_surface_check.json`。

## 5. 复现与测试

- pytest：`165 passed`（lab `m3_20261215/src`，含 m3/m4 全部新旧测试；m4 dino 测试需 `PYTHONPATH=$m4/packages` 才导入 sklearn）
- 关键命令（jobs/ 下脚本）：`m3_l2_dense.sh` → `m3_l2_post_dense.sh`；`m3_seg_rest.sh` → `m3_fullA_vote.sh`
