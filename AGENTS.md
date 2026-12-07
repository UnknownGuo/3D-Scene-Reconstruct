# AGENTS.md — Agent 工作铁律（2026-12-06 立，自 Gate 2 起严格遵守）

> **2026-12-07 更新**：`pipeline/` + `configs/default.yaml` 已启用；`gate0/ gate1/ gate2/ gate3/` 作为历史归档只读。Gate2 词表系统提示词在 `configs/vocab_system_prompt.md`。

1. **禁止硬编码**：`pipeline/` 中禁止硬编码路径与魔法阈值；参数统一进
   `configs/default.yaml`，运行时把实际配置快照写进 run_meta.json。
2. **临时脚本隔离**：排查/一次性脚本一律放 `scratch/`；验证有效并提纯后方可进 `pipeline/`。
3. **验收红线**：严禁为通过测试而放宽或修改 verify_*.py 的验收标准；
   跑不过就如实报 FAIL 并附日志。
4. **决策留痕**：每次有效微调必须独立 git commit，并追加一条到 `DECISIONS.md`
   （含触发问题、前后对比、实测效果、[通用规则]/[仅限溧水特例] 标注）。
5. **回归自检**：修改 `pipeline/` 后必须跑通对应回归自检（产物存在性+关键指标复算）
   再汇报完成；改坏了立即回滚到上一 tag。

## 目录约定（本次盘点后生效，待用户确认清单后搬家）
- `pipeline/`：主流程脚本（从 gateN 提纯）
- `configs/`：default.yaml（路径、阈值、分区定义）
- `scratch/`：一次性排查脚本
- `gate0/ gate1/ gate2/ gate3/`：各闸门交付物与历史版本（只读归档）
- Mac 侧：只放报告与验收包，严禁任何代码
