# T13 L0 smoke — end-to-end entry and negative checks

## 结果

- 合成墙地场景通过真实 `gate3_vote.py` 入口：
  - `label_id = [1,1,2,2]`
  - 新属性字段存在：`valid_view_count`、`propagated_weight`
  - `gate_rejections.csv` 和 `run_meta.json` 均生成
- 删除唯一 segmentation NPZ 后，入口返回非零（`1`），不再把“没有输入”当作成功。
- C01 旧转置负例仍被捕获（T01）。
- PLY 摘要/点云/非三角/坏索引/退化拒绝由 T09 覆盖。
- macro7 词表顺序/字段/重复由 T07 覆盖。
- 缺少真实 NPZ/真实网格时，本测试不冒充完整 L0。

## 未覆盖

- 还没有把 T08 macro7 分割 + T09 PLY + T10/T11/T12 投票串成一条真实端到端链。
- 旧 30+4 历史样例未在本轮运行；`tests/test_v4.py` 的 12/12 只是 v4 回归，不等于旧 pilot 30+4。
- “跨 split 样例必须阻断”尚未实现为通用入口校验。
