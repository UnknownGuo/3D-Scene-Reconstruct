# T08 smoke report — macro-7 segmentation and resume

## 结果

- 配置：`SEG_VOCAB_PROFILE=macro7`，`SEG_REGIONS=A`，`SEG_LIMIT=3`
- 机器：RTX 3060 12 GB，GDINO base + SAM2.1 large
- 3 帧：g4102、g4106、g4114
- 干净运行：35.7 s；RESUME 运行：13.6 s，跳过已存在帧
- 两轮 `seg_summary.json` 的 regions 完全一致；`bg=0.4232`
- 三轮 npz 的 `label_map/conf_map/score_map` 逐元素相等
- 三轮 JSON 的 `boxes/kept/box_labels/box_scores/pixels_by_class` 完全一致
- 类别使用：building / hard_ground / woody_vegetation / grass / bare_soil
- 本 smoke 没有 water/vehicle 检出；不把这解释为类别不存在

## 产物

- `reports/audit_20261212/T08_A/seg_summary.json`
- `run_meta.json`
- `seg_4102.json`、`seg_4106.json`、`seg_4114.json`
- `seg_4102_overlay.jpg`、`seg_4102_overlay_boxes.jpg`
- 完整 npz/叠图仍在 lab：`runs/T08_seg3b/A/`（不提交到公开仓库）

## 代码变更

`pipeline/gate3_segment.py`：

- 新增 `SEG_VOCAB_PROFILE=macro7`，从 `configs/scene_vocab_macro7.json` 读取 7 类
- macro7 默认只跑 A 区
- building 门控同时兼容 `building` 与旧的两个 facade 类
- 每帧写 `seg_<gi>.json`：框数、标签、分数、保留类、面积上限拒绝类、像素统计
- RESUME 跳过 npz 时从已有 npz/json 回填 frame/box/class/pixel 统计，使续跑 summary 与干净运行一致
- `run_meta` / `seg_summary` 记录 `vocab_profile`

## 仍需完成

- 本 smoke 只跑 3 帧，不是 1107 帧完整训练集。
- `gate3_segment.py` 仍在模块顶层导入 torch/transformers/sam2；T02 的“模型导入移入入口”还未做。
- `water`/`vehicle` 在这 3 帧没有检出，需要更大样本验证。
- `gate3_frame_select` 还未接入 T06 的 `coverage.py` / `frames.csv`。
