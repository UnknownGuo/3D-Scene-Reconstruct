# diag3：g1673 flat 草地来源 + g1734 同 crop 提示词对照

- **基线**：`eb6d9dd`（run34、主词表、阈值、冻结红线不变）
- **实验冻结**：`e919693`，`diag3_freeze.json` SHA256 `6800b33326c6b8ceeeae18e2ea61713e76caa5be0299d85ef309d1ffa49a8645`
- **范围**：仅 g1673 单帧 flat v3.0 路径复现；g1734 同 crop 四组 prompt + 热水器 tight-crop
- **未做**：生产补丁、exact-span guard、30+4 重跑、593 帧、3D 投票

## 1. 线 1：g1673 flat 草地到底由谁产生

### 1.1 结论（修正上一轮）

**最早异常阶段：SAM2 输入域/上下文，不是 GDINO，也不是 L1 全图 2048 分辨率。**

flat v3.0 和 v4 拥有**同一个 tile 草地候选**：

| 项 | flat v3.0 | v4 |
| :--- | :--- | :--- |
| source | tile `[819,546,2048,1365]` | 同一 tile |
| score | 0.34931 | 0.34931 |
| GDINO box（2048） | `[1197.28,547.29,2046.08,1361.02]` | 同一 box |
| SAM2 输入 | **整张 2048×1365** | **tile 裁剪 1024×682** |
| SAM2 mask | **382,173 px** | **57,060 px** |
| ROI 内 mask | 338,747 px | 10,363 px |
| 仲裁赢像素 | 331,253 px | 57,058 px |
| 最终 ROI 草地 | **317,848 px** | **10,363 px** |

flat 路径复现与冻结 flat 1024 label **逐像素一致（agreement=1.0）**；ROI 全分辨率草地 317,848 px，半分辨率保存值 317,756 px（112 px 差异来自 ROI 半分辨率边界取整）。

### 1.2 关键证据

- flat 的草地**不是全图 GDINO 候选**：全图 source 的 class 9 框为 0；4 个草地框全部来自 tile，和 v4 的 4 个框完全相同。
- 差异只在 SAM2：flat 对全图 `sam.set_image(rgb)` 后按 2048 box 分割；v4 在 tile 裁剪图（1024×682）上分割同一个 box，mask 从 382,173 掉到 57,060。
- v4 的 2048 全图重放**不能修复**：草地候选仍是 tile，SAM2 仍在 tile 裁剪图上跑；2048 只是把全图 bare soil mask 从 55.8% 扩到 77.6%，把 BG 换成裸土。
- v4 被 dedup 丢掉的 34,077 px 候选：bbox `[32.73,155.26,360.16,426.43]`，`x1=360 < ROI x0=1186`，与冻结 ROI **交集 0**；替代它的保留候选也在 x<300。它不能解释 ROI 草地丢失。

### 1.3 flat 掩码是否可信

flat 是对照，不是真值。复现说明的是“flat 的 317k 草地确实来自全图 SAM2 对 tile 候选的分割”，不等于这 317k 全部语义正确。可视化上，flat 绿色覆盖了整片草坪；v4 的 10k 只覆盖零散小块。下一轮若采用“SAM2 回到全图”补丁，仍需用 4 帧/30 帧检查是否把裸土、道路误并入草地。

### 1.4 拟议最小补丁（不集成）

**候选补丁：对 tile 检测到的候选，SAM2 回到全图 2048 上分割，而不是在 tile 裁剪图上分割。**

- 只改 SAM2 输入域，不改 GDINO、不改阈值、不改词表、不加类别面积上限；
- 需验证：g1673 ROI 草地恢复、裸土不增加、g3101/g3173 不回归、30 帧不出现新的草地/BG 混淆；
- 本轮不写生产代码，先在单帧复现中确认路径。

## 2. 线 2：g1734 同 crop 提示词对照

### 2.1 结论

**只改 prompt 组织，不能解决整栋楼 box；单短语反而更大。**

四组变体，同一 crop、同一阈值、同一模型：

| 变体 | class 5 送入文本 | matched_text | score | 父实例覆盖 | glass 候选 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| A 原始 | `roof solar panel . air conditioner unit . rooftop tank .` | roof / solar panel | 0.443 / 0.417 | 81.1% / 79.9% | 0.613，78.4% |
| B 单独原短语 | `roof solar panel .` | **仍拆成 roof / solar panel** | **0.510 / 0.538** | **92.8% / 84.7%** | 0.609，78.4% |
| C 只 roof | `roof .` | roof | 0.510 | 86.1% | 0.614，78.4% |
| D 只 solar panel | `solar panel .` | solar panel | 0.472 | 79.2% | 0.612，78.4% |

要点：

- 单独请求 `roof solar panel` **仍然返回两个子 span**，而且 box/覆盖率更大；拆词或合并词都不是修复。
- 四组变体里 `glass curtain wall` 都稳定在 **0.61 / 78.4% 父实例**。只处理 roof，glass 会接管。
- 因此 “exact-span guard” 不是充分补丁；它既不能阻止完整短语的 glass 大框，也会误伤 tight crop 中的真实 `roof`/`solar panel` 小候选。

### 2.2 热水器保留对照

对冻结对照 `[7000,0,7380,460]`（8K）做 tight crop `[6800,0,7580,700]`：

- 找到 **5 个独立小候选**，matched_text 为 `roof` / `solar panel`，score **0.428–0.507**；
- 每个候选 box 约 **250×275 px（8K）**，只覆盖对照 bbox 的 **15.3%–17.2%**，是真正落在阵列局部板面上的独立候选；
- 对比：原始整栋楼候选覆盖对照 **94.9%–99.2%**。

结论：**模型在人工指定的 tight crop 里能独立定位真实板面**，但这只证明“给定视野能检出”，不能证明生产链路能自动找到这个 crop。保留对照本身还没有自动保留机制。

### 2.3 拟议最小补丁（不集成）

当前不提出可集成的生产补丁。三个条件只满足一个：

1. 大屋顶误标消退：**未满足**（prompt 变体仍 79%–93%）；
2. 玻璃不接管：**未满足**（四组均 78.4%）；
3. 真实部件能独立定位：**仅在人工 tight crop 下满足**（15%–17% 覆盖）。

下一步若继续，只能是“单 crop 分开 prompt + 自动 tight-crop 触发”的实验设计；在同时满足三条之前不写生产补丁，也不重跑 30+4。

## 3. 停止点与证据

- flat trace：`pilot_v4/diag3/flat_g1673_trace.json`、`flat_g1673_label2048.npz`
- g1734 prompt：`pilot_v4/diag3/g1734_prompt_variants.json`、`g1734_*_roof_masks.npz`、`g1734_tight_control_masks.npz`
- 脚本：`pipeline/diag3_flat_g1673.py`、`pipeline/diag3_g1734_prompts.py`
- 冻结：`reports/pilot_v4_smoke/run34/diag3/diag3_freeze.json`
- 运行：flat 32.8 s / 6127.1 MiB；prompt 11.0 s / 6343.5 MiB
- **未改生产逻辑、词表、阈值、冻结红线；未跑 30+4、593、3D。**

> 上一轮 diag2 报告里“g1673 最早异常是 GDINO 全图检测缺失”的结论已被本报告修正为 **SAM2 输入域/上下文**。
