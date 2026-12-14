# RF 精细建模优先级清单（M3 · 轻量化敏感性摸底）

数据：`rf/rf_sensitivity.json`（点链路 4 场景）+ `rf/flight_sensitivity.json`（航迹 dev 抽样 12 点/频 × 4 场景）
场景：冻结的 M2 L1 场景 `m2/sionna_aug/A_L1_scene.xml`（macro7 语义几何 + ITU 单层材质）；Sionna RT 2.2 确定性求解（max_depth 3，镜面反射 + 绕射，无漫反射）。

## 一、两组实验

**A. 点链路（M2 冒烟链路）**：Tx 屋顶 / Rx_los 屋顶 / Rx_nlos 街面；4 场景 = baseline / 去木(植被代理) / 去金属(车辆+金属屋面代理) / 去 unknown 保守代理(悬空墙 + 低平片)。

| 场景 | 路径数变化 | 1.35 GHz ΔPL | 3.2 GHz ΔPL | 4.9 GHz ΔPL |
|---|---|---|---|---|
| 去木 | 28→22 | LoS −0.01%，NLoS 0.000% | LoS −0.01%，NLoS 0.000% | LoS −0.01%，NLoS 0.000% |
| 去金属 | 28→28 | 0 | 0 | 0 |
| 去 unknown 代理 | 28→27 | LoS −0.000%，NLoS +0.65% | LoS −0.000%，NLoS +0.71% | LoS −0.000%，NLoS +0.72% |

**B. 航迹（测量轨迹 dev 拆分，每频 12 点，rt_eligible 且在 L1 几何内）**：Tx 沿实测航迹逐点，Rx 用各频段实测定点（见下方注记）。

| 场景 | 频段 | 中位 \|ΔPL\| | 最大 \|ΔPL\| | 路径数变化点 | LOS 翻转 | 最大 \|Δ时延\| |
|---|---|---|---|---|---|---|
| 去木 | 1.35 | 0.000 dB | 0.004 dB | 6/12 | 0 | 0.27 ns |
| 去木 | 3.2 | 0.000 dB | **31.2 dB** | 5/12 | 0 | 231 ns |
| 去木 | 4.9 | 0.000 dB | 0.009 dB | 6/12 | 0 | 0.20 ns |
| 去金属 | 全部 | 0 | 0 | 0/12 | 0 | 0 |
| 去 unknown 代理 | 1.35 | 0.000 dB | 0.10 dB | 2/12 | 0 | 3.8 ns |
| 去 unknown 代理 | 3.2 | 0.001 dB | **36.1 dB** | 9/12 | 0 | 335 ns |
| 去 unknown 代理 | 4.9 | 0.000 dB | 0.00 dB | 3/12 | 0 | 0 |

## 二、结论 =《RF 精细建模优先级清单》

1. **P1 — `unknown` 盲区（破洞/悬空片）的补齐与代理质量**：3.2 GHz 航迹 9/12 点路径结构受它影响，单点最大 36 dB / 335 ns；1.35 GHz 也有 2 点受影响。阶段 2 的通道 C 智能体修补、或保守代理体几何选择，是最值得先投入的地方。
2. **P2 — 植被（树冠）**：路径结构在 5–6/12 点受其影响；一般点功率影响 ~0，但个例（3.2 GHz 单点 31 dB、231 ns）说明在 NLoS 点树冠可能决定主路径。树冠"简化 vs 生成"的收益中等且分散，按需做。
3. **P3 — 车辆（金属代理）**：点链路与航迹（12 点×3 频）全部 0 影响——在确定性镜面+绕射求解器下车辆面从未进入主路径。车辆原型（通道 B）对当前链路功率没有收益信号，**建议停在阶段 1 粗体块**，除非换用含漫反射/更高深度的求解器后重测。
4. **LOS 翻转**：三类减法均未造成 LOS 翻转（0/36 场景点）——遮挡关系由主体建筑/地面几何决定。

## 三、必须带上台面的限制

- 航迹抽样 12 点/频（dev 拆分），点链路仅 2 条合成链路；这是**敏感性定向**而非精度验证。
- 测量值为 level-corrected 相对量，**不做绝对路径损比较**（见 `rf/city_meas_reference_README.md`）。
- **Rx 被埋修正**：1.35/4.9 GHz 实测 Rx 的 z 在 L1 网格地表下约 7 m（已记录 `rf/rx_surface_check.json`：clearance −7.19 / −7.49 m），被埋会 0 路径；分析中抬至该 XY 地表上 1.5 m（−100.273 / −99.81 m），3.2 GHz 原样保留（+1.66 m）。这是冻结 L1 网格在 Rx 处的表面抬升问题，引用该结论时须注明。
- `itu_metal` 代理同时包含金属屋面；`itu_wood` 是植被代理（非独立单树）；unknown 代理去的是导出的代理面而非重建隐藏几何。
- 冻结拆分保护：frozen_test（605 行）未参与本摸底；仅用 development 拆分。

## 四、复现命令

- 点链路：`sionna_rt22 python scratch/m3/rf/material_sensitivity.py` → `rf/rf_sensitivity.json`
- Rx 地表核查：`gt_seg python scratch/m3/rf/rx_surface_check.py` → `rf/rx_surface_check.json`
- 航迹抽样：`sionna_rt22 python scratch/m3/rf/flight_sensitivity.py` → `rf/flight_sensitivity.json`
