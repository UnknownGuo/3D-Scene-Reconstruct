# R5-A 收尾交接（R5-A → R5-B）

## 当前状态与范围边界

- **R5-A 全部五项技术复核、代码整改、显式候选验证与 130 项回归已完成**（基线 `audit/t01-r2@268dc60`，零新增 SfM / PatchMatch / 融合 / Poisson / L0-C / 4096 / T16）。
- 按更新后的 [R5 任务书](../../../3D-Scene-Construct/docs/R5_真实几何专项整改与分阶段验收任务书_20261214.md)：自 `268dc60` 起 Hermes 不再参与；先沿用种子照片指向的南楼 **A（`id18`）** 作局部诊断、北楼 **B（`id40`）** 作邻楼对照。该诊断选择不代表用户已签署参考真值，也不缩小最终验收范围（最终仍验收全 A 1451 有效观测范围并单列核心区）。
- **T15 仍未通过**；R5-B、R5-C、R5-D、L0-C、4096、全 A 融合、T16 均保持未放行/冻结。

## 已闭合项（全部在实验室独立复算并纳入 pytest）

1. **A1 照片与标注边界**：5 张 2048×1355 标注图投影复算 `< 0.05 px`；修正 `01_target/index.md` 坐标系误标；`01_target/marker_windows.csv` 明确 0995 红框 4 角点（3 无深度、1 偏 +7.45 m）不可作测量真值；筛出 20 张空间分离留出 `train` 视角 `01_target/pilot_candidates.csv` 供 R5-B 标定。
2. **A2 坐标/遮挡/重投影**：`scratch/r4/t15_feature_table.py` 改用 `transform.json` 完整精度 `chain_R`/`chain_t` 正逆变换并做往返校验；`scratch/r5/a2_depth_windows.py` 改对称 `±1 m` 分类（A 南立面中点 `+3.70 m` 修正为 `behind/inconsistent`）；`scratch/r5/a2_reprojection.py` 校验 `linked==pid` 并双口径复现 `zmax=-25.4`（11,578/53,428）与 R4 `-22.0`（11,615/53,537）的 37 点差异。
3. **A3 坏网格纠偏与显式候选**：修正 268dc60 交接 3× 误计（roof15 6 NaN / **20** 非有限面 + **98** 退化面；roofsouth25 3 NaN / **12** 非有限面 + **292** 退化面；target_fullA_roi **3** 退化面 + **494** 非流形边，其中 **367** 条在 0 m ROI 内）。原始文件保留且仍被未放宽 `load_mesh` 拒绝；`scratch/r5/mesh_repair.py` 输出独立显式剔除候选（3 组均通过 `load_mesh`，重复运行字节一致），`03_mesh/mapping_check.json` 证实精确映射与闭合环面积，`target_fullA_roi` 禁止平滑。
4. **A4 字节摘要绑定与局部 C2**：`scratch/r5/a4_metrics.py` + `scratch/r5/input_digests.json` 强制校验 mesh/cloud/model SHA-256 字节摘要与懒加载 Open3D，撤回 805 m² 真实屋顶、81.8% 覆盖率、6.10 m 自身误差；`scratch/r5/a4_c2_full.py` 补全 `roofsouth25` 逐格方向对支持，证实西立面 `ge3=0%`。
5. **A5 跨主机解码与检查式脚本**：Linux 1451 张原图逐文件 SHA-256 与 Windows `photo_decode.csv` 0 差异；`scratch/r2/t14_inventory.py` 补 PIL `im.load()` 与截断负例，`roof15` 15/15 PASS、`roofsouth25` 25/25 PASS；`scratch/r4/run_dense_checked.sh` 统一接管 `run_roof15.sh`/`run_roofsouth25.sh`；`scratch/r4/c2_fullA.py` 修复归档导入路径；现有全 A `fused.ply`（16:58）继续禁止复用为最终 geometric 融合。
6. **回归**：`pytest tests/ -q -ra` **130 passed in 16.02 s**；`pytest tests/test_v4.py -q -ra` **12 passed in 0.21 s**；`bash -n` 与 `git diff --check` 通过。

## 稳定文件与 SHA-256（仓库内轻量证据）

| 文件 | SHA-256 |
|---|---|
| `01_target/a1_meta.json` | `b10bbbc07b928a540bdc92e12ebda08e9d820a19e2e3c2f0767d94b078f4fe5d` |
| `01_target/pilot_candidates.csv` | `a8ada2e0edaa93700ee14517882e3f5b33b7ec5c564a7376122e559763c2f199` |
| `01_target/marker_windows.csv` | `4dff3cc80fc4321589a57ffd8e7c1fbcfbafeed218aacd9bf1910a456f913479` |
| `02_coordinates/transform.json` | `127019343f14f50501c8425a02ed546124118016b4d78e099a5d2abb4d186852` |
| `02_coordinates/depth_windows.json` | `811ebc3eb485f5f2e7c9745f8400b0d089cfaf9b0659f29c8c00c87cb050554b` |
| `02_coordinates/reprojection.json` | `140763bff23d52816da3459ec39700463ccecb780a2fdd056366b2fe617100f8` |
| `02_coordinates/feature_projections.json` | `354f9ca2c10b62ea70ee829ea72701e59eedba26eed04414fb2fa245ce9c8ec1` |
| `03_mesh/bad_meshes.json` | `46fa7de60adb85e54f9e778b1c898b30b1101c0efc7633ac66bdce6a7fd9fdbd` |
| `03_mesh/mesh_details.json` | `0e73aaa0be010fba5687b3053ce14fc4bbade7adce15bad0036d574f5bc39988` |
| `03_mesh/mapping_check.json` | `cc2228ee780dd4a9b9c9d669c0b35027aeecb519ff13c7d9a11da21dfbe70ae0` |
| `03_mesh/topology_location.json` | `80bb7755a7586fcf4830e17caa462ce303ad204afce08cb1f35fbabd056f3b6a` |
| `03_mesh/repair_summary.json` | `a9a6c201ca33679ae898fcec4b3f7e409d1c57577b6f4ea77a154b3841cab25a` |
| `04_metrics/metrics.json` | `b3ef3fbe46f6312f471fb552234c108b6053e54533fc35ddee2d438b7a97a6ba` |
| `04_metrics/C2_full_support.json` | `d6280044cfeda2dd7ff4bc4e3af3b3bd6d3232beb72e3766d179dfd42781d31c` |
| `04_metrics/roofsouth25_C2_full_support.json` | `5263b253f24568514f3cdee4338011faa5b2ac99eafdf775cb479ed2a5ccdc41` |
| `05_T14/photo_decode.csv` | `e4df707e594f4ee721bfa3a54b23255d38b2061668480894b5fde544f1dcb6c7` |
| `05_T14/roof15_inventory.json` | `1364e4dd8fe7e645db1aa375969bfb232e2334c85ce0048998da716176c64aa6` |
| `05_T14/roofsouth25_inventory.json` | `1c4646102fbc40063b27bdae37767eb011af56c86d17e2760e8b779e2611c64f` |

## 实验主机持久大文件（不入公开库）

- Linux `labwire:/home/guo/data2/r5_codex_268dc60.0rcUsdkf/`（212 MB，46 文件，`SHA256SUMS` 校验通过）：
  - `candidates/roof15_face_exclusion_candidate.ply`（`db69e53e…`）及 `roof15_mapping.npz`（`8b4a24c7…`）
  - `candidates/roofsouth25_face_exclusion_candidate.ply`（`e8a52ecb…`）及 `roofsouth25_mapping.npz`（`10dbafa5…`）
  - `candidates/target_fullA_roi_face_exclusion_candidate.ply`（`a595153d…`）及 `target_fullA_roi_mapping.npz`（`6bade3e1…`）
- Windows `lab-5090:D:\colmap_fullA`：原始 1451 照片、深度/法线与历史融合。

## 未决事项与 R5-B 入口条件

1. **R5-B（独立参考与 `acceptance_spec.yaml`）**：基于 `01_target/pilot_candidates.csv`（优先覆盖西立面与屋角）对 `id18` 屋角/四立面/地面及 `id40` 邻楼做多视角标定、三角化与留出视角回投，按重复标注差异校准误差与缺面率阈值后冻结 `acceptance_spec.yaml`。
2. **R5-C（局部 2048 几何对照）**：须等 R5-B 参考冻结并获计算放行后执行，优先补齐西侧 `train` 视角（剔除旧 25 帧中的 test 帧 `0501`），对比 photometric 与 geometric 融合并验证真实拆块接缝。
3. **R5-D（真实 L0-C）与 T16/4096/全 A 融合**：持续冻结。
