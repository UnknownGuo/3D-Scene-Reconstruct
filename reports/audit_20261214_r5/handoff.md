# R5-A handoff

## 给用户（唯一阻塞项）

请确认目标楼：

- **A = `id18`**：蓝色游乐场南侧长楼。0713 总览左侧红箭头；0995 南立面 4/4 角点。
- **B = `id40`**：游乐场北侧长楼。0713 总览右侧蓝箭头。

看 `01_target/annotated/DJI_20260730091225_0713.JPG` 与 `01_target/annotated/DJI_20260730085940_0995.JPG`。选 A 不代表认可几何质量；选 B 则 A 的 C2–C4 全部重算。

## 给 Codex（按优先级）

1. **坐标**：实现完整精度 `local = R @ colmap + t`，明确源/目标/单位/左右乘、逆变换；禁止对已在 COLMAP 系内的 ROI 再变换。回归点 `(-4.5,339,-27.5) → (261.412213,90.439289,-27.483931)`；identity/转置/重复/逆变换必须有负例。参考 `02_coordinates/transform.json`。
2. **网格**：`load_mesh` 对原文件的拒绝是正确的。修复版独立命名并通过未放宽入口；提供旧面号→新面号、孔洞面积、边界环、退化面、非流形边、连通分量变化；禁止 NaN 填零/静默删面/截区域。原文件：roof15 6 NaN/60 原始关联面，roofsouth25 3/36，target 3 退化面+494 非流形边。`03_mesh/`。
3. **C2 统计**：区分 tested/facing/in_frame/depth-valid/direction-valid；保留全部视角与逐格支持；3 m 仅诊断。`04_metrics/`。
4. **指标绑定**：mesh/cloud/input type/model/ROI/缓冲必须同源；撤回 805 m² 真实屋顶、81.8% 覆盖率、6.10 m 自身误差。同源 fullA 576 面 vs 3,540,491 点 = 0.392/1.065 m。
5. **脚本**：`run_roof15.sh` 在 SIGSEGV 后仍 `EXIT=0`；`run_roofsouth25.sh` 无条件 `DONE`。用 `scratch/r5/checked_run.sh` 模式（stale 20 / missing 127 / upstream 7 / empty 30）；原脚本待落盘修复。
6. **融合来源**：现有 `fused.ply` 16:58，geometric 第二遍 22:46；`RUN_SUMMARY` 说 photometric。不能复用为最终 geometric 融合；如重跑，记录命令、输入类型、时间、点数、退出码。
7. **归档依赖**：`c2_fullA.py` 归档后缺 `colmap_io`；正式包需 `pipeline` 包或 `PYTHONPATH`，不能依赖 cwd。

## 稳定文件与 SHA-256

| 文件 | SHA-256 |
|---|---|
| `01_target/a1_meta.json` | `b10bbbc07b928a540bdc92e12ebda08e9d820a19e2e3c2f0767d94b078f4fe5d` |
| `02_coordinates/transform.json` | `127019343f14f50501c8425a02ed546124118016b4d78e099a5d2abb4d186852` |
| `02_coordinates/depth_windows.json` | `de349db9cddc5fbf00d1661ddc52e93fa4cc7cf80c992a0657fc443f0692baf3` |
| `02_coordinates/reprojection.json` | `34073b8b036128159d5291887a9cbc4328600926d17cfd755770d6f478bb6b06` |
| `03_mesh/bad_meshes.json` | `46fa7de60adb85e54f9e778b1c898b30b1101c0efc7633ac66bdce6a7fd9fdbd` |
| `03_mesh/mesh_details.json` | `52bdf6d93bc2b024671961865f46d3d846d7f86a22dfdb22d6032c7291fd2680` |
| `04_metrics/metrics.json` | `5ab54aeb677e3556a5f8905e9b2f6719483ee8a2d52efb9f94cbe35387361f4e` |
| `04_metrics/C2_full_support.json` | `06b46d8b8b917aeb223e2d1c447a78b432aace4959f7cbdde6820e86b4cdcfe8` |
| `05_T14/photo_decode.csv` | `af103b34956a50dabdacdc4487f9d432a4966021de43f9478851f45f5ac63560` |

完整 64 位哈希可由 `shasum -a 256` 复算；原始 1451 照片、深度、模型仍在 `lab-5090:D:\colmap_fullA`，未复制到公开仓库。

## 未决/未做

- 目标身份未确认（A/B）。
- 网格修复版未生成（Codex）。
- 缺面率未计算（无独立参考，R5-B 才冻结）。
- 未跑 R5-B/C/D、L0-C、4096、全 A 融合、T16。
- 旧五帧历史基线保留，不作为目标楼结论。
