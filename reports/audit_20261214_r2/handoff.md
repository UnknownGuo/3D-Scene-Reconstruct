# Handoff — R2 re-verification (2026-12-14)

## 状态

- 基线 `c29302f` 保持不动；本轮实现 `906638d`，回归/证据 `7412670`，分支
  `audit/t01-r2`。未推送、未合并、未改 lab 默认目录。
- **合成 L0-A/B 通过；完整 L0 未通过（L0-C 失败、L0-D 未跑）；T14 BLOCKED；
  T15 FAIL。T16 与全 A 继续冻结。**
- 逐项状态见 `status.csv`，失败过程见 `attempts.md`。

## 相对基线的主要改动

| 文件 | 改动 |
|---|---|
| `pipeline/common.py` | `ClassTable`：唯一类别表（ID/名称/prompt/阈值/上限/优先级/rgb/enabled/摘要）；`palette()`；`class_tables` 兼容 6 元组 |
| `configs/scene_vocab_macro7.json` | 每个类增加 `rgb` 与 `enabled`（ID 1–7 不变） |
| `configs/default.yaml` | 冻结选帧表、网格清单、投票词表/局部地面/平滑/配准阈值；legacy 门控单独列出 |
| `pipeline/gate3_vote.py` | 冻结 train 选帧、逐帧计数、空结果非零、紧凑聚合、位姿-网格 scope 预检、破洞原像素索引、GroundGrid、R09 权重、原子 run_meta |
| `pipeline/gate3_segment.py` | 同一冻结选帧；npz+json+done 缓存合同；原子写；框/分数/掩码质量/拒绝原因落盘 |
| `pipeline/colmap_io.py` | COLMAP 3.12 相机模型布局、径向/Brown/鱼眼/FOV 畸变、未知模型拒绝 |
| `pipeline/mesh_io.py` | 面属性/面颜色解析、supplied==declared、非有限顶点、颜色摘要 |
| `pipeline/manifest_io.py` / `freeze_manifest.py` | 相对路径优先、basename 唯一回退留痕、缺失/歧义非零、selected_train 带 flight |
| `pipeline/coverage.py` / `coverage_report.py` | E_geometry/E_semantic 分离、基线+方向规则、畸变 footprint、GeoJSON 内洞、变换残差 |
| `pipeline/vote_ops.py` | `aggregate_frame_compact`、`GroundGrid`、`smooth_faces` cur_w |
| `tests/l0_scene.py` + 10 个 `test_r*.py` | 合成 macro7 双楼场景、负例注入、R05/R06/R09/R10/R11/R13 专项 |
| `reports/audit_20261214_r2/` | 状态表、attempts、L0/T14/T15 报告、冻结帧表、证据 |

## 复用的旧产物

- 沿用 C01 旋转修复（`d_cam @ R_wc`）与帧内归一化，未从旧主分支重写。
- `reports/audit_20261214_r2/frozen/frames.csv` 复用 T05 的 1451 行冻结结果
  （1175/136/140），仅复制到新目录，未改 split。
- `target50_2048/meshed-poisson.ply` 与 target50 depth/normal 地图只读复用；
  mesh 仅去除 68 个退化面并写入新 PLY，源文件未改。

## 决策记录

DECISIONS.md 新增 A-15…A-25（R01–R13 的触发、前后对比、实测效果与通用性）。
关键决策：

1. 单一类别表，按 ID 查名称；生产入口拒绝缺类/重排/无摘要。
2. 位姿-网格必须先通过 scope 预检；`R_wc.T` 只作诊断，不因命中率高而接受。
3. 真实 COLMAP 网格用拟合的刚体变换进入 `poses_local`；该拟合不是独立控制点，
   R02 仍标 UNVERIFIED。
4. T15 目标点落在游乐场空处，先冻结新楼体参考，不做局部提分辨率。

## 回退

- 代码回退：`git revert 7412670 906638d` 或 `git reset --hard c29302f`（仅在工作树）。
- 数据回退：本轮所有新产物在 `runs/20261214_r2/`（未跟踪）与
  `reports/audit_20261214_r2/`（跟踪）；删除这两个目录即可，源数据未改。
- 旧工作树 `/home/guo/data2/worktrees/3D-Scene-Construct_t01` 与 lab 默认目录未触碰。

## 一条成功证据（原图 → 面号）

frame `DJI_20260730091225_0713.JPG`（gi 1711）→ 全分辨率投影像素
`(5382.2, 1875.4)` → 分割像素 `(672, 234)` 类别 `building` 置信度 `0.4746`
→ 射线最近命中面 **366378**（t=95.8 m）→ 属性 `label_id=1`、`evidence_type=1`
（observed）、`weight_best=0.1495`；同一面在 5/5 帧的投影像素均为 building。
见 `evidence/readback.json`。

## 一条失败证据

目标点 `(-25.8,366.2,-71.2)` → COLMAP 模型投影到 target50 的 11/12 帧内
→ 该像素深度中位数比目标远 36–52 m（中位绝对差 43.45 m）→ 最近网格面
22.11 m → 原图裁剪落在蓝色游乐场。见 `evidence/target_geometry.json`、
`evidence/target_crop_1713.jpg`。

## 剩余风险与进入 T16 的条件

- R02 缺独立控制点；R05 缺真实相机误差表；R10 缺真实续跑一致性；R11 缺全 A
  覆盖复算；R13 缺代表块资源实测。
- T14 全 A 法线未核验（5090 离线）；T15 目标身份未确认。
- 因此**不具备进入 T16 条件**。最小补验范围：
  1) 5090 上线后跑全 A T14 清单并报告法线覆盖率；
  2) 冻结“游乐场旁目标板楼”的独立控制点，重定位目标点；
  3) 用已注册网格重跑 5 帧 L0-C（含屋顶/立面/硬地人工参考）；
  4) 真实分割 clean/resume 各一次，逐帧比 NPZ/JSON/摘要；
  5) 代表块 R13 峰值内存/耗时。
