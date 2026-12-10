# ablation_roofgate — 输入、命令与产物记录

本目录是 `docs/20261210-commnets.md`（mini-A 屋顶门控修复 + 小类共识对照 + 按 EM 材质体检）的执行记录。
**所有产物都是新增文件；`configs/`、`pipeline/`、`DECISIONS.md`、以及 `pilot_miniA_3d/` 下已有的
`miniA_04_*` 与 `ablation_no_smooth/` 一律未改。**

## 0. 一句话范围

- 区域：mini-A，27 帧，850,876 面，19,227.5 m²。
- 不重跑 2D（GroundingDINO / SAM2），复用 `pilot_miniA_3d/seg/miniA/seg_*.npz` 27 份。
- 只做 3D 投票的规则变体（C / D）与逐帧稀疏票留档；不训练、不微调、不改词表/阈值/area_cap/priority/调色板。

## 1. git 状态（执行时）

- 仓库：`/home/guo/data/南航读博/19.code/3D-Scene-Construct`
- 分支 `main`，HEAD `3b9fc1b9fa1a38053e8bb033699684bb610ee7cc`，`git status` 干净。
- 正式 miniA_04 的 `run_meta.json` 记录 `git_commit = a02f2c6`。
- `git diff --stat a02f2c6..HEAD` 不包含 `pipeline/gate3_vote.py`（只新增 miniA 脚本、报告、cc_audit 导出），
  因此“用 HEAD 的 `gate3_vote.py` 复现 a02f2c6 的投票结果”在代码上成立，实测也成立（见 §5）。

## 2. 输入文件与 sha256

| 用途 | 路径 | sha256 |
|---|---|---|
| 网格 | `pilot_miniA_3d/terra/MINIA/MINIA.obj` | `aa39faf0e29ae140ab0c903d143980e2d926d78846c826892c7a5ba19d29fe5e` |
| 词表（实际使用） | `pilot_miniA_3d/gate/gate2/01_scene_vocab.json`（= `configs/01_scene_vocab_v4.json`） | `a6d446de75584d624f455893fd22a4520dddf73b6427935d5c0eb15ca8e4469a` |
| 位姿（实际使用） | `pilot_miniA_3d/gate/gate3/poses_local.json`（27 帧） | `6da94b0aeadec211b911dcaf886ac4ef5c3e2f9c72eb3662fe4ddb14e075372c` |
| 2D 分割 | `pilot_miniA_3d/seg/miniA/seg_*.npz` × 27 | 见 §6 清单 |
| 基线属性（A） | `pilot_miniA_3d/miniA_04_mesh_attributes.npz` | `92e86a083fc29b53458342c81e370225ee29efd79f68e7a069573b6186cef4bb` |
| 关闭平滑（B） | `pilot_miniA_3d/ablation_no_smooth/miniA_04_mesh_attributes.npz` | `6a265ee4af2c04686f00bd9cc984fad0c02d0ebaabe338c70fbedd1259aec8af` |
| 面顺序 | `face_order_sha1` | `e93402ba101bced0e72b0e4170440f15dd19b07e` |

注意两个“同名词表”不是同一份：

- `stage1_sem/gate2/01_scene_vocab.json` sha `a767ec1c…`（20 类，v3 风格，无 `layer` 字段）
- `pilot_miniA_3d/gate/gate2/01_scene_vocab.json` sha `a6d446de…`（20 类，v4，含 `layer/parent_class_id`）

两者**类名、class_id 顺序、default_em_material、priority、area_cap、threshold 完全相同**，
差别只在 `layer/phrases/parent_class_id` 等元数据；`gate3_vote.py` 只用 label 顺序，所以这份差异不影响投票，
但必须在环境变量里显式指向 `pilot_miniA_3d/gate`。

## 3. 环境变量（所有变体统一）

```bash
REPO="/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R="$REPO/reports/pilot_miniA_3d/ablation_roofgate"
PILOT="/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"
export PYTHONPATH="$REPO/pipeline"
export GATE_DIR="$PILOT/gate"        # 读 gate3/poses_local.json、gate3/need_blocks.txt、gate2/01_scene_vocab.json
export TERRA_DIR="$PILOT/terra"      # 读 MINIA/MINIA.obj
export SEG_OUT="$PILOT/seg"          # 读 miniA/seg_*.npz
export VOTE_REGIONS=miniA
```

解释器：`/home/guo/data/rt_venvs/gt_seg/bin/python`（Python 3.12.3，numpy 2.5.4，open3d 0.20.0，无 scipy）。

## 4. 变体定义（`scripts/vote_variant.py`）

`scripts/vote_variant.py` 是 `pipeline/gate3_vote.py` 的副本，**默认参数下逐字节复现基线 A**
（`sha256` 与 A 相同，已验证两次）。它只增加了环境变量开关，默认值全部保持原行为：

| 变量 | 默认 | 作用 |
|---|---|---|
| `GATE_ANY_CLASSES` | 空 | 列入的类**取消法向门控**（水平/竖直都收）。C/D 用 `building_facade_concrete` |
| `GATE_HEIGHT_CLASSES` | 空 | 列入的类改用“法线+相对局部地面高度”门控：竖直面照旧，非竖直面需高出局部地面 ≥ `GATE_HEIGHT_MIN_M`。C2/C2D 用 `building_facade_concrete` |
| `GATE_HEIGHT_MIN_M` | 20.0 | 上面的高度阈值（米）。C2 实测 6–30 m 对屋顶/地面结果不敏感 |
| `GROUND_CELL_M` | 2.0 | 局部地面栅格边长（米） |
| `SMOOTH_ROUNDS` | 2 | 末尾保边平滑轮数；0 = 关闭 |
| `MIN_CLASS_FRAMES` | 0（关） | 小类“至少 N 个不同帧各自投成该类”才允许当选，否则置 unknown(0) |
| `MIN_CLASS_FRAMES_CLASSES` | 六个小类 | `car,pedestrian_bridge,traffic_utility_pole,street_lamp,metal_fence_railing,construction_site_fence` |
| `MIN_FRAMES_MODE` | `post` | `pre` = argmax 后、平滑前执行；`post` = 平滑后最终标签执行；`both` |
| `SPARSE_OUT` | 空 | 写 `vote_sparse.npz`（逐帧逐面逐类聚合） |

变体：

- **A**：基线（原始规则 + 2 轮平滑），直接引用已有 `miniA_04_mesh_attributes.npz`。
- **B**：关闭平滑（已有 `ablation_no_smooth/`，本次仅用于校验）。
- **C**：`GATE_ANY_CLASSES=building_facade_concrete`，`SMOOTH_ROUNDS=2`。
- **C_nosmooth**：同上，`SMOOTH_ROUNDS=0`。
- **D**：C + `MIN_CLASS_FRAMES=2 MIN_FRAMES_MODE=post`。
- **D_nosmooth**：C + 同上但 `SMOOTH_ROUNDS=0`（此时 post 与 pre 等价）。
- **D_pre**：C + `MIN_CLASS_FRAMES=2 MIN_FRAMES_MODE=pre`（诊断：平滑会把被删的小类重新写回多少）。
- **C2**：`GATE_HEIGHT_CLASSES=building_facade_concrete GATE_HEIGHT_MIN_M=20`，`SMOOTH_ROUNDS=2`（相对局部地面高度）。
- **C2_h06 / C2_h10 / C2_h30**：C2 的阈值敏感性（6/10/30 m）。
- **C2D**：C2 + `MIN_CLASS_FRAMES=2 MIN_FRAMES_MODE=post`；**C2D_pre**：同上但 `post→pre`。

局部地面实现（`vote_variant.py::local_ground()`）：2 m 栅格取面心 z 最小 → 空栅格邻居填充 → 3×3 中值
→ 半径 25 m 最小值滤波。mini-A 估计范围 `-110.70…-109.59 m`，p1–p99 起伏 **1.08 m**。

命令（逐个执行，每个 15.4–15.6 s）：

```bash
PY=/home/guo/data/rt_venvs/gt_seg/bin/python
S="$R/scripts/vote_variant.py"
env VOTE_OUT="$R/ablation_C"            GATE_ANY_CLASSES=building_facade_concrete SMOOTH_ROUNDS=2 $PY "$S"
env VOTE_OUT="$R/ablation_C/nosmooth"   GATE_ANY_CLASSES=building_facade_concrete SMOOTH_ROUNDS=0 $PY "$S"
env VOTE_OUT="$R/ablation_D"            GATE_ANY_CLASSES=building_facade_concrete SMOOTH_ROUNDS=2 \
    MIN_CLASS_FRAMES=2 MIN_FRAMES_MODE=post $PY "$S"
env VOTE_OUT="$R/ablation_D/nosmooth"   GATE_ANY_CLASSES=building_facade_concrete SMOOTH_ROUNDS=0 \
    MIN_CLASS_FRAMES=2 MIN_FRAMES_MODE=post $PY "$S"
env VOTE_OUT="$R/ablation_D/pre_smooth" GATE_ANY_CLASSES=building_facade_concrete SMOOTH_ROUNDS=2 \
    MIN_CLASS_FRAMES=2 MIN_FRAMES_MODE=pre  $PY "$S"
```

## 5. 校验结果

1. **基线复现（阶段 0）**：用 `pipeline/gate3_vote.py` + 上表输入重跑，输出 npz 与 A **sha256 完全相同**
   （`92e86a08…`），`label_id / evidence_type / smoothed / confidence / visible_view_count /
   class_view_count / weight_best` 逐面差异均为 **0**，两轮 flips `[207,181, 93,942]` 一致，
   `normal_gate_rejected_votes` 七类计数逐项一致（building 2,758,406）。→ 基线 A 复现通过。
2. **变体脚本默认等价**：`scripts/vote_variant.py` 不设任何开关运行，npz sha 与 A 相同。
3. **稀疏票复现**（阶段 1）：

   | 指标 | 结果 |
   |---|---|
   | 行数（frame × face × class 聚合） | 3,421,483（accepted 2,026,651 / rejected 1,394,832） |
   | 文件 | `sparse_votes/vote_sparse.npz`，**53 MB** |
   | 用 accepted 权重重算 argmax vs B（平滑前） | **0 面不一致** |
   | `class_view_count` vs B | **0 面不一致** |
   | `weight_best` 最大绝对差 | 5.96e-04（float32 累加顺序差异） |
   | `confidence` 最大绝对差 | 2.9e-07 |
   | 七类法向拒票逐类复核 | 全部一致（含 building 2,758,406） |

   细节见 `sparse_votes/verify_sparse.json`。

## 6. 已保存 / 未保存

**已保存**

- 每个变体的 `*_04_mesh_attributes.npz`（含 `label_id/confidence/visible_view_count/class_view_count/
  evidence_type/smoothed/weight_best`；D 系列额外 `demoted_class_id`）、semantic/evidence PLY、stats/face_stats。
- 逐帧稀疏票：`frame_id, face_id, class_id, n_px, w_sum, conf_mean, dist_mean, cos_mean,
  u0/u1/v0/v1（该面该类在本帧的像素包围盒）, u_rep/v_rep（最大权像素）, gate_rejected`。
- 全部分析表（`material_summary/*.csv`、`ablation_C/*.csv`、`ablation_D/*.csv`）。
- 7 张固定视角对比图（`ablation_C/views/`、`ablation_D/views/`）+ `views_meta.json`（相机参数）。

**未保存（不要回推）**

- 2D 阶段每个候选框的 `score / class_id / mask` 与仲裁结果：`seg_*.npz` 只存了
  `label_map / conf_map / parent_class_map / parent_instance_map`，没有候选级明细。
  因此“某像素为什么是 car 而不是 building”只能到“priority 更高”这一层，无法定位到具体框。
- 每根射线的原始记录（未降采样）：本次只存**聚合到 (frame, face, class)** 的行。
  单根射线的 conf/距离/入射角分布没有保存。
- 平滑前的 A 逐面标签：A 只存了平滑后的 `label_id` 和 `smoothed` 标志；平滑前口径用 B（已证明
  对 B 施加同一平滑可逐面复现 A）。
- `gate3_vote.py` 的破洞候选本次全部为 0，未做进一步分析（与本次问题无关）。

## 7. 脚本清单

| 脚本 | 作用 |
|---|---|
| `scripts/vote_variant.py` | 变体投票 + 稀疏票落盘（默认参数 = 基线） |
| `scripts/verify_sparse.py` | 用稀疏票重算 argmax / class_view_count / 拒票数并与 B 比对 |
| `scripts/analyze_variants.py` | 类别、证据、分组、转移、材质汇总表 |
| `scripts/analyze_risk.py` | C 的“楼脚/地面被吸成建筑”距离分带（1 m 栅格膨胀，无 scipy） |
| `scripts/height_bands.py` | 不看法线的纯高度分带复核（屋顶/低层） |
| `scripts/render_variants.py` | 固定视角 A\|C\|diff 与 A\|C\|D\|diff 渲染（gate3_vote 调色板） |
| `scripts/analyze_c2.py` | C2/C2D 的分组、阈值敏感性、屋顶构成、楼脚、类别、材质、转移表 |
| `scripts/probe_sionna.py` / `probe_sionna2.py` | Sionna 2.2.0 材质回退实测（7 个最小场景） |
| `scripts/make_eval_set.py` | 350 面分层抽样 + 审核卡 + 空白标注表 |

## 8. 随机性

- 投票、统计、渲染全部确定性；无随机初始化。
- 阶段 5 抽样已生成：`eval_set/`，350 面 = 7 层 × 50，层内面积加权系统抽样的随机起点来自
  `numpy.random.default_rng(20261210)`；面片选择与卡片生成全部确定性。
