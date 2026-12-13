# T01–T15 execution report

## 结论

T01、T02、T03 已在隔离工作树 `audit/t01` 完成并提交；lab 默认目录 `main@3b9fc1b` 和 Mac 审阅分支均未修改，未推送、未合并。

- 起点：`3b9fc1b`
- 工作树：`/home/guo/data2/worktrees/3D-Scene-Construct_t01`
- 分支：`audit/t01`
- 最新提交：`d0f03e6`
- Python：`/home/guo/data/rt_venvs/gt_seg/bin/python` 3.12.3

## 提交

| 提交 | 内容 |
|---|---|
| `e562f00` | 合入 C01：`dirs @ R_wc`，并加入旋转回归测试 |
| `38ee711` | T01 `baseline.json` / `baseline_diff.md` |
| `f325d8c` | T02 `resolve_run` / `write_run_meta` / `memory_rss_mb`，`gate3_vote` 延迟导入 Open3D、启动写 run_meta，移除未用 `ray_w/ray_h` 和面中心 |
| `d0f03e6` | T03 `pipeline/selftest.py` 邻接规范化、ATTR_PATH 必填、缺失即 FAIL |
| `3f54333` | T04 `pipeline/colmap_io.py` + `tests/test_colmap_io.py`：BIN/TXT 模型、K/D、C=-Rᵀt、project/unproject |
| `2b27aab` | T05 `pipeline/manifest_io.py` + `freeze_manifest.py`：真实 A 模型 1451 匹配、1175/136/140，产出 `frames.csv` / `split_audit.csv` |
| `c5c90ab` | T06 `coverage.py` + `coverage_report.py`：Kabsch 本地化、2 m 覆盖网格、核心 C、E 与 `selected_train.csv` |
| `f8870cb` | T07 `scene_vocab_macro7.json` + `vocab_validate.py`：7 类 ID 1–7、严格顺序/字段/阈值校验 |
| `3b01535` | T08 `gate3_segment.py` macro7 profile、逐帧 JSON、RESUME 统计回填；3 帧真实 smoke |
| `f37b56c` | T09 `mesh_io.py`：三角 PLY 校验/digest；`gate3_vote` 支持 `MESH_MANIFEST` |
| `85375cf` | T10 `vote_ops.aggregate_frame` / `classify_evidence`，帧内归一、`valid_view_count`、observed 门槛 |
| `7087d5b` | T11 局部地面、共享破洞预算、`gate_rejections.csv`、macro7 building 不硬门控 |
| `10e4375` | T12 确定性 `smooth_faces`、observed 保护、`propagated_weight`、旧 6 值包装 |
| `41211dc` | T13 空 seg 必须非零；L0 真实入口/属性回读；`L0_acceptance.md` |
| `8b7ba98` | T14 全 A 1451 深度清单、fused/网格 SHA256；失败 0 |
| `914e551` | T15 目标楼 70 m 裁剪：d9 4 分量、d10 6 分量，L1 不通过 |

## 验证结果

| 命令 | 结果 |
|---|---|
| `python tests/test_run_config.py` | `ALL_PASS` |
| `python tests/test_gate3_vote_rotation.py` | `ALL_PASS`（wall=1, floor=2） |
| `python pipeline/selftest.py /tmp/t03_attr.npz` | `ALL_PASS`（合成 attributes，3 面） |
| `python pipeline/selftest.py`（无参数） | 按预期 exit 2，提示缺少 ATTR_PATH |
| `python tests/test_v4.py` | **12/12 PASS** |
| `python tests/test_colmap_io.py` | `ALL_PASS`：PINHOLE、非单位旋转往返、OPENCV、未知模型拒绝、TXT |
| `python tests/test_manifest.py` | `ALL_PASS`：1451 冻结、重复索引、歧义 basename、空 flight/非法 split、缺失/多余 |
| 真实 A 清单冻结 | `frames=1451`、`missing=0`、`1175/136/140`；g0995=994 train，g0996=995 val |
| `python tests/test_coverage.py` | `ALL_PASS`：核心面积、E、相机背后无 footprint、方位扇区 |
| 真实 A 覆盖冻结 | E 258,528 m²；核心 C 58,108/60,000 m²（96.85%）；选中 train 1107 |
| `python tests/test_vocab.py` | `ALL_PASS`：macro7、重复/重排、字段错误、无水词表、旧 20 类 |
| macro7 校验报告 | `ok=true`，expected IDs `[1..7]` |
| T08 3 帧 smoke | 干净 35.7 s、续跑 13.6 s；npz/JSON/summary 一致；类别 building/hard_ground/woody_vegetation/grass/bare_soil |
| `python tests/test_mesh_io.py` | `ALL_PASS`：ASCII/BIN、面序 digest、点云/非三角/坏索引/退化拒绝 |
| `python tests/test_gate3_ply_region.py` | `ALL_PASS`；真实 d9 网格 25,646/50,296 加载成功 |
| `python tests/test_vote_counts.py` | `ALL_PASS`：近远权重 0.941 vs 1.242、复制像素不增量、证据 1/2/0 |
| `python tests/test_surface_rules.py` | `ALL_PASS`：局部地面、1501→467 去重候选、building roof+wall |
| `python tests/test_vote_smoothing.py` | `ALL_PASS`：星形/乱序、observed 保护、两轮链、同权 id、传播权重 |
| `python tests/test_stage1_e2e.py` | `ALL_PASS`：墙地 `[1,1,2,2]`、属性回读、缺 seg 返回非零 |
| T14 全 A 产物盘点 | 1451/1451；photometric min 0.9566；geometric min 0.2890；失败 0 |
| T15 目标楼 70 m | d9 324/515/4 分量；d10 1312/2294/6 分量；不启动扩展 |
| 旧 `dirs @ Rc.T` 负例 | 按预期 FAIL：wall `[0,0]`，全部射线 miss |
| `git diff --check` | 通过 |

## 已验证的行为

- C01：生产 helper 返回 `d_cam @ R_wc`；旧转置作为负例被捕获。
- T02：显式配置路径 > `GATE_CONFIG` > 默认；未知覆盖键 `KeyError`；`write_run_meta` 原子写入且只在显式调用时创建目录；`gate3_vote` 导入不再加载 Open3D。
- T03：邻接按无向边规范化比较；属性文件缺失不再 SKIP；`tests/test_v4.py` 真实 12 项通过。

## 未完成 / 风险

- T02 只改了 `gate3_vote`；`gate3_segment` 仍在模块顶层导入 torch/transformers/sam2，尚未完成“模型导入移入入口”。
- `pipeline/selftest.py` 只有一条共享边样例；T03 的“无向边数量与重复边”覆盖仍可在 T04/T13 扩展。
- 所有测试使用合成数据；尚未用真实 A 区相机模型、真实 NPZ 或真实网格验收。
- 当前 photometric 全 A 网格仍不能进入逐面投票；与本整改无关。

## 下一步

T16：L1 真实投票与单体提取。固定网格、帧和七类掩码，做聚合方式与帧计数消融；以可信建筑面为种子分栋，核验同栋多视角同号、邻楼不串号；几何不通过时只记录阻塞，不强行投票。
