# 资产盘点清单（第 3 步产出，待确认后才动文件）

## A. 正式主流程（建议归入 pipeline/）
| 现路径 | 职责 | 备注 |
|---|---|---|
| gate0/run_meta.py | 可复现元数据公共模块 | 全管线依赖，建议提为 pipeline/run_meta.py |
| gate1/g1_step1_select_audit.py | Step1 选片+RTK 审计 | 主流程 |
| gate1/g1_db_transplant.py | 3.9.1→4.1 库移植+先验注入 | 主流程（跨版本通用） |
| gate1/g1_extract_match_5090.sh | Step2/3 特征提取+匹配 | 主流程（5090 侧） |
| gate1/g1_routes_410.sh | Step4 双路线求解 | 主流程 |
| gate1/g1_model_io.py | COLMAP 4.1 二进制模型读写 | 公共库 |
| gate1/g1_benchmark.py | Step5 独立对照 | 主流程 |
| gate1/g1_match_graph.py / g1_sparse_export.py / g1_sparse_render.py / g1_feature_stats.py | Step3/5 配套产物 | 主流程 |
| gate2/g2_manifest_fps_sheet.py | 三分清单+FPS+拼图 | 主流程 |
| gate3/g3_step1_frame_select.py | 补丁2 质量抽帧 | 主流程 |
| gate3/g3_step2_segment.py | Grounded-SAM-2 分割 | 主流程 |
| gate3/g3_step3_vote.py | Z-Buffer+投票+证据落盘 | 主流程 |
| gate3/g3_export_poses.py | 位姿导出 | 主流程 |

## B. 临时排查/一次性（建议归入 scratch/ 或保持 gateN 原位归档）
| 现路径 | 性质 |
|---|---|
| gate0/smoke_a/b/c*.py|.sh | Gate0 冒烟（一次性，留档） |
| gate3/g3_seg_test.py | 单帧链路验证（一次性） |
| gate3/g3_rooftop_test.py | 提示词实测（一次性，结论已入 DECISIONS G3-8 待补） |
| gate1/g1_growth_viz.py（在 /tmp，未入库） | 注册过程可视化（可提纯入库） |
| gate0/make_region_candidates.py | Gate0 选区图（一次性，产物已交付） |

## C. 硬编码路径与魔法阈值（应抽进 configs/default.yaml）
### 路径类（全部为绝对路径）
| 位置 | 内容 |
|---|---|
| g1_step1_select_audit.py | PRIOR_PKL、PHOTO_ROOT、G1、OUT、ORIGIN、REGIONS(A/B 块组) |
| g1_db_transplant.py / g1_routes_410.sh / g1_extract_match_5090.sh | G1 产物目录、5090 脚本/库路径 |
| g1_benchmark.py | G1、JZ_DIR、CP_JSON、REGIONS、核心楼清单 |
| g2_manifest_fps_sheet.py | PRIOR_PKL、PHOTO_ROOT、G1、OUT、FLIGHT_ORDER、PER_REGION=15 |
| g3_step1_frame_select.py | G1、G2、OUT、PHOTO_ROOT、VOXEL=10、MIN_PTS=30、TARGET_VIEWS=6、MIN_ANGLE=25、CAP=700、D_MIN=15、D_MAX=420、CONE=34°、增益阈值 40/15 |
| g3_step2_segment.py | HF_HOME、权重路径、GATE/PHOTO/OUT（已 env 化）、SEG_IMG_SIZE=2048、SEG_CHUNK、TH_LARGE=0.50、TH_FINE=0.34、TH_WATER=0.55、面积上限 0.30/0.10、TXT_TH=0.25 |
| g3_step3_vote.py | GATE、TERRA、SEG、OUT、D0=80、RAY_W/H=1024 |
| g3_export_poses.py | G1、G2 |

### 魔法阈值类（已在 DECISIONS 有据，但散落各脚本）
| 参数 | 现值 | 出处 |
|---|---|---|
| 选片缓冲/射线 | 90 m / 350 m / 视锥 +40°外扩 | G1-8 |
| 空三先验协方差 | 0.02/0.02/0.03 m | v2.md §5.2 |
| 空间匹配邻居/距离 | 80 / 300 m | v2.md 第四章 |
| 特征图幅/数量 | 3200 px / 8000 | v2.md 第四章 |
| 体素/最少点/目标视角 | 10 m / 30 点 / 6 视角 | 补丁2 |
| 方位角约束 | ≥25° | 补丁2 |
| 投票权重 | conf·max(0,cos)/(1+(d/80)²) | v2.md 阶段1 Step4 |
| 分割图幅/阈值 | 2048 px / 0.50-0.55-0.34 / 面积上限 0.30-0.10 | G3-2 |
| 视锥半角 | 34° | G3 可见性 |
