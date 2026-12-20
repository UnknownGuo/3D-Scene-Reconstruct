# DECISIONS.md — 决策与踩坑账本（Gate 0 → Gate 3 进行中）

> 用途：沉淀本轮所有关键参数调整、方案妥协与 Bug 修复。每条标注 [通用规则]（跨场景成立）或
> [仅限溧水特例]（换场景需重验）。新增条目追加到对应闸门小节末尾，不删旧条目。

## Gate 0（环境冒烟）

| # | 触发问题/现象 | 调整前 → 调整后 | 实测效果 | 通用性 |
|---|---|---|---|---|
| G0-1 | WSL twin 的 /tmp 会被 systemd tmpfiles 在会话间清空（含运行中产物） | /tmp 工作目录 → /home/twin 持久目录 + 即时镜像 /mnt/d | 冒烟产物不再丢失 | [通用规则]（凡 WSL2+systemd） |
| G0-2 | COLMAP 4.x CLI 选项与 3.9.1 大量改名（--SiftExtraction.use_gpu→--FeatureExtraction.use_gpu、max_num_features 回到 SiftExtraction 段、--SiftMatching.use_gpu→--FeatureMatching.use_gpu） | 按 4.x 实查 -h 逐条改名 | 消除 "unrecognised option" 崩溃 | [通用规则] |
| G0-3 | lab-colmap Docker 写宿主机文件属主 root | 每步一次性新目录 / 显式 docker --user 1000:1000 | 规避属主冲突 | [通用规则]（凡 docker 跑法） |
| G0-4 | Windows cmd 吃单引号/重定向/方括号，Mac→5090 的 wsl bash -c 命令被截断 | 全部改双引号包裹 + 避免方括号/反斜杠；长脚本走 labwire 暂存→管道直灌 | 传输/执行 100% 成功 | [通用规则]（该中转路径） |
| G0-5 | GDINO post_process 漏传 target_sizes → 框停留在 0~1 归一化坐标，SAM 掩码变角落碎片（IoU 0.21） | 补 target_sizes=[(H,W)] | IoU 0.91~0.95 | [通用规则] |
| G0-6 | `import sam2` 缺失；transformers 原生 Sam2* 不能替代图像分割 | twin/labwire 各装官方 SAM-2 1.0（SAM2_BUILD_CUDA=0 即可跑图像预测） | 图像掩码链路打通 | [环境特例] |
| G0-7 | 实测 COLMAP 4.1 输出位姿为 **+z_cam 前向**约定（中心 C=-Mᵀt 对先验 5cm，x_cam=M(X-C)、z>0 在视，内部重投影 10.5px 验证） | 全管线按 +z 前向书写；可见性 forward=+R[2,:] | 投影/视线一致 | [通用规则]（待跨版本复核） |
| G0-8 | labwire→5090 无免密 ssh（Permission denied publickey） | Mac 作中转管道（内容不落 Mac 盘）+ 字节校验 | 传输可用；用户决定暂不修免密 | [环境特例] |
| G0-9 | 5090 Windows 桌面程序群占 GPU（最高 32.1/32.6GB、利用率 100%） | 重 GPU 分割迁 labwire 3060；5090 只跑 CPU 密集投票 | 分割不被挤爆 | [环境特例] |

## Gate 1（并行支线空三）

| # | 触发问题/现象 | 调整前 → 调整后 | 实测效果 | 通用性 |
|---|---|---|---|---|
| G1-1 | 3.9.1 库无 pose_priors 表；4.1 结构新增 rigs/frames/frame_data | 自写 g1_db_transplant.py：按 4.1 schema 移植全部特征/匹配 + 注入 RTK 先验 | 1451/2062 先验全注入，双路线 100% 注册 | [通用规则]（3.9.1↔4.1 跨版本） |
| G1-2 | 增量 mapper 与其他命令并发开同一 SQLite 库 → "database is locked" 互崩 | global_mapper 用库副本；路线间 .lock_* 锁 + .skip_* 外部接管标记 | 并行双链稳定 | [通用规则] |
| G1-3 | 增量 mapper 后期 BA 随模型增长变重（B 区 2062 图 9h15m@24核） | 求解按"每块 ≤1500 图"分块策略（用户待最终确认）；提速空间在切分而非硬件 | 5090 16.1s/图 vs labwire 12.6s/图（打平） | [通用规则] |
| G1-4 | pose_prior_mapper 的先验 std 不响应（0.02→0.002 无差异） | 认定为"标架/尺度锚定+末段对齐"机制，不再当强约束调参 | 位置精度由独立基准判定 | [通用规则]（COLMAP 4.1 行为，待源码复核） |
| G1-5 | 评测 kabsch 写成 H=(M)ᵀ(P)（应 H=(P)ᵀM），配准出带反射的组合，精度虚假报 5.23m | 改标准 Umeyama（尺度=1） | 恢复真实 0.051m | [通用规则] |
| G1-6 | 4.1 cameras.bin 布局 = cid(u32) mid(u32) w(u64) h(u64) params(按模型定长)；points3D 轨迹条目=8B；OPENCV 8 参无 k3 | g1_model_io 按新布局重写 | 解析全对 | [通用规则]（4.1 格式） |
| G1-7 | 坐标链旋转合成顺序写反（R@Rm 应为 Rm@Rᵀ） | 修正 | 模型 vs v7 姿态差 0.88°→**0.37°**；cp_reproj 与 ~2.8° 云台偏置自洽 | [通用规则] |
| G1-8 | 选片只看相机中心会丢外拍立面视角 | 位置缓冲 90m + 中心视射线 [0,350]m 命中判定 | A 1451 / B 2062 张全立面覆盖 | [通用规则] |
| G1-9 | 控制点基准继承云台 ~2.8° 系统偏置（冻结报告自述"不能当绝对精度证明"） | 降级为"旧链自洽性检查"；绝对精度靠 v7 位姿(3.6~11.8cm/0.37°)+LiDAR(垂直基准) | 报告口径更诚实 | [仅限溧水特例]（数据链成因） |
| G1-10 | LiDAR 暴力最近邻 O(N×M) 天荒地老 | 2m 网格索引（脚下+8邻格） | 620 亿次→百万次，秒级 | [通用规则] |
| G1-11 | 关键参数定版：先验协方差 0.02/0.02/0.03；空间匹配 80 邻居/300m；max_image_size 3200；max_num_features 8000 | 按方案 §5.2 与 v2.md 执行 | Gate1 全部达标 | [通用规则] |
| G1-12 | 分区定义：A=c8r3,c8r4,c8r5,c9r4；B=c4r4,c5r3,c5r4,c5r5（各+1圈缓冲跑空三） | 写进 step1 脚本 | 两区独立成品 | [仅限溧水特例] |

## Gate 2（词表）

| # | 触发问题/现象 | 调整前 → 调整后 | 实测效果 | 通用性 |
|---|---|---|---|---|
| G2-1 | FPS 抽样只按 xy 会漏俯仰差异 | 采样空间 (x,y,6×pitch) | 纳迪尔/斜拍都被代表 | [通用规则] |
| G2-2 | 30 张单图文件名循环尾值 bug（29 张误写 g2467，第 30 张 global_index=2467 本就正确） | 按 global_index 重写 29 条 thumb 路径 | 可溯源 | [通用规则] |
| G2-3 | 词表 v2.1 定版：玻璃幕墙单列；自行车道并入沥青；屋顶结构合并（细分保留为阶段2 目标） | 见 01_scene_vocab.json v2.1 changelog | 20 类，互斥 | [通用规则] |

## Gate 3（分割/投票，进行中）

| # | 触发问题/现象 | 调整前 → 调整后 | 实测效果 | 通用性 |
|---|---|---|---|---|
| G3-1 | GDINO 手动 half() 引发混精度 RuntimeError | torch.autocast("cuda", fp16) | fp16 提速不崩 | [通用规则] |
| G3-2 | 纳迪尔帧 GDINO 把半幅画面框成一个大目标，SAM 掩码吞掉楼间道路 | 按类分阈值（大尺度 0.50/水面 0.55/精细 0.34）+ 掩码面积上限（大尺度 ≤30%、水面/精细 ≤10% 画幅） | 巨块消失 | [通用规则]（开放词表+纳迪尔） |
| G3-3 | 3060 12GB 上 CHUNK=6 fp16 CUDA OOM（尚余 1GB 时申请 1.83GB） | CHUNK=3 + PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True（待重发） | 待验证 | [环境特例] |
| G3-4 | labwire 投票 OOM（31GB 机扛不住 15M 面邻接） | 投票统一在 5090（128GB）跑；A 区 seg npz 传 5090 | 待执行 | [环境特例] |
| G3-5 | tee 管道缓冲吞状态回显 → 状态误判 | 显式状态簿文件（B_pipeline_status.log 等） | 链路状态可查 | [通用规则] |
| G3-6 | 运行中编辑脚本 → bash 续读偏移语法错误 | 改脚本前先确认无运行中进程；或用产物守卫+锁 | 已规避 | [通用规则] |
| G3-7 | WSL 会话结束杀死 nohup 子进程 | 长任务用"保持连接的后台 ssh"承载 + **Windows 侧 PowerShell 看门狗**（systemd 重启杀不到） | 5090 B 区分割存活保障 | [通用规则] |
| G3-8 | trimesh 5.2.2 解析 124MB OBJ 撑到 29GB RSS（240 倍膨胀），31GB 机必 OOM | 自写 numpy 瘦解析器（253MB，120 倍改善）+ 边键排序法自实现面邻接；v 行判断需 startswith("v ")（防 vt/vn） | 单块 253MB，双票可在 31GB 机并行 | [通用规则] |

| G3-9 | 词表 prompt/threshold/area_cap/priority 拆在代码覆盖表里，漏了 rooftop | v2.2 把 20 类四项全部写入 `01_scene_vocab.json`；rooftop 改设备短词、glass 改 `glass curtain wall`、bridge 改 `pedestrian overpass`；road/ground 阈值降到 0.30~0.40、面积上限 85% | 分割脚本直接读 JSON，不再有“覆盖表数量对、对象错” | [通用规则]（开放词表） |
| G3-10 | 单通道 label_map 后画覆盖先画；conf_map 取 max 导致错标继承高置信度 | 改为“类别优先级 + 分数”仲裁；置信度跟随最终标签，不再 max | 屋顶/玻璃不再无条件覆盖建筑；错标不再继承高分 | [通用规则]（多类掩码融合） |
| G3-11 | qc10 叠图用 2048 原图 + 框坐标 /2 + 过滤前随机色 | 叠图只用最终 lm_s（1024）+ 固定类别调色板 + 正确缩放 + BG/Top5 占比；另存 box-only 图 | 自查图与交付标签一致 | [通用规则]（语义质检） |
| G3-12 | face_adjacency_lean 返回顶点 ID，邻接对 a==b，平滑 0 次 | 用 `tri=repeat(arange(Nf),3)` 返回面 ID；平滑同步 evi/conf/smoothed | A 翻转 1,964,669 面（两轮 1,644,669+325,188）、B 翻转 3,292,077 面；有色 unknown=0 | [通用规则]（网格处理） |
| G3-13 | W 用 float16；confidence/visible_view_count 算完丢弃 | W float32；新增 `04_mesh_attributes.npz`（label/confidence/visible/class_view/evidence/smoothed/weight） | 属性面数==PLY 面数；逐面可审计 | [通用规则]（证据落盘） |
| G3-14 | 投票射线忽略 k1/k2/p1/p2；竖墙可被投成屋顶/玻璃 | `cv2.undistortPoints` 去畸变；屋顶/地面只收 |nz|>0.45、立面/玻璃只收 |nz|<0.75 | A 法向门控拒绝 rooftop 3,487,787 票、glass 1,860,290 票；去畸变中心校验通过 | [通用规则]（针孔+畸变） |
| G3-15 | 破洞候选只判单帧 ~hit，71% 越界 | 内边界（去掉 20m 边带）+ 不朝天 + 0.5m 体素≥2 帧；输出分解 CSV | A glass 原始 4,705,504 px，oob 3,748,038（79.6%），valid 957,466；最终 kept 709 个体素；water 124,607 全部 oob，valid=0 | [通用规则]（补丁1） |
| G3-16 | 抽帧清晰度只统计不过滤；固定补最清晰 200 张 | 清晰度阈值=max(MIN_SHARP,P10)；定点补 0 视角体素 + 两两方位角<25° 体素 | 待重跑覆盖率统计 | [通用规则]（补丁2） |
| G3-17 | 无 8K 裁剪；纳迪尔大片掩码被 30% 上限整块删 | 8K 细构件裁剪分支（可选）、2×2 重叠切片检测（可选）、按类面积上限 | 6 帧试跑：A BG 34.8%、B BG 51.8%（无切片时 81%/81%） | [通用规则]（补丁2+小目标） |

| G2-4 | VLM 词表 prompt 散落在代码覆盖表；fps thumb 残留 g2467；配置硬编码 | 新增 `configs/vocab_system_prompt.md` v3.0（部件 prompt 禁 building/house/structure、禁单字泛词）；20 类写入 prompt/threshold/area_cap/priority/default_em_material/is_composite；`pipeline/gate2_vocab.py` 硬规则校验并冻结；fps 29 条 thumb 修复；配置进 `configs/default.yaml` | 校验 PASS、0 warning；词表 v3.0 冻结 | [通用规则]（开放词表 VLM） |
| G3-18 | Gate3 代码散落 gate3/，常量硬编码 | 主流程提纯到 `pipeline/`：gate3_segment / gate3_vote / gate3_frame_select / gate3_pilot30；路径/阈值/门控/破洞参数全部读 `configs/default.yaml` | 旧 gate3/ 保留归档；pilot 用 pipeline 跑通 | [通用规则]（工程治理） |
| G3-19 | 面积上限一刀切；建筑近景/道路被误杀 | 按用户规范：地面 0.85、建筑 0.35、玻璃 0.15、屋顶 0.06、小目标 0.10；像素归属“优先级+分数”；conf 跟随最终标签 | 2 帧试跑 A BG 38.5%；pilot 2017 道路 40.4% / BG 35.1% | [通用规则]（分割融合） |
| G3-20 | sports_court 0.35/0.85 把道路/绿地整片标成球场 | 0.55/0.10/优先级 5；construction fence 0.40/0.10/优先级 9 | pilot 2017/3937 球场误检消失，道路/草地恢复 | [通用规则]（开放词表误检） |
| G3-21 | 30 张代表图 + 4 个翻车视角需要独立验证 | `pipeline/gate3_pilot30.py --run`：34 图（30 FPS + g1407/g1673/g3101/g3173），2×2 切片 + 全图 + 8K 细构件裁剪；输出 summary + old/new 对比图 | 运行中；产物 `stage1_sem/pilot_30/` | [仅限本轮验收] |

| G3-22 | 建筑上限 0.35 + 具体 facade prompt 会漏涂料住宅，裸土误标外墙 | 单帧调试：`building` 0.50/0.80 使 g1407 building 27.7% / bare 5.8% / BG 29.0%；pilot 30 平均 BG 32.29%、building 16.28%、road 14.60%、glass 0.56%、roof 0.09%；g1673 仍有 23.4% 裸土 | 30 图 pilot 完成；building 0.80 待用户拍板 | [通用规则]（开放词表+近景） |

| G3-23 | flat v3.0 冻结；v4 需要 Adapter 化 + 双层独立落盘 + 层级推理 | 新增 `pipeline/adapters/grounding_sam2.py`、`transforms.py`、`hierarchy_v4.py`、`area.py`、`render_layers.py`、`v4_smoke.py`；v4 词表 phrases/area_range；parent/part maps + part_parent_instance_map | 2 帧 smoke 完成；链路 PASS | [通用规则]（层级语义） |
| G3-24 | `face_adjacency_lean` 用 `repeat` 导致边/面错位（tile 方向） | 改为 `np.tile(arange(nf),3)` edge-major；新增精确单测 | 9/9 单测 PASS；共享边/孤立面/指定面平滑均通过 | [通用规则]（网格邻接） |
| G3-25 | v4 2 帧 smoke：parent BG 58.9/45.2%，比 flat v3 略升；部件层 1.18/3.94%；父实例 3881/1942 碎片化 | 记录为 PARTIAL：链路 PASS、错标改善 PARTIAL、迁移 NOT_VERIFIED；等拍板再跑 30 帧 | 未跑 30/593/3D | [仅限本轮] |

| G3-26 | 主 v4 glass 仅 `glass curtain wall`，住宅窗召回可能不足 | 建 `configs/01_scene_vocab_v4_window_exp.json`：补 `glass window`/`residential window`，阈值 0.50；**仅独立实验，不进入主 smoke/30 帧** | 主 smoke 仍使用 71316d4 词表，SHA256 记录在 v4_smoke_report | [仅限实验] |

| G3-27 | v4 部件裁剪硬编码单一 building 父类；碎屑放大送入 GDINO；细长父实例被压扁 | 第二级按词表所有 `parent_class_id` 动态分组；<400 px 碎屑跳过 8K 裁剪；长宽比>2.5 沿长边切 2 段重叠；8K recheck 合并进 parent 池参与去重/仲裁/实例绑定 | 非建筑双父类 Mock E2E PASS；g3173 parent raw57→dedup46→crop4/6，recheck 5/5/15,649 px；g3101 93→62→crop6/7，recheck 0 | [通用规则]（层级分割） |
| G3-28 | 渲染/测试自比较永真；双高度只测固定像素框；跨机路径缺失会 FAIL | renderer 重读 counts.csv 与 npz bincount 逐类比对；新增世界坐标平面 z=10/20 投影测试（面积 10.0/10.0，比 1.0）；seg_summary/schema_diff 缺路径 SKIP | 11/11 单测 PASS | [通用规则]（测试可信性） |

## 方案级决策（用户拍板记录）

| # | 决策 | 通用性 |
|---|---|---|
| D-1 | 照片三分：i%10==0 冻结 / ==5 验证 / 其余建模；本轮空三照片全量参与位姿 → 按 v2补丁4 声明为"对语义编辑留出" | [通用规则] |
| D-2 | 正式底座：路线 A（增量式，先验全程在场、点更密）；路线 B 存档交叉验证 | [通用规则] |
| D-3 | VLM 角色由执行 Agent 多模态直读承担，无外部 API | [通用规则] |
| D-4 | 小验证区 A+B 先行，全城后铺（每块 ≤1500 图，待确认） | [通用规则] |
| D-5 | 19 号楼 11cm 偏差：不补飞，记录"照片数据不足（60 张全侧拍）" | [仅限溧水特例] |
| D-6 | 免密 ssh 暂不修，Mac 中转 | [环境特例] |
| D-7 | 5090 转正范围收缩：仅"提特征+匹配"；求解不转正（实测打平） | [通用规则] |

## 跨场景通用粗模（水库 / 村庄农田 / B 区，T01–T13，2026-12-19 交付）

| # | 触发问题/现象 | 调整前 → 调整后 | 实测效果 | 通用性 |
|---|---|---|---|---|
| X1 | PatchMatch 在水面/田垄/瓦阵上产生自洽但错误的深度，反向投影标注被整体击穿（反投影残差 ~15 m 而轴向比值仍 1.000） | 深度反投影定位 → **正向投影融合点查掩膜，深度只作 ±3 m 遮挡否决** | 三地点标注率 51–71%，幻觉深度不再污染 | [通用规则] |
| X2 | 平坦地面（城区/农田）被几何低平面检测误判为大水体 | 平面检测即水体 → **语义覆盖率门（body 需水掩膜 ≥30%）+ 建筑类互斥否决 + <100 m² 无证据簇降可关闭占位层** | B 区 3 个假水 body 全拦，38 小斑全入占位层；水库主水面 6.9 万格无损 | [通用规则] |
| X3 | 语义锚点是黑名单制，漏检建筑的未标注屋顶点把 DTM 抬到屋顶高度（楼高出现负值） | 只靠语义黑名单 → **加环形中位数几何护栏（锚点高于 5 m 环形中位 2.5 m 剔除）+ 建筑地面取足迹外环** | 楼高中位 0.7→6.8 m，B 区高层（P90 54.8 m）还原 | [通用规则] |
| X4 | 建筑按外接矩形建体块吞掉楼间道路，视觉核验不通过 | bbox 拉伸 → **足迹逐格建模 + 裙边墙；楼栋在高点子集重聚类拆低层立面点造成的粘连** | B 区 74 栋逐栋可分、道路可见 | [通用规则] |
| X5 | 单场景标定的 GDINO 阈值不迁移：村屋/板楼在 1600 px 斜视图得分 0.30–0.46 卡死冻结阈 0.45 | 阈值照搬 → **升级阶梯：局部 2× 细查 → 通用提示词替换 → 跨场景证据重标定**（一次一项、三地统一、同批对照） | 建筑 0→1475 框（村庄），木本 16→24 树 | [通用规则] |
| X6 | 树缺检不一定是漏检：水库/B 区样块内 z>3 m 点仅 214 个 | 改阈值/换模型 → **先查该区域融合云高度分布再定性** | 定性为目标不存在，避免无效重标定 | [通用规则] |
| X7 | 车轮悬空（B 区 17 辆 >0.5 m）通不过 S1 验收 | 放任 → **P5 贴地 + 记录 snap_m** | 三地 hover ≤0.15 m | [通用规则] |
| X8 | pycolmap 4.2.1 `incremental_mapping(input_path=…)` 无视输入位姿自建新系（留出照定位偏 300 m） | 续建 mapper → **手工 PnP：keypoints→matches→冻结模型 3D 轨迹→`estimate_and_refine_absolute_pose`，位姿读数走已验证文本路径** | 三地 25/25 解出位姿，可信子集 P50 1.1–8.7 m | [通用规则]（pycolmap 4.x） |
| X9 | lab-5090 的 ssh 落在 cmd.exe：内联单引号被拆碎、scp 目标目录不存在即断 | bash -c 嵌套引号 → **cmd mkdir + scp D:/ 路径 + bash 脚本文件**；exe 调用一律 `< /dev/null`；常驻用 schtasks | 桥接三地稠密全程自动化；一次 CUDA 挂死 taskkill 后断点续跑成功 | [环境特例]（Blackwell 另见挂死记录） |
| X10 | 无头 Blender 5.2：workbench 不吃 viewport FLAT 设置；EEVEE 自发光把色板当线性值二次提亮（0.24 渲成 0.53） | workbench → **EEVEE + Emission 材质 + 色板 sRGB→线性（^2.2）+ view_transform Standard** | 渲染色与七类色板逐值一致 | [通用规则]（Blender 4/5 无头） |
| X11 | 下游脚本硬编码 run 目录名（t07_r3→t07_r4）路径错配静默"成功" | 手改 → **版本切换前 grep 全部 run id** | 消除串轮 | [通用规则] |
| X12 | DBSCAN >1 M 点超时；对已子采样标签数组再 [::step] 造成布尔长度不匹配崩溃 | 全量聚类 → **子采样拟合 + cKDTree 映射回全量；改标签数组时核对长度语义** | B 区 150 万建筑点秒级聚类 | [通用规则] |

## 2026-12-20　室外粗模代码发布

- [通用规则] 触发问题为旧版跨场景目录没有后续 V5 系列和任意测区的命令行入口。新增独立的 `reconstruction/`，保留旧目录与原判定。将主机路径改为环境参数，提供从源码生成界面模板及栅格库的脚本。运行签名覆盖新环境脚本，换版后使用新批次。
- 在隔离检出副本中，初始化与第二次初始化均成功。默认 165 项 outdoor 和 19 项 V5 测试通过，包括 24 张合成航片的重复索引。用本地只读基准另跑 22 项 RC5 与 9 项 V5p 测试，均通过。核对 8 套车辆模板、分割环境和本地模型文件。
- 用现有装配数据重导出工业区、葡萄园、Plymouth，分别为 75、28、983 个 Blender 对象。重开后核对可见数、移动另存、接地检查与原结果一致。此次未重跑原片到稠密重建，未做独立精度验收。未纳入私有划分、照片、权重、车辆网格、成品和运行日志。

## 2026-12-20　整区粗模与分阶段几何代码

- [通用规则] 需要复用已配准的上游输入。增加 `reconstruction/coarse/` 的整区装配入口、示例配置、C++ 光栅化与 Python 测试，Blender 可执行文件及运行目录可单独配置。原始产品和真实配置保留在本地。
- [通用规则] 各版保留输入绑定与阶段检查。A 区 V2、V3 和浏览层仍依赖原批次。第一版 16 项测试和第二版 21 项测试均通过。用 Blender 5.0.1 复开五份既有模型副本，核对文件摘要、对象数、三角面数和隔离编辑，对象数依次为 1997、2101、2329、2526、2822。本次未重新生成全区成果或改动原验收结论。
