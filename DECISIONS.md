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

## 审计整改（2026-12-13 起）

| # | 触发问题/现象 | 调整前 → 调整后 | 实测效果 | 通用性 |
|---|---|---|---|---|
| A-1 | C01 修复只存在于 Mac `e0cfab0`，lab 默认 `3b9fc1b` 仍用 `dirs @ Rc.T`；两端实际入口不一致 | 从 `3b9fc1b` 建 `audit/t01` 工作树，合入 `497013c`（`dirs @ R_wc`）；默认目录不动 | 修复版旋转单测/e2e `ALL_PASS`；旧文件作负例 wall `[0,0]` 按预期失败 | [通用规则]（位姿约定） |
| A-2 | `common.load_config` 只有读 YAML，缺少运行覆盖、未知键拒绝、原子 run_meta；`gate3_vote` 顶层导入 Open3D、读 `/proc`、保留未用 `ray_w/ray_h` 与面中心 | 新增 `resolve_run`/`write_run_meta`/`memory_rss_mb`；`gate3_vote` 延迟导入 Open3D、启动写 run_meta、移除未用变量；默认配置删除未用 ray_w/ray_h | `tests/test_run_config.py` ALL_PASS；C01 旋转测试仍 ALL_PASS；`pipeline/selftest.py` 仍因旧邻接顺序 FAIL，留待 T03 | [通用规则]（配置/入口） |
| A-3 | `pipeline/selftest.py` 把邻接方向写死为 `[[0,1]]`，把历史属性路径当默认值且缺失时 SKIP，导致真实入口无法作为回归门 | 邻接按无向边排序后比较；ATTR_PATH 改为必填，缺失直接 FAIL/exit 2；保留旋转、去畸变、法向断言 | 无参数 exit 2；合成 attributes ALL_PASS；`tests/test_v4.py` 12/12 PASS；C01 旋转测试 ALL_PASS | [通用规则]（测试入口） |
| A-4 | 旧 `g1_model_io` 只覆盖 4.1 的读法，`gate3_vote`/选帧各自拼位姿和投影，模型 9/11 参数长度与 TXT 名称入口没有统一校验 | 新增 `pipeline/colmap_io.py`：BIN/TXT 读 model、相机模型 0–11 参数表、`K/D`、`C=-Rᵀt`、`project/unproject`；未知模型 ID/名称明确拒绝 | `tests/test_colmap_io.py` ALL_PASS：PINHOLE、非单位旋转往返、OPENCV 8 参数、未知模型拒绝、TXT SIMPLE_PINHOLE | [通用规则]（COLMAP 模型） |
| A-5 | 旧 manifest 生成依赖 prior PKL/旧路径，按尾号拼 split 易错；没有把注册图像和 `global_index/split` 冻结成可回读清单 | 新增 `manifest_io.py` + `freeze_manifest.py`：按 `(flight, filename)`/basename 唯一匹配，拒绝重复索引、空 flight、歧义 basename 和非法 split；输出 `frames.csv`、`split_audit.csv`、`manifest_summary.json` | 真实 A 模型：1451 匹配、0 缺失、1175/136/140；`DJI_20260730085940_0995.JPG`=994 train，`DJI_20260730085941_0996.JPG`=995 val；`tests/test_manifest.py` ALL_PASS | [通用规则]（清单身份） |
| A-6 | 旧抽帧用 10 m 稀疏体素和 34° 圆锥估计覆盖，没有固定的全区/核心区边界；相机与稀疏点仍在模型系，未统一到本地米制 | 新增 `coverage.py` + `coverage_report.py`：Kabsch 转本地、相机地面 footprint、2 m 网格、≥3 train 视角且≥2 方位扇区为 E；固定核心 C（217.3–417.3, −161.6–138.4），输出 `aoi.geojson`、`coverage.csv`、`selected_train.csv` | 真实 A：1451 注册、1175 train；E 258,528 m²；核心 C 58,108/60,000 m²（96.85%）；选中 train 1107；`tests/test_coverage.py` ALL_PASS | [通用规则]（覆盖边界） |
| A-7 | 旧 20 类词表只按集合比较，重排也能通过；没有 `class_id` 和独立验证入口，7 类生产配置缺失 | 新增 `configs/scene_vocab_macro7.json` + `vocab_validate.py`：ID 1–7 固定、0 未知；校验顺序/重复/字段/阈值/空白/版本；`common.class_tables` 优先读 `class_id` | 7 类真实验证 `ok=true`，`tests/test_vocab.py` ALL_PASS；旧 20 类 `class_tables` 仍 1..20 | [通用规则]（词表版本） |
| A-8 | 分割入口固定读旧 20 类；每帧只写 npz，不写框/分数/拒绝原因 JSON；RESUME 跳过 npz 后 summary 缺失已跑帧统计 | `gate3_segment.py` 增加 `SEG_VOCAB_PROFILE=macro7`、兼容 `building` 门控、逐帧 `seg_<gi>.json`；RESUME 从已有 npz/json 回填 boxes/classes/pixels | 3 帧真实 smoke：干净 35.7 s、续跑 13.6 s；npz/JSON/summary 逐项一致；30 帧未跑 | [通用规则]（分割可恢复） |
| A-9 | `gate3_vote` 只读 Terra 分块 OBJ，无法拒绝点云/坏面/重排面序；没有独立 PLY 摘要 | 新增 `mesh_io.py`：BIN/ASCII PLY 三角面加载、退化/越界/非三角拒绝、精确顺序 digest；`gate3_vote.load_region` 支持 `MESH_MANIFEST` 并校验 digest | 合成 PLY 墙地 ALL_PASS；真实 d9 网格 25,646 顶点/50,296 面、digest 成功；旧 OBJ 测试仍 ALL_PASS | [通用规则]（网格入口） |
| A-10 | 旧投票把每个像素权重直接累加到面，近景 500 px 会压过 9 个远景帧；`visible_view_count` 未区分门控前后 | `vote_ops.aggregate_frame` 按每帧每面有效像素归一；新增 `valid_view_count` 与 `classify_evidence`，observed 用有效帧 ≥3、赢家 ≥2；保留旧 visible 字段 | `tests/test_vote_counts.py` ALL_PASS：0.941 vs 1.242、同帧复制不增量、证据 1/2/0；C01 e2e 仍 ALL_PASS | [通用规则]（投票归一） |
| A-11 | 建筑整栋被旧 facade 法向门控拆开；破洞候选按类各自 500 上限，预算不共享；无局部地面估计 | `vote_ops.estimate_local_ground`、`sample_hole_candidates`；macro7 `building` 不硬门控；破洞候选按帧统一去重/限额；输出 `gate_rejections.csv` | `tests/test_surface_rules.py` ALL_PASS：局部地面、1501→467 去重样本、building roof+wall；C01 e2e 仍 ALL_PASS | [通用规则]（建筑门控） |
| A-12 | 平滑有两份实现；同权/邻居顺序可能改变结果；传播会覆盖直接权重，observed 也可能被改 | `vote_ops.smooth_faces` 单实现：每轮快照、只取严格更强邻居、同权最小面号、保护 observed、传播权重单存；`smooth_edge_aware` 保留 6 值兼容包装 | `tests/test_vote_smoothing.py` ALL_PASS：星形/乱序、observed 保护、两轮链、同权 id；`test_v4` 12/12；C01 e2e ALL_PASS | [通用规则]（平滑确定性） |
| A-13 | 空 segmentation 目录时 `gate3_vote` 仍 exit 0，产生空属性；L0 没有统一的入口/回读负面检查 | 空 NPZ 集合改为 `FileNotFoundError`；新增 `tests/test_stage1_e2e.py`：真实入口墙地、属性/拒绝 CSV 回读、缺输入必须非零 | 合成 L0 `ALL_PASS`：labels `[1,1,2,2]`、缺 seg 返回 1；C01/T09/T07 负例仍通过 | [通用规则]（L0 入口） |
| A-14 | 全 A 深度/融合产物只有数量汇报，没有逐图尺寸/有效率/摘要与失败清单；深度文件是否含法线不明确 | 新增 T14 盘点：1451 图逐项核验 photometric/geometric 深度、正值比例、文件大小；`fused.ply`/两档网格 SHA256；明确深度文件不含法线 | 1451/1451，photometric min 0.9566、geometric min 0.2890，失败 0；fused 4,383,146,392 B；未触发新计算 | [仅限本机产物]（Windows 5090） |

| A-15 | R01：分割输出 macro7，投票仍读旧 Gate2 词表并按位置生成 ID（building→facade、hard_ground→glass）；`vocab_validate` 默认用候选词表校验自身 | `common.ClassTable` 成为唯一类别表（ID/名称/prompt/阈值/上限/优先级/rgb/enabled/摘要），分割、投票、导出、调色板共用；投票按 ID 查名称，NPZ 必须带 `classes`+`vocab_sha256`；验证默认对照 `configs/default.yaml` 的独立期望表，同文件自校验直接拒绝 | 85 项 pytest 全通过；合成 macro7 场景逐面标签与真值一致、屋顶与外墙均为 ID1、硬地不上墙、PLY 面色=词表 rgb；缺 6 保 7 与 22 类夹具不错位 | [通用规则]（类别契约） |
| A-16 | R02：网格 PLY 原样读入，摘要只证内容；未声明网格/相机坐标系与变换 | 网格清单强制 `coordinate_frame/units/up_axis/transform`（identity 也要写）+ 摘要；读入应用一次变换；投票前检查相机中心是否在网格 bbox+100 m 内，控制点残差 P50/P90/max 落盘 | 合成场景 checkpoint 残差 0.000 m；缺坐标字段/空摘要/错摘要按预期拒绝；真实网格清单待本轮数据核验 | [通用规则]（坐标绑定） |
| A-17 | R03：投票扫描整个 NPZ 目录、缺位姿跳过、`frames_used` 按目录文件数；分割仍读旧 1107 帧 CSV | 分割与投票读同一份冻结 `frames.csv`（1451，1175/136/140）；投票只消费 train；缺位姿、缺计划帧、多余/跨 split NPZ、重复 global_index、frame/pose 身份不符全部非零失败；输出 planned/matched/read/projected/valid 计数 | 真实清单复算 1451=1175+136+140；g994=0995.JPG train、g995=0996.JPG val；合成场景 5 帧计数一致；跨 split/缺帧/缺位姿/重复 GI 负例全部按预期失败 | [通用规则]（帧身份） |
| A-18 | R04：空结果可成功；可见帧与有效帧混用；置信度/形状未校验；观察计数可能被重复帧放大 | `gate3_vote` 空输入/全未命中/全拒绝/无正权票一律非零并写 `vote_failure.json`；非法标签、非有限/越界置信度、形状不一致入口拒绝；visible/valid/class 计数分开并断言 class≤valid≤visible；observed 仍为有效≥3、赢家≥2、直接权重>0；`selftest.py` 从原始列复算 observed 并拒绝全 unknown | 合成全 unknown、错标签、NaN 置信度、跨 split 负例全部退出非零；正常场景 observed 断言通过 | [通用规则]（证据门槛） |
| A-19 | R05：RADIAL 被当双焦距读、k2 丢失、project/unproject 忽略畸变；未知模型静默套针孔 | `colmap_io` 按 COLMAP 3.12.6 头文件核对 0–11 参数布局；RADIAL/SIMPLE_RADIAL 单焦距；实现径向/Brown/FULL_OPENCV/鱼眼/FOV 正反畸变；THIN_PRISM/RAD_TAN 入口明确 NotImplementedError；每图取自己的相机 | RADIAL (1000,320,240,-0.05,0.01)→f=1000、主点(320,240)、D=[-0.05,0.01]；OPENCV 离轴投影与独立公式 1e-9 一致、反投影往返 1e-8；鱼眼往返 1e-7；未知模型拒绝 | [通用规则]（相机模型） |
| A-20 | R06：二进制面只读第一个属性，遇到面 RGB 会错位；ASCII 声明 4 给 3 仍接受；NaN 顶点漏检；空摘要可绕过 | `mesh_io` 按 header 逐属性消费/跳过，面带 RGB 回读；ASCII 要求 supplied==declared 且 n==3；顶点有限性检查；摘要包含面颜色；清单空摘要拒绝 | 自带二进制面 RGB PLY 往返一致；额外面属性后 RGB 仍对齐；4 声明 3 供给、NaN、截断按预期拒绝；面序变化摘要变化 | [通用规则]（网格 IO） |
| A-21 | R07/R08：破洞候选把筛选数组位置 j 当原图像素，ray 与交点可能不一致；正式流程仍用全局 1% 高程，局部地面只在单测 | 候选全程用 `midx[j]`/`pixel` 取原方向；`GroundGrid`（2 m 栅格、15 m 半径、5% 分位、空洞填充）由正式入口构建；射线两步入地与 3 次迭代；无支持只记 `no_local_ground`；分 candidate/upward/no_ground/behind/oob/valid/sampled/kept 计数 | 合成缺失地面场景：候选 pixel 与原像素一致、`P=C+t·d` 残差<0.05 m、t>0、地面高度在 [-3,0.5]；500 上限与去重单测通过 | [通用规则]（破洞证据） |
| A-22 | R09：每轮重建 `snap_w` 用原始 `w_best`，改标面会用旧直接权重传播 | `smooth_faces` 维护 `cur_w`：未改标=直接权重，改标=与当前标签绑定的传播权重；每轮快照；observed 保护；传播权重单存 | 10-9-8 链：首轮中间面继承标签 1、传播权重 5；第二轮第三个面不会经由旧权重 9 变为标签 1；10-1-2 链弱邻不能翻回 | [通用规则]（平滑权重） |
| A-23 | R11：覆盖只用 train 估计、按相机 yaw 计方向、平面投影忽略畸变、外轮廓丢洞 | `coverage` 分 E_geometry（1451）与 E_semantic（1175 train）；方向用相机中心→格点视线，要求角差≥10°且基线≥3 m，原地旋转不加方向；footprint 用真实畸变；GeoJSON 用 RETR_CCOMP 保留内洞；记录变换残差与地面依据；E 交集+外围=全 E 断言 | 合成 6 个原地旋转+1 个异侧视角：方向数=2；E 分项求和通过；真实 A 全量复算待本机执行 | [通用规则]（覆盖口径） |
| A-24 | R10：RESUME 只看 NPZ 是否存在，错词表/换图/缺 JSON/旧统计会混入 | 缓存必须同时有 npz/json/done 三件；校验 classes、vocab sha、config sha、图像相对路径、源/模型尺寸、npz/json 摘要、status=complete；不满足重算并记录原因；写临时文件后原子替换 | 单测覆盖接受、缺 JSON、换配置、换图、尺寸变化、旧词表六种情况 | [通用规则]（缓存恢复） |
| A-25 | R13：`aggregate_frame` 每帧分配全网格类别矩阵 | 新增 `aggregate_frame_compact`，只返回命中面的紧凑矩阵，调用方散射累加；保留旧函数作对照 | 随机数据与全矩阵实现逐值一致；1,000,000 面仅 3 个命中时分配 (3,8) | [通用规则]（资源） |
| A-26 | ec43ead 反例出现零权伪观测、错检查点未阻断、法线通道错读 | 正权过滤先于计票，校验刚体与检查点、数组形状和词表摘要，修复针孔/FOV、法线平面、宽高、配色和选帧列 | Linux 原 89 项及 10 项新回归共 99 passed。0.001 m 用于数值一致性，不能作为实景精度验收。T16 冻结 | [通用规则] |
| A-27 | R2 的缓存、方向判定、投票与几何复验仍有反例 | 绑定图像和推理摘要，按格点检验视角对，射线按原图宽高分别缩放，移除非流形传播。T14 按参考清单核对，T15 改查全视角与最近表面 | Linux 106 passed，五帧独立复算有效视图计数零差异。详见 reports/audit_20261214_r3。L0-C、全 A T14、T15 未放行 | [通用规则] |
| A-28 | R5-A 交接存在坐标系误标、3×坏面误计、0995 红框角点未核深度、指标缺字节摘要绑定、脚本退出码/Open3D 懒加载污染与手算哈希错配 | 修复 `t15_feature_table.py` 完整精度正逆变换、`a2_depth_windows.py` 对称 `±1 m` 分类、`a2_reprojection.py` 双口径与 `linked==pid` 校验；新增 `marker_depth_audit.py`、`mesh_repair.py` 显式剔除候选与 `topology_location.py`；`a4_metrics.py` 绑定 `input_digests.json` 字节摘要并隔离 Open3D；`a4_c2_full.py` 增逐格方向对门控；`run_dense_checked.sh` 统一接管 `run_roof15/25.sh`；`t14_inventory.py` 补 PIL `im.load()`；大文件归档 `labwire:/home/guo/data2/r5_codex_268dc60.0rcUsdkf` | Linux 130 passed + v4 12 passed；1451 照片跨主机 SHA-256 0 差异；roof15(15/15)/roofsouth25(25/25) 配对 PASS；3 组原坏网格仍被 `load_mesh` 拒绝、显式候选字节可复现并通过 `load_mesh`；`roofsouth25` 西立面 `ge3=0%`；T15/L0-C/4096/全A融合/T16 保持未放行/冻结 | [通用规则]（R5-A 几何诊断与验证） |
| A-29 | 纲领 M1：缺一份"能直接进 `load_mesh`、四面与屋顶主体完整"的真实局部 COLMAP 网格，阶段 1 语义/分栋/Sionna 全线冻结 | 数据驱动选定 L1（东部 3 栋 ~25 m 楼群，高度检测排除 82 m id18；仅 train 340 帧融合，test 0 泄漏、val 43 留出）；5090 复用已核验 1451 张 geometric 深度/法线，`stereo_fusion --input_type geometric` + Poisson d10t10/d9t10，未重跑 PatchMatch；新增 `scratch/m1/{l1_select,m1_validate,m1_metrics}.py` 与 `build_and_fuse.ps1`（检查式执行、拒绝陈旧产物）；结果页 `reports/m1_L1/` | 融合 340 帧 7 min 产出 1.02 GB `fused.ply`；d9t10 原样过 `load_mesh`、d10t10 经 6 退化面显式剔除候选通过（0 NaN/0 非流形）；3/3 楼顶 5 m 带覆盖率 100%、12/12 立面有面（两北立面薄待肉眼）、0 张 35 m+ 悬空面、0 张 >12 m 拉伸面（最大边 5.56 m）；6 张 val 留出叠图生成待肉眼终审；pytest 基线复跑见结果页 | [通用规则]（M1 几何载体） |
| A-30 | 纲领 M2 Step 5：`pipeline/` 只做到 Step 4 逐面语义，无独立大物体拆分；Sionna 导出仍绑旧 20 类/Terra OBJ | 新增 `pipeline/building_instances.py`：屋顶平面核心（\|nz\|>0.5、面积/净高门）→ 8 m 邻近核心合并 → 多源 BFS 图分割切开工桥/贴墙误标体 → 面积/屋顶占比/墙体占比/净高/observed 质量门；车辆连通域+尺寸门；面序以 `face_order_sha1` 绑定投票属性、网格以 manifest digest 绑定；输出对象包（局部网格/源面号/最佳视角叠图）+ `05_instances_overview.png` + `building_index.csv`。配套 `scratch/m2/{m2_inputs,make_sionna_scene,sionna_smoke}.py`：L1 冻结帧子表 + Kabsch manifest（残差 4.7e-13 m）、macro7→ITU 单层子网格 + 水面占位材质 + unknown 保守代理 XML、sionna_rt22 三频冒烟 | 合成场景 3 测试全过（两楼正确分离、全宽桥薄片不产生第三楼、悬空金字塔假屋顶被墙体占比门拒绝、车辆 34 m² 正确成例、face_count/sha1/digest 错配全部非零失败）；Linux 全套 **133 passed**（130+3）；macro7 分割预检 340 帧 0 缺图 | [通用规则]（M2 Step 5 拆分与导出） |
| A-31 | M2 实测发现"L1 屋顶病"：近距正俯视混凝土屋顶被 2D 判为 hard_ground/bare_soil（L1 屋顶 2685 面中 2132 面 hard_ground），L1 三栋楼因此无屋顶核心、不生成独立实例；L0-C 屋顶欠覆盖同病灶 | 四组对照实验全部留档（`reports/m2_L1/roof_disease_evidence.json`）：① v2 词表追加屋顶短语→全局劣化（西侧楼顶 building 635→9/665，observed 61.7%→56.0%，实例 14→1），判 GroundingDINO 标题稀释，**回滚 macro7-v1**；② 140–420 m 远距掠视探针→无检测（unknown 2683/2685）；③ 141–157 m 中距环带探针→机制确认（hard_ground 2132→15、building 596）；④ 采纳增广选帧 340 近距 + 95 环带 = 435 train 帧 → **observed 68.1% / unknown 17.0%（各 +6.4/−5.0pp）**，但近距票数仍压过环带，L1 屋顶未翻盘，如实移交 M3 | 增广版全链交付：投票 73 s、14 楼 + 115 车实例、9 电磁子网格、`A_L1_scene.xml` 8 物体 0 未判定面、**Sionna 三频双链路 PASS**（屋顶对屋顶 28 路径×3 频 + 街面 NLoS 4 路径×3 频，功率随频率单调衰减）；pytest 复跑 133 passed；L1 屋顶修法三选项（提示词 A/B 换不追加 / 3D 高度门 unknown 化 + 几何提议 2D 确认屋顶核心 / 帧配比权重）待 M3 拍板 | [通用规则]（M2 首轮实测与屋顶病档案） |
| A-32 | M3 跨区复跑需要统一遮挡和可恢复的全 A 投票，M2 仅保存胜出类使屋顶误投难以查证 | 先冻结西南 L2（254 近距、59 环带，与 L1 的 435 帧无交集）。`plan_blocks` 按三角形质心分配唯一归属，Open3D 同一场景取全局最近命中，恢复前重新校验照片与三件套、配置、代码和累加器摘要。额外存逐类票权、视图数和网格摘要 | Linux 原 133 项加分块及恢复 2 项共 135 passed。L1 原样重投 435 帧、34 块、302,104,595 命中，原 16 项属性逐值零差异。435 帧断点恢复后 19 项逐值零差异，selftest 通过。全 A 1,175 张 train 预检齐全 | [通用规则] |
| A-33 | M2 高处混凝土面被判地面，且单格最低点可能在屋顶 | 增加独立可撤销的层级推断。局部低分位地面、高度、连通屋面、跨方向实拍立面与多帧建筑票共同约束，逐面无建筑票的冲突回到未知。保存原始属性、面序、位姿变换和区域证据，不改顶点 | L1 原 273336 面中 6930 面改为推断建筑，328 面回到未知。三个历史中心 5 m 圆内第一处无网格和融合点，后两处建筑顶视样本分别由 198/3491、24/3486 增至 3112/3491、3183/3486。这些是标签变化，不代表独立精度。真实 selftest 和 Linux 143 项测试通过 | [通用规则] |
| A-34 | M2 最佳视角仅投质心，前景遮挡可能导致对象没有可用视图，网格栅格行末存在绕接风险 | 按局部地面筛屋面种子，沿用原面积、屋顶、墙体、高度、实拍门槛。改用全局首次相交检查多视角，导出可见几何掩码与轮廓图。候选视角上界搜索避免被遮挡图占名额，修正跨行相接、索引表缺列及位姿绑定 | L1 16 核心通过 15 个建筑体、115 个车辆候选。因遮挡丢失的 v68 在训练帧 3874 找到 837 像素。逐个校验 130/130 包的非空二值掩码、源面索引和训练帧。Linux 147 项通过，真实 selftest 通过 | [通用规则] |
| A-35 | 全 A 历史深度未挂载到 Linux，直接使用全部照片会让留出图参与稠密匹配 | 从历史共享 SfM 拷出仅训练视角的供图与参考图模型。独立目录运行几何一致性 PatchMatch，逐对校验 COLMAP 通道布局、尺寸、SHA、正深度与对应法线，仅接受 geometric 融合 | L2 留下 254 张、排除 1197 张，逐相机中心和朝向变化为 0。原始帧表与配置摘要一致。真实旧样本单图正深度 2368169 像素与有效法线逐一配对。150 项测试通过，未将预检算为重建完成 | [通用规则] |
| A-36 | M3 的 RF 敏感性只有 M2 合成点链路（2 条），且未验证测量航迹；测量 Rx 的 z 与 L1 网格地表不一致 | 新增 `scratch/m3/rf/flight_sensitivity.py`：测量表 dev 拆分、rt_eligible 且在 L1 几何内的秒级点，每频 12 点步进抽样，逐点 Tx 沿航迹、Rx 用各频实测定点，4 个材质减法场景重跑 Sionna；另 `rx_surface_check.py` 对三频 Rx 做地表射线核查，被埋（clearance<0.5 m）时同 XY 抬到地表+1.5 m 并留档 | 1.35/4.9 GHz 实测 Rx 在 L1 网格面下 ~7.19/7.49 m（被埋→0 路径），已抬至 −100.273/−99.81 m，3.2 GHz 原样 +1.66 m；修复后 baseline 11–12/12 点有径、LOS 8–9/12；去木 5–6/12 改路径结构（单点最大 31.2 dB / 231 ns）；去 unknown 代理 2–9/12（单点最大 36.1 dB / 335 ns）；去金属 0/12 全 0；LOS 翻转 0 →《RF 精细建模优先级清单》P1 unknown 代理、P2 植被、P3 车辆维持粗块 | [通用规则]（同场景重测） |
| A-37 | 全 A 语义建模需一块仅 train 的全 A 几何网格；5090 现有全 A 网格是 photometric 基线（含 val/test 全部 1451 帧，且 RUN_SUMMARY 判其不达标）；geometric 深度 1451 张早已就绪但 geometric 融合未跑 | 在 5090 `dense_2048` 工作区写 `fusion.cfg`（仅 1175 train 名单；查 COLMAP 源确认 fusion.cfg 即融合图像清单，日志分母 1451 只是模型总图数），跑 `stereo_fusion --input_type geometric` 13.55 min → 167,833,879 点（4.53 GB），`poisson_mesher` depth 10/9 trim 10；新增 `scratch/m3/mesh_manifest.py` 复用 L1 冻结 colmap→terra_local 矩阵（同一共享 SfM，零重拟合）并做严格 load_mesh 绑定，配 2 项单测 | `fullA/meshed_train_geo_d10t10.ply`：44,256 V / 87,779 F，严格 `load_mesh` 直接 PASS（0 退化面，无需修复），digest `5dd893ba…`；manifest 落 `fullA/mesh_manifest.json`；mesh_manifest 2 项单测在 Linux 通过 | [通用规则]（全 A 几何网格建立） |
| A-38 | 斜拍地面视场被相机中心外扩网格截断 | 保留原 2 m 格点与核心框，按投影包络扩展，边界非空时报错 | 1451 帧 E_geometry 334328→492380 m²，核心 59964 m²，1175 train E_semantic 477816 m²，166 tests passed | [通用规则] |
| A-39 | 旧全 A 合并遗漏完成回执，直接重跑会清空投票目录 | 逐帧核对冻结训练表、模型、三件套哈希，原子发布只读用途的链接目录。新增分块投票入口，L2 须先和 M2 对比，再独立输出屋顶证据与代理场景 | 435+313 套实际缓存预检通过，L1 增广基线 16 个字段完全一致，173 tests passed。L2 与全 A 运行结果另验 | [通用规则] |
| A-40 | 原放置工具假设原型原点贴地、统一朝向和尺度 | 以训练掩膜反投影估计轴向与长度，拟合实测铺装斜面，按审核的源模型上轴和底面等比变换，独立 GLB 回读，不改观测网格 | 候选所在簇 33 辆中 2 辆可试放、31 辆排除，方向仍有 180° 歧义。181 tests passed，生成模型与放置需另验 | [通用规则] |
| A-41 | 原飞行链路方案把两频接收机移到外壳之上，且许多航线不在 L1 样区 | 复用 36 个开发集秒点，回读实测 XYZ，沿水平投影逐链路采样 401 点，记录地形、顶面和首遮挡。全 A 与 L1 使用同一范围 | 3046 行秒表拆分未变，L1→全 A 的完整 XY 支撑 20→36 条。24 条仍有高度冲突，禁止据此宣称信道误差已改善。188 tests passed | [通用规则] |
| A-42 | 全 A 现有网格在 L1 融合点上的距离中位 0.90 m，L1 原云少数远点把 Poisson 边长拉到 1572 m | 限定训练视域加缓冲及标高，按真实点做全局体素去重。新全 A 在共享注册上移除 276 张留出相机，独立 1175 帧深度，2048、20 源、4 轮、12 采样 | 192 tests passed。L1 同 depth10/trim10 仅裁 1205/40549100 点，面数 273336→990661，点面距离中位 0.272→0.111 m，但核心垂直命中降低，需继续对照。全 A 深度计算中 | [通用规则] |
| A-43 | 面数和非空检查无法反映建网细节损失 | 固定原核心框及几何、语义分母，逐格最近垂直交点，报告缺口、命中边长和同批点到面的分位距离。原始融合点只作保真度测量，不充当独立精度 | 194 tests passed。L1 裁剪后核心框命中 91.81%→88.60%，原先超过 1 m 的输入点 8.91%→2.45%，继续独立比较 trim 与深度 | [通用规则] |
| A-44 | 1175 张 2048 深度、法线和图像若同时驻留会超过 31 GB，4 GB 缓存实测反复读入 | 按共享三维点图切分，主视图唯一分配，跨组相机作为邻接上下文。以输入表、位姿、深度法线和程序摘要绑定断点，后续去重再统一建网 | 197 tests passed。全 A 划为 7 组，每组至多 258 张，每主视角保留前 20 个共视邻居中的至少 9 个。L2 已启动重启对照，尚不以计划结果代替实测 | [通用规则] |
| A-45 | 百万级三角面逐行解码和二维边去重开销大，面属性前置会错读 | PLY 按声明顺序校验定长三角形列表、色彩及两种字节序，分批校验面积，完整无向边整数编码计数，保持原退化面门限和摘要 | 201 tests passed，L2/全 A 自检通过。与原实现逐数组核对 3 版产物一致。L2 1426083 面读取 4.952→0.278 秒，8887361 面 1.623 秒，摘要与旧实现一致 | [通用规则] |
| A-46 | L2 原网格剔除 32 个退化面后，转到投票用 float32 坐标仍有 4 个面塌缩，历史导入还会指向另一工作树 | 先按原值、再按实际坐标检查面积，索引、颜色和方向逐项回读，绑定源点云、网格、变换和剔除原因。解析使用当前检出 | 204 tests passed，6 个真实网格均通过，L2 分组融合断点续跑完成，等配置未分组/分组点面距离中位 0.0855/0.0866 m，共有垂直命中格高度差中位 0.011 m，仍有 0.46% 差异超 1 m | [通用规则] |
| A-47 | L2 分组有 235 个共同命中格高度差超过 1 m，历史手工模型也未覆盖全 A | 只读提取历史标签并独立栅格化，保留漏测和歧义，借 3×3 邻域及原始坐标定位差异，审计层不进入建模 | 207 tests passed。235 处中 227 处在高差或缺口边缘。旧版大类仅覆原核心 27036.75/60000 m²，分栋 69 项有历史自动标注，均不能作完整真值 | [通用规则] |
| A-48 | 同源点云距离偏乐观且历史标签无全域真值 | 固定共享位姿，只在同一留出集内取均匀 RootSIFT 特征、双向匹配并检查视差与重投影，按照片和标定哈希恢复；测试集须先锁定选择 | 212 tests passed。首两个验证图对分别通过 200/230、20/49 个匹配，136 张验证图处理中，未启用测试图 | [通用规则] |
| A-49 | 双图匹配可能来自重复窗格、遮挡或运动物体 | 三张及以上独立相机观测三角化，整条拒绝同图冲突、负深度及超限重投影，另存闭环和方向不确定度 | 214 tests passed，136 张验证图共 2176000 个图像特征，首批 30 对通过 2565 个双图候选，尚未把候选计为三维真值 | [通用规则] |
| A-50 | 同域比较不能只报平均距离或只看射线命中，L1 与 L2 的旧 bbox 都按先 x 上下界后 y 上下界存储 | 在固定分母上分别量最近面和每条视线首交点。漏投、提前、穿透分开统计，禁止按候选重新挑点或拟合 | 216 tests passed，真实 L1 加密版自检和对象包已跑通，第 1 个旧锚点周边 5 m 的 18 个检查点仍全部无网格，后续全 A 必须复核 | [通用规则] |
| A-51 | 更正 A-50。L2 筛选时用 xxyy，但 frames.freeze 序列化为 xyxy，首次分析把 L2 扩至框外 | 按各写入器的实际输出解包，增加边界及框外负例，9 版从同一批 10079 个验证点重算，原统计停用 | 217 tests passed。L1 208 点 M2/新 0.1193/0.0498 m，L2 真框 80 点旧/新 0.0865/0.0634 m；L2 252 条视线新网格 214 条在 0.3 m 内。只代表有纹理样本 | [通用规则] |
| A-52 | 对象包通过旧面积门仍可能只含一张面片，或完全由语义推断组成 | 逐包核对源面、原顶点、绕序、语义及观测计数，检查最佳训练图和二值可见掩膜；按有无实拍证据与面数单列 | 220 tests passed，旧全 A、L2、加密 L1 共 537 包回读一致；三组车分别 17/177、11/93、25/149 没有 observed 面，禁止直接按这些数发布汽车保有量 | [通用规则] |
| A-53 | 点面残差无法说明类别是否正确，不能只看屋顶重投影成功的样例 | 分层取 144 个验证点，在陌生于预测结果的双视角照片上由 Codex 先作判读，保留 36 个歧义，再对同一射线检查原始与复核标签，分列错类、缺失和未知 | 223 tests passed。108 个可辨点无人工复核且无水样。L1 范围 36 视线纠偏前后吻合 12→26，L2 范围 40 视线 30→30；旧全 A 同时满足标签与 1 m 首交的仅 78/216，不能作全类精度 | [通用规则] |
| A-54 | 接收机上方的首个交点可能是树冠。直接把它当地面会把接收机抬进空中 | 原坐标与顶面单独保存，下垫面只由周围实拍低矮平地单元插值，检查方向覆盖、近邻距离与离散度，缺支撑时留空 | 226 tests passed。L1 隐去 2625 个地面格后可估计 2594 个，中位偏差 0.057 m，p95 0.403 m。三频接收机估计离地 0.93、1.77、1.55 m，非树下真值 | [通用规则] |
| A-55 | 加密后树冠仍被下方道路大量票数淹没 | 把受支撑地面上方的树冠候选和原网格分开存，分割、色彩、高度与空间一致才提议，保留原 unknown 及全部屋顶候选 | 229 tests passed，L1/L2 提议 23436/14108 面，unknown 数量未变。第一版在 1.35 与 4.9 GHz 接收机上方网格仍错误保留铺装，继续核查 | [通用规则] |
| A-56 | 道路背景占多数时，仅凭树冠票数比例漏掉树下测点。新增抽查时发现照片工具提前加载 Open3D | 树冠种子不变，另列有木本票、无楼票、偏绿且有立体起伏的邻近提议，限制在已有树冠。校验照片工具延迟加载三维依赖 | 231 tests passed。两个树下测点上方从铺装转推断树冠，空旷点不变。100 个边界偏多的验证抽查，49 个可见木本，2 个倾向误判，40 个模糊，9 个无视角，需补训练图复核 | [通用规则] |
| A-57 | 树冠边缘存在背景泄漏，局部起伏与点云颜色不能单独裁决 | 用已绑定的原训练图逐面检查遮挡、局部颜色和方向数。未确认的提议还原原始类别和证据；通过者仅列推断，保存正反图号 | 234 tests passed。L1 32522/40751、L2 18319/23242 得到支持，抽查的 2 个疑似错分均撤回，也撤回 16/49 个肉眼像木本的候选。树下两点仍支持木本，第三处路面未改 | [通用规则] |
| A-58 | 两个树下接收机既有冠顶又有冠底及原路面，不能在其上再叠一层路 | 仅在有树冠及足够地面支撑的网格格子试验推断层，用原始三角形包围盒逐格检验净距，禁止与已有地面相交，基准版不添加 | 236 tests passed，L1 24300 个提议格只保留 7167 格，最小分隔 0.3001 m，3 个接收机脚下均未叠地 | [通用规则] |
| A-59 | 旧导出未在 XML 明确厚度，实验切换还可能误删同材质物体 | 七类映射为互斥层保留源面，未知分低面、高面与近冠层。基准不改几何，车辆删除、树冠减面、同厚玻璃、未知及地面代理分开生成 | 239 tests passed。L1 4549905 个基准面全部回读，Sionna RT 2.2.0 逐层读回 12 层厚度，首条链路重复两次均 5 条有效路径，尚非航迹结论 | [通用规则] |
| A-60 | 旧仿真抬高接收机，以最短时延代替直达路径，没有逐次波动记录 | 按原秒表和 XYZ 核验 36 个开发点，Sionna 逐材质与面数回读，按有效交互判 LoS、记录功率、时延扩展及主路径面号；无路径保留为空 | 243 tests passed。L1 八种场景各 2 个种子共 576 次求解。20 条 XY 完整链路中基准两种子功率差最高 28.69 dB，增加采样复查，不据单次极值下结论 | [通用规则] |
| A-61 | 单次种子的多径漏检会造成异常大差值 | 逐秒、同种子配对，双场景所有重复都有效才比较损耗及 RMS 时延。另列失路、LoS 翻转与种子极差，3 dB 仅作变化量分组 | 246 tests passed。L1 百万采样×3，20 条完整地面投影链路里，玻璃、近冠未知层、删车分别有 5、3、0 条所有种子同向且差值≥3 dB 并且区间不交叠。基准个别种子极差 43.19 dB | [通用规则] |
| A-62 | 高频链路存在很大的种子波动，几何交点、求解路径和对象号需要分开验证 | 增加独立的三百万采样×3，与百万采样×3 合并做更严格复查，逐交互检查所属三角面并单独从 Rx 做几何射线 | 250 tests passed。L1 的 8912 个有源面交互误差均小于 0.1 mm，36 条链路 LoS 复核零冲突。20 条完整链路玻璃 4 条、近冠未知层 1 条、删车和简树均 0 条稳定变化≥3 dB。全局换材质不能归因为单栋增益 | [通用规则] |
| A-63 | 用网格总面数或天空投影当“有效覆盖”会隐藏空洞和未分栋墙面 | 分别报告原实线 C、E、交集、外围和训练语义区，区分无面、无标签、推断和观测，另算三维表面和分栋比例。原始与修正都回算同批验证点 | 252 tests passed。L1 半米格核心 60000 m² 中无面 3931.5、未知 2268.75、观测 42599.75、推断 11200。L1 抽查 12→26/36，L2 为 30/40。试验块不代替全 A | [通用规则] |
| A-64 | 车道和草皮票出现在可信地面上方，不能直接当作地面材质层 | 增加独立高差复核层，限可靠地面上方 3 m 以上的原地表类。树冠需多方位训练照片一致和空间上下文，墙面需有本面建筑票和邻近外墙，其余退回未知 | 255 tests passed。L1 183832 面中补 15002 树冠、1147 建筑，167683 暂未判定。L2 对应 10668、3403、232515。L1 固定 216 射线正确仍 98，错误 34→29，未知 16→21。此版本单独留档，未改主网格 | [通用规则] |
