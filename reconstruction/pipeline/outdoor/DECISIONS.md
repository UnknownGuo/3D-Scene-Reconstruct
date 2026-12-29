# Outdoor 主线决策记录

本记录仅列 LoD1 到 LoD2.2 主线本轮的改动与合成复验。

- [通用规则] 大网格逐面转字符串会放大内存。用水面编码复现异常后，允许按共享字典直接传一维整数数组，负数、越界和错误形状仍拒绝。编码和既有焊接交付测试通过。

- [通用规则] 从已复开场景生成冻结交换件，按三角面核对地形、水体、岸线和各类实体。单列未交付候选，保留车辆部件、原型和树干树冠的关联。20 项合成桥接测试通过，涵盖新旧读回格式和修改回执等负例。

- [通用规则] 抽取平面竞争、多跨、拱顶、退台、多翼四坡及既有平面重拟合和屋顶凸起。接触块只在候选副本上合并，保留底部和材质关联，核对门廊切片与两种精度体积。10 项合成候选测试通过，含接触、间隙和穿插反例。增加 LoD2.2 几何依赖清单。

- [通用规则] 逐栋固定点样、建模视角、遮挡与深度覆盖，验证共面、自交、支撑、墙脚和证据归属。新增占水统计覆盖 Outdoor 的推断和占位水面并保留来源。10 项合成测试通过，包括投影、无证据、自由空间、遮挡和两种地形对角线。
- [通用规则] 仅核对尺寸会漏掉焦距变化。用同尺寸不同焦距的合成相机复现后，将去畸变稀疏模型纳入回执，绑定深度与融合输入。旧粗模入口保留兼容，新整景评审要求完整相机回执。相机与深度相关回归通过。
- [通用规则] 统一相机和点云的局部米制原点，以相同观测域比较新旧屋顶。每栋保留全部尝试和原因，逐栋筛选后用双精度及单精度重放跨栋碰撞，拒绝时沿用原网格。晋级、回退、空台账、传感器改动、碰撞与判定规则等 9 项合成回归通过。
- [通用规则] 新增整景停止点，复用原航片到结构修订调度，依次生成交换件、晋级台账及双端输出。3 项 CLI 用例检查冷启动命令路由与目录隔离。Blender 4.3.2 实际写入、复开合成粗模后，3 组结构检查点经 Bash 入口与 Sionna RT 2.2.1 加载、双频整车移除及最终复开通过。未跑航片稠密重建。
- [通用规则] 从归档中继续抽取下包络、谷线、局部补面、保边和拱顶肩线等 15 种候选，复用同一栋的观测与分区。在原墙脚和檐口上接合，无法保持净空时拒绝。候选生成共 23 种模式，18 项生成测试与 331 项 Outdoor 合成回归通过。
- [通用规则] 可选路径回归在 3.5 GHz 用实际求解器检查直达、建筑拐角及接收点 0.25 毫米微扰。合成晋级和回退各有两条有效拐角绕射路径，扰动后仍各两条，无建筑只核对直达。此检查不代替实景 A6。
- [通用规则] 去掉候选生成器对评审模块的反向依赖和未使用的清单参数。原屋面真实分组与粗糙度比较由评审端统一执行，每栋只算一次，比较原始基准。生成、评审、晋级和联调用例 37 项通过。
- [通用规则] 几何支持曾把合成例中的 12 个占位或未知标签全部覆盖。评审后保留原弱证据，四类面数分别记录，新增负例和相关回归通过。
- [通用规则] 并发改动已晋级楼体的原文件时，单查清单无法发现原网格变化。用合成例复现后在封存前复核全部底座网格摘要，有改动时不发布替换件。评审与晋级相关 21 项测试通过。
- [通用规则] 将原晋级常数按单位集中声明，随代码摘要、模式清单和依赖版本写入私有 run_meta.json。开始稠密重建前检查自交后端。333 项 Outdoor 与 19 项 V5 回归通过，三组实际双端合成联测已复核运行记录摘要和传播结果。
- [通用规则] 更新航片直通与独立装配的运行说明，区分原始航片依赖、冻结输入与合成联测范围。核查两份文档的 38 处本地链接及整景命令帮助。

- [通用规则] 替换同地形的树冠后，旧决定仍会放行新增 0.25 m³ 侵入。装配时核对原交换记录、三份输入回执与坐标摘要，评审结束时复查继承对象原文件。替换、缺失及评审中途修改的三项负例均已转绿。

- [通用规则] 合成车轮与车身的 1 nm 间隙在单精度下消失，原逐件核验未发现组合自交。整车与分件都按保存时的三角化和精度复查，原始几何保持不变。车辆转换四项测试通过。

- [通用规则] 损坏的名义尺寸与零占地在两份资产摘要正确时仍会进入摆位。生产转换以仓库目录核对车型全集、生产清单摘要、原始和闭合模板摘要、尺寸及占地，允许闭合库有额外非目标车型。七项转换回归通过，含名义尺寸与外廓不同的合法案例。

- [通用规则] 无新姿态时轮高残差仍为 ±0.19 m，原逻辑已清除异常原因。保留未解异常，只有新姿态的四点残差和双对角误差均满足既有 road.contact_m 才清除。六项测试通过，摆位搜索与判据数值未变。

- [通用规则] 四个接触点均准确时，合成轮胎仍可 4/4 局部穿地 15 mm。新增全胎面投影裁剪与覆盖诊断，复开网格和焊接网格共用算法，未识别轮胎和缺测保留分母。八项新测试通过，晋级、回退、无建筑三个 Blender 与 Sionna RT 合成联测均覆盖 8/8 个轮胎，前两组拐角绕射在扰动前后均为 2 条。尚未运行实景。

- [通用规则] 零匹配先写成功凭证会使重跑直接进入空三。匹配有效后才落盘，恢复时拒绝旧零值和异常计数。零匹配连续两次、有效复用、中断重试与阶段回执共 13 项通过。

- [通用规则] 首目录偏移错误会漏掉相机信息，非法坐标曾标为有效。按 TIFF 字节序检查目录和子目录，统一 XMP 与 EXIF 坐标有效性并记录来源。大小端 JPEG、无效位置、回退和相关回归 39 项通过。

- [通用规则] 同块 NaN 曾掩盖 3 m 顶点漂移。复开逐块核验坐标、矩阵和位移，配对复验拒绝旧凭证及无效最大值，保留原 0.5 mm 上限。16 项单测通过，真实 Blender 合成件正常复开，单独漂移、单独 NaN 与组合异常全部拒绝。

- [通用规则] PLY 头交换 XYZ 后旧凭证仍可通过。读写共用属性布局，读取前核对计数和文件长度，随后核验坐标及三角索引。物体和地形改序、改类型、截短及追加字节都被拒绝，双端相关回归 25 项通过。

- [通用规则] 只检查原片也曾读取无关模型版本。inspect 只绑定索引依赖，同批晋级后锁定生产版本并保留原索引凭证。最小部署实跑 8 张合成照片，变更无关模型仍复用，需模型的流程缺件时拒绝。相关回归 44 项通过。

- [通用规则] 中断后可能为已修改的语义帧重新签认，类别关闭后仍检测且错位编号能参与投票。按帧独立记录并复核摘要、输入和维度，检测、位图、ADE 共用固定七类编号，禁用通道保持为零。语义及关联 32 项、V5 19 项和 RC5 合成 15 项通过。

- [通用规则] 原水域守卫会接受高出水面约 4 m 的一致岸样及不完整水域记录。复用原岸水高差约束，并在筛选前后逐水域核对编号、水位、湿格数和总数。旧错误正例保留为反例，432 格投票回读和水域相关 52 项通过。

- [通用规则] 完整语义清单的类别计数被改动时，直接续跑仍可能接受。复用前从已校验掩膜重算逐帧和总计，两类异常均拒绝，缓存、预取及帧台账 26 项通过。

- [通用规则] 岸高范围与水位距离约束曾分别写在投票和回读两处。共用原有 0.45 m 和 0.52 m 定义，比较方式不变。水域 52 项回归通过。

- [通用规则] 双端读回成功时，轮胎仍可能穿地或悬空。A5 车辆接地子项单列四点与整胎证据，绑定 LoD1 交换和双端清单，异常件保留供复核。64 项相关测试通过，真实双端合成件下移 0.25 m 与上移 0.50 m 各 8/8 轮异常，接地均判失败。

## CP01 · 复核与选型

[通用规则] 同输入复核中，原 512 个测试方法全部保留，增加 46 个。实物几何未变仍能出现回执误判。按阶段区分缓存、签名、物理重建和验收。保留原始 ID、检测失败、回退原因和全部样本。下表为候选与验证成本，选型须以本项目实测为准。这里只记录参考设计，未引入新依赖，许可证仅指上游主体。

|问题|选择与成本|比较路径和暂缓原因|
|---|---|---|
|恢复、模板和来源|沿用 [Python 原子替换](https://docs.python.org/3.12/library/os.html#os.replace)（PSF）与 [SQLite 只读查询](https://docs.python.org/3.12/library/sqlite3.html#how-to-work-with-sqlite-uris)（SQLite 为公有领域）。追加明细取完整终态、绑定字节和帧，额外成本为顺序读取。|[DVC](https://dvc.org/doc/user-guide/pipelines/defining-pipelines)（Apache-2.0）和 [Snakemake](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html)（MIT）能管理文件依赖。迁移现有两种回执、离线包和 GPU 锁的成本较高，且不能替代物理量校验。|
|帧索引和稠密数据|保留 [COLMAP 深度及一致性格式](https://colmap.github.io/format.html) 与 [匹配表](https://colmap.github.io/database.html)（BSD-3-Clause）。在已有网格上保留实际观测层和可见帧，先核内存与跨层歧义。|[Open3D TSDF](https://www.open3d.org/docs/release/tutorial/t_reconstruction_system/integration.html)（MIT）需要额外体素存储及融合，以局部面检验为候选，不能自动取代逐帧取证。|
|语义与格式|[NumPy](https://numpy.org/doc/stable/reference/generated/numpy.iinfo.html)（BSD-3-Clause）校验真实值域、计数和掩膜像素。沿用原帧角色与现有编码。|[COCO 掩码接口](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/mask.py)（BSD 系列）提供压缩与面积计算。更换编码须迁移旧包及坐标顺序，先比较等价性。|
|水体隔离|[SciPy 连通分量](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html) 与 [受限传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)（BSD-3-Clause）可对去阻后的湿格分体。新增整图标签和逐体证据计算。|[OpenCV 连通分量](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html)（4.5 以上 Apache-2.0）也支持四邻，替换时须对齐输入编码、连通定义及编号顺序。|
|岸墙、壳体及交集|优先 [Shapely 节点化](https://shapely.readthedocs.io/en/stable/reference/shapely.node.html)（BSD-3-Clause，GEOS 另计）和 [Manifold](https://github.com/elalish/manifold)（Apache-2.0），复算体积、退化和来源。|[CGAL](https://doc.cgal.org/latest/Polygon_mesh_processing/index.html) 的精确几何可作复核。不同包采用 GPL、LGPL 或商业许可，新增原生部署与链接前须分别核对。|
|屋顶与回退|[SciPy 有界最小二乘](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)（BSD-3-Clause）候选含两端点及水平脊。以实际三角网复验，保留原候选和原晋级门槛。|[roofer](https://github.com/3DBAG/roofer)（GPL-3.0）需适配输入、证据和提交协议。[直骨架](https://doc.cgal.org/latest/Straight_skeleton_2/index.html) 不直接约束实测脊高。|
|交付与实物|[Blender](https://www.blender.org/about/license/)（GPL-2.0-or-later）在独立进程复开，逐层检查世界坐标和实际编辑效果。[Sionna RT](https://github.com/NVlabs/sionna-rt)（Apache-2.0）按原设置求解，代价为逐站射线时间。|[Mitsuba](https://mitsuba.readthedocs.io/en/stable/src/api_reference.html)（BSD 系列）适合几何遮挡和位置检查，单独求交不能证明无线电路径存在。|
|模块边界|[Python AST](https://docs.python.org/3/library/ast.html) 及 [graphlib](https://docs.python.org/3/library/graphlib.html)（PSF）便于离线检查导入边，动态导入另行冷启验证。|[Import Linter](https://github.com/import-linter/import-linter)（BSD-2-Clause）可声明分层限制，启用前需处理单文件分发和历史入口。|

## E1 · 匹配、深度与融合的复用边界

[通用规则] #27、#28、#78、#79、#82、S-05。重复运行只认能复核的任务身份、输入与完成记录。缺签的历史数据可保留核查，不能以更新回执的方式获得跳步资格。

- 匹配库坚持使用 [COLMAP 两张匹配表](https://colmap.github.io/database.html)（BSD-3-Clause）和 [SQLite 文件协议](https://sqlite.org/wal.html)（公有领域），数据库关闭、无未归并日志时才启用 [immutable](https://www.sqlite.org/uri.html)。匹配对的整数类型、对应关系、计数与数据库字节都要复核。保留原有 15 个内点的统计口径。另一方案是运行时备份活动库，增加存储和快照一致性成本，且与独占批次模型不符。
- 采用 [Python 标准库](https://docs.python.org/3/library/hashlib.html)（PSF）逐项校验，原生和映射发布共用验收函数。对照 [DVC](https://dvc.org/doc/user-guide/project-structure/internal-files)（Apache-2.0）与 [Snakemake](https://snakemake.readthedocs.io/en/stable/executing/cli.html)（MIT），当前引入完整工作流会额外迁移锁、外部命令及历史批次。现有固定前缀对照和全量运行方式不变，代价是发布前后增加顺序读。实测完整暂存核验可达分钟级，不能只查文件大小或修改时间。
- 生产流程可通过 [pathlib](https://docs.python.org/3/library/pathlib.html)（PSF）逐级核对结构、地面或水面变体共享的同景父目录。验证整组直连输入与末端实物，不能单靠目标文件同名、规范化路径或字节相同。Linux [openat2](https://man7.org/linux/man-pages/man2/openat2.2.html) 可约束内核查找，但需要平台适配，单独禁用符号链接会误拒合法交接。本次假设独占批次，未提供对抗并发恶意文件替换的事务隔离。
- 日志采用最后一次任务的确认状态，外层和直接入口都检查执行返回码、参数、程序与输入。映射控制要求输入、探针、重复结果和输出一一一致。沿用原融合算法、物理单位、帧角色、缓存选择和验收阈值，旧记录没有完整证明时明确报错。
- E1e-M1 按 [pathlib 的直接链接读取](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path.readlink)（PSF）逐级复核。声明父级或部分共享都触发整组校验。只比较三个相机目录的同一性不能排除点云和回执被单独更换。
- E1e-M2。核对 [COLMAP 3.12.6 的清单生成](https://github.com/colmap/colmap/blob/3.12.6/src/colmap/image/undistortion.cc)与[实际融合读取](https://github.com/colmap/colmap/blob/3.12.6/src/colmap/mvs/fusion.cc)（BSD-3-Clause）。实际进程在缺一帧时仍可能成功。仅比较前后摘要会接受从开始就错误的清单，纯集合又会丢失重复信息。全量入口共用唯一注册帧和有重复计数的排序校验，允许起始顺序不同。新回执同时保存原始字节摘要，旧回执只可证明现时集合。代价为线性读和排序，不修改求解器。限帧探针始终独立。

## E2 · 数值范围和交付复开

[通用规则] S-02、S-03、S-04、#238、#240、#243、#244。深度文件按 [COLMAP 混合格式](https://colmap.github.io/format.html#depth-and-normal-maps)（BSD-3-Clause）从实际头尾位置计算载荷长度。图像、计数、三角索引和分组在强制转换前用 [NumPy 整数范围](https://numpy.org/doc/stable/reference/generated/numpy.iinfo.html)（BSD-3-Clause）校验。投票为 uint16，面号与标签为有符号 int32。盲目扩容会改变已有交换格式。

[通用规则] 缺省频率与无效频率有不同含义。没有可移除对象时明确记录不适用，其余载入和物理检查仍执行。复开 [Blender 视图层](https://docs.blender.org/api/current/bpy.types.ViewLayer.html)（GPL-2.0-or-later）后先激活依赖图，再检查编辑层、证据层和渲染层的世界坐标。只比较数据块或矩阵近似值会漏掉长基线上的微小比例变化。代价是多层顶点读回。保留原误差上限和严格布尔标记，不把合成场景的注入量作为参数。

## E3 · 观测来源、掩膜和近面裁剪

[通用规则] #298。按 EXIF 拍摄、EXIF 文件时间、设备 XMP 的顺序取有效值，保留原文字、来源和时钟基准。对照 [Adobe 的 XMP 字段](https://developer.adobe.com/xmp/docs/xmp-namespaces/xmp/)和 [Python 时间解析](https://docs.python.org/3/library/datetime.html#datetime.datetime.fromisoformat)（PSF），没有偏移时不推断时区。旧帧身份、去重和测试角色先冻结，之后重排。混合时钟只允许按各自表读数排，不能宣称已对齐绝对时间。

[通用规则] #43、#83。沿用 [SAM 2](https://github.com/facebookresearch/sam2/blob/main/sam2/automatic_mask_generator.py)（Apache-2.0）和现有整帧配置，按前景真像素统计，不按框或裁窗估面积。参考 [COCO 掩膜面积](https://github.com/cocodataset/cocoapi/blob/master/common/maskApi.c)（BSD），维持现有位图编码以免换格式。超限保留检测和拒绝原因，不能用于投票。重读核验已登记字节、帧名、侧账及类别计数，历史不合规缓存拒绝使用。

[通用规则] #44。遵循 [OpenGL 齐次裁剪规则](https://registry.khronos.org/OpenGL/specs/gl/glspec46.core.pdf)并对照 [PBRT 三角网格](https://www.pbr-book.org/4ed/Shapes/Triangle_Meshes)的原始图元和重心坐标。使用共享的 C 裁剪实现，复用两种 CPU 光栅入口，保留各自原有深度单位和近面。未引入 GPU 图形上下文或 PBRT 运行时。增加跨面时的局部剖分计算，避免丢弃整个相交三角形。

## E4 · 诊断分母和确定性配对

[通用规则] #259、#260、#261。对照 [COLMAP 注册图像语义](https://colmap.github.io/format.html)（BSD-3-Clause），每轮保留模型总数、缺帧身份、计划对齐关系和空计划原因。使用 [Python 严格配对](https://docs.python.org/3.12/library/functions.html#zip)（PSF）核对对应项，避免静默截短。输出按方法分列，保留早期末轮结果作对照。历史材料缺签时标记 legacy，不得说成当时已签名。

[通用规则] #262。比较 [SciPy 线性指派](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) 和 [NetworkX 最大权匹配](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.matching.max_weight_matching.html)（均 BSD-3-Clause）。现有任务是稠密二分指派，按稳定 ID 排序后保留原代价矩阵，实现行序无关。没有叠加可能改变近似并列最优解的微小偏置，也没有引入一般图匹配的对象和依赖开销。对跨求解器或跨版本的同优选择不作承诺。

## CP02 联调 · 从外层入口复核产物

[通用规则] E1f-M1、E3f-M3/M4、CP02-S1。对照 [DVC 的产物状态](https://dvc.org/doc/command-reference/status)（Apache-2.0）和 [Snakemake 的重跑触发条件](https://snakemake.readthedocs.io/en/stable/executing/cli.html)（MIT），沿用现有有向依赖与 [Python 文件摘要](https://docs.python.org/3/library/hashlib.html)（PSF）。移植两套调度器会引入双重缓存，故在直接入口与外层复用相同的输入、执行及实物核验。付出的代价是重读图像、法线、深度和掩膜。完整观测及逐帧读取均核对实际检测数，已存在的逐帧回执不得与完整批次相悖。

[通用规则] E2f-M1、m1–m3。按 [Sionna RT 的场景对象与编辑接口](https://github.com/NVlabs/sionna-rt/blob/main/src/sionna/rt/scene.py)（Apache-2.0）核对逻辑家族和实际部件，不能只凭清单或只查首选类别。比较 [NumPy 的数组转换](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html)（BSD-3-Clause）与 [Python 有限数判定](https://docs.python.org/3.12/library/math.html#math.isfinite)（PSF），混合序列先检查原值，频率转为目标精度后再次检查。额外扫描只用于外部边界和移除实验。

[通用规则] E3f-M1/M2、m1–m3。对照 [CIPA Exif](https://www.cipa.jp/std/documents/e/DC-X010-2017.pdf) 和 [Pillow 标签表](https://pillow.readthedocs.io/en/stable/_modules/PIL/ExifTags.html)（HPND），拍摄与文件时间分别绑定各自偏移和亚秒。保留旧划分键，建模时序只由建模照决定。相机本地钟与 UTC 混用时不以其差值建立时间邻居。对照 [PBRT 的舍入分析](https://www.pbr-book.org/4ed/Shapes/Managing_Rounding_Error) 和 [Direct3D 的边界所有权](https://learn.microsoft.com/en-us/windows/win32/direct3d11/d3d10-graphics-programming-guide-rasterizer-stage-rules)，自行实现反向共享边的对称符号，保留像素中心与原深度规则。通用视图近面 0.01 m，审核视图 0.02 m 贯穿预筛、光栅与遮挡。以上标准及图形资料仅作对照，未移植外部代码。

[通用规则] E4f-M1–M3、m1–m2。按 [PyCOLMAP](https://colmap.github.io/pycolmap/pycolmap.html) 与 [模型文件格式](https://colmap.github.io/format.html)（BSD-3-Clause）读回注册身份，索引、计数、对齐及模型实物须一致。局部、引导、全局三法采用同一分母。比起按配置摘要复用整次诊断，按组保留核验过的数据库与稀疏模型增加读盘，允许中断后保留完整分组。无来源的旧组不能补签。历史对照明确证据等级。公共相机、留检、覆盖和误差按 COVERAGE.md，旋转矩阵沿用观测相机的正交性误差 1e-4。合成小样仅检查分组、求解与恢复，不用来标定生产阈值。

[通用规则] 集成复测发现，拒绝一切语义清单链接会同时拒绝合法结构交接。现在核验两类观测的整条共同父链，逐级核对语义清单、掩膜目录与原七项融合输入。结构生产者只在发布前显式传入已知父级，完整审核仍须读取已发布的交接记录。推理不得往链接目录写掩膜。新增跨级替换及未完成交接反例，保留原有两条布局正例。

## CP02 收口复核 · 直接阻断及同批独立反例

- **CP02-C1**。原片流程完成稠密、语义和地形后，在首次包含已对齐留检组的高程报告中调用了局部作用域之外的统计函数。按 [Python 的名字解析规则](https://docs.python.org/3/reference/executionmodel.html#resolution-of-names)（PSF）显式在需要的位置导入，共用现有估计及误差函数。[Ruff 未定义名称检查](https://docs.astral.sh/ruff/rules/undefined-name/)（MIT）适合常规预筛，星号导入使静态检查不能替代两次真实阶段调用。用 [unittest](https://docs.python.org/3/library/unittest.html)（PSF）保留前后阶段、分段符号、重入和恶化检测。引入时不能破坏只有检查所需文件的安装。
- **CP02c-M1**。按 [COLMAP 模型格式](https://colmap.github.io/format.html)（BSD-3-Clause），同目录内二进制模型优先于文本。强制选择某个文件格式只能约束单一调用方。改为在模型首次写入前拒绝非空残留，随后核整个目录、唯一表示和哈希。共享只读目录仍按实际文件查验。已用真实读写器验证新增同名、少帧两种影子模型，代价为重新读取标定与稀疏模型文件。
- **CP02c-M2、m1**。对照 [Hugging Face Hub 离线快照解析](https://huggingface.co/docs/huggingface_hub/en/package_reference/file_download)（Apache-2.0）与 [Python 文件摘要](https://docs.python.org/3/library/hashlib.html#file-hashing)（PSF）。仅复核历史路径清单会漏掉新快照和新增文件。由原分割环境离线枚举实际依赖并复算摘要，几何环境只核对结果，避免安装第二份模型栈。每次复用增加模型读取与必要的解释器启动。历史观测独立读回不补签。完整帧入库和复读均沿用原 100 像素下限，局部位图不受此限制。
- **CP02c-M3**。参照 [DVC 的依赖状态](https://dvc.org/doc/command-reference/status)（Apache-2.0）及 [SLSA 的执行与实际输入记录](https://slsa.dev/spec/v1.2/provenance)（仅借鉴公开规范，无新依赖）。同样配置可以产生不同求解结果。核实本组实际父运行的标识和输出清单摘要，再比较组间参数。旧记录单列，禁止与完整凭证拼组。没有改变初始模型或诊断纳入标准。
- **CP02c-M4**。比较 [NumPy 数组推断](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html) 与 [安全转换规则](https://numpy.org/doc/stable/reference/generated/numpy.can_cast.html)（BSD-3-Clause）。转换后检查类型无法区分已被提升为整数 0 的布尔值。对列表保留原元素类型，坐标和变换要求实数，标签按名称或整数编码分别校验，写入和读回共用值域检查。大数组仍使用向量化校验。未改变字典、材料编号和实测证据含义。

## CP02　终轮补修边界

- **CP02d-M1**。推理结束时才核验全量摘要，失败的帧在复原权重后仍能混入重试。比较 [Python 文件摘要](https://docs.python.org/3/library/hashlib.html#file-hashing)及[文件状态](https://docs.python.org/3/library/os.html#os.stat_result)（PSF-2.0）。逐帧读遍全部大模型的成本高，只把结果暂存到整批结束才发布还会损失中断前的可用进度。保留每次运行前后的内容摘要，模型实际载入后再核一次。当前进程在每帧签认前检查已绑定权重、配置、代码及检测器目录的设备、文件号、大小、元数据和内容修改时刻。新进程始终重算摘要。文件状态只作为进程内变动信号，不能单独证明相同内容，也不承诺跨主机或所有文件系统上的瞬时变动均可检出。同一调用中只改时间也可能保守拒绝，恢复原内容后可续跑。实际两解释器核验一致，446 次状态核查约 0.075 秒，这一项不含推理。
- **CP02d-m1**。对照 [SAM 2 加载实现](https://github.com/facebookresearch/sam2/blob/main/sam2/build_sam.py)（Apache-2.0）和 [Hydra 配置组合](https://hydra.cc/docs/advanced/compose_api/)（MIT）。本环境实际解析路径为 SAM 2 包内 YAML。核实载入配置与包内模型定义相同，登记该文件内容及发行包版本，保留已有的权重摘要。未新增对配置系统的调用或联网加载。其他自定义搜索路径需要独立核验。
- **CP02d-M2**。比较 NumPy（BSD-3-Clause）的[缺失项检查](https://numpy.org/doc/stable/reference/generated/numpy.ma.is_masked.html)和[显式填充](https://numpy.org/doc/stable/reference/generated/numpy.ma.MaskedArray.filled.html)。同一写入接口处理标签、坐标和索引，常数填充会伪造来源或几何。遇到实际缺失即拒绝，保留全部有效的掩码数组和显式 unknown。双三角地形、数值、名称、面组及变换分别验证。以上仅防止同批已复现的错误复用和隐式转换，不新增建模策略。

## CP02-C2　配准写入与匹配凭证隔离

- 本批处理冷跑中直接触发的稀疏交接失败。匹配报告按整个数据库文件签认。实际求解完成后数据库计数仍一致，文件摘要已经变化，工作流正确拒绝签发稀疏完成凭证。旧实景运行缺求解前的完整副本，不对其变化范围作推断。合成 13 帧实测原生求解后 SQL 导出一致，文件头以外的字节一致，零基偏移 27 和 95 不同。两处分别落在 [SQLite 文件头](https://www.sqlite.org/fileformat2.html)（公有领域）的文件变更计数和版本有效性标记中。
- 比较 [SQLite 在线备份](https://www.sqlite.org/backup.html)（公有领域）、[Python 文件复制](https://docs.python.org/3/library/shutil.html#shutil.copyfile)与[临时目录](https://docs.python.org/3/library/tempfile.html#tempfile.TemporaryDirectory)（PSF-2.0）。在线备份适于活动数据库。这里持有任务独占锁并核过日志已合并，选择在同一工作目录为每次求解复制完整文件，按原签认值验证副本，再交给 PyCOLMAP。返回后重核原回执与原库，副本只供该轮求解。保持原有按字节、匹配分母和持久化日志检查。禁止跳过文件头、报错后重签原库或把计数相同视为文件相同。
- 代价为求解期间多一份数据库及文件读写，另有原库复核成本。正常返回或异常展开后回收副本，不能保证强制终止时清除所有临时目录，重试不复用它们。实际 CPU 求解、写入中断重试、错误复制、原库或回执漂移、已有结果重开及修改拒绝均有测试。

## CP02.1　稀疏恢复与交接

- **M3 [通用规则]**。只移走特征回执，13 帧原生重试改写了 SQLite 文件头的零基偏移 27、95，SQL 导出仍相同。比较 [SQLite 只读 URI](https://www.sqlite.org/uri.html)与[在线备份](https://www.sqlite.org/backup.html)（公有领域）。前者沿用于已关闭库的只读核验，不能强制约束原生特征写入器。后者多一份库且无法恢复已有回执的出处。保留整库摘要，在写入前一次判断前置凭证，已有任一下游凭证却缺特征凭证时拒绝并保留现场。尚无签认的提取中断允许续跑，合成实测两条路径。无新增建模参数。

- **M3 补充 [通用规则]**。离线评审用双相机分组预检绕过单入口保护，还复现跨批次链接指向已签库。独立负例确认原生写入发生在旧版后置拒绝之前。对照 [Python 文件状态](https://docs.python.org/3/library/os.html#os.stat_result) 与 [路径解析](https://docs.python.org/3/library/pathlib.html#pathlib.Path.resolve)（PSF）。只解引用路径无法识别硬链接。三个原生写入点统一先检查工作目录、普通文件、单一链接及下游凭证，成本为文件状态查询。多相机和跨批次链接均入正式回归，保留原生分组参数与原库验证。

- **M1 [通用规则]**。移走匹配回执后，旧实现能对修改过一对几何的数据库重新签发并复用旧模型，达标对数从 78 变为 77。比较 [Python 文件摘要](https://docs.python.org/3/library/hashlib.html#file-hashing)（PSF）与 [SQLite 备份](https://www.sqlite.org/backup.html)（公有领域）。复制或重新计算当前库无法证明旧模型输入。匹配回执增加特征回执的摘要，模型增加匹配回执的摘要，原数据库仍整文件验证。缺失匹配且出现孤立模型、外层或对齐回执时保持原件并拒签。允许无下游结果的匹配中断、空目录及已签匹配后的求解重试。旧结果不自动补签，已有工作流版本检查不变。每次检查多读小型回执，未改变匹配阈值和相机分组。

- **CP02f-m1 [通用规则]**。求解过程中把 tested 的整数改成同值浮点，Python 对象相等检查未挡住内层模型发布。对比 [Python 数值比较](https://docs.python.org/3/library/stdtypes.html#comparisons) 与[文件摘要](https://docs.python.org/3/library/hashlib.html#file-hashing)（PSF）。保留原有整数、SQL、配对与完整数据库断言，求解后重读实际磁盘回执，按进入求解时的原始字节摘要核对，同时检查父特征凭证。仅改空白也保守拒绝，不增加模型超参数。

- **M3/M1 评审跟踪 [通用规则]**。原 73 项不能辨认分组悬空外层、同内容特征换链、非对象匹配回执检查被移除的变异。追加正式反例，不改生产逻辑。连同工作目录链接、悬空路径语义分别在隔离副本做 5 次单点变异，五次测试都按预期转红。

- **M2 [通用规则]**。旧模型改焦距后仍有 13 帧，外层复用、直接重开和对齐均曾接受。比较 [COLMAP 文件格式与读写器](https://colmap.github.io/format.html)（BSD-3-Clause）和 [Python 临时目录](https://docs.python.org/3/library/tempfile.html#tempfile.TemporaryDirectory)及[同文件系统重命名](https://docs.python.org/3/library/os.html#os.rename)（PSF）。只认索引和注册数不能证明实物，同目录多种格式还可能遮蔽。当前固定版求解器写二进制相机、影像、点、机架与帧五项。将全部分量及原生写出物同本次内存求解的独立序列化逐文件比对。重读后重新序列化可能改变影像顺序，不能拿它替代首次写入的原件。
- 模型临时目录通过核对后，目录内保留一份独立清单并整体重命名。公开回执与清单同字节，工作流在原四项之外实际签入一份清单和每分量五文件。只在公开回执尚未写完且无下游签认时，允许按完整清单复核后恢复。不补签旧实物。重开、对齐、复用、冻结及成组继承均检查父级和实际文件。写入失败或中途变化不得以残留文件续签。成本是额外序列化、临时空间及摘要复查。防护范围为持锁工作流、断点与实物漂移，未提供抵御全部本地记录同时伪造的外部签名或掉电持久性承诺。保持原求解日程、种子、线程和重投影判据。

- **CP02e-m1 [通用规则]**。外部 SAM 文件或父目录软链在载入时 A→B→A，旧进程按目标状态复查，替身读 B 后可以签认。比较 [Path.lstat](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path.lstat)（PSF）与 [PyTorch 文件流载入](https://github.com/pytorch/pytorch/blob/main/torch/serialization.py)（BSD-3-Clause）及 [SAM2 载入器](https://github.com/facebookresearch/sam2/blob/main/sam2/build_sam.py)（Apache-2.0）。只解析路径不能保证后续打开同一对象。选用已核过摘要的同一只读句柄，回卷后交给 SAM2，加载完关闭。进程内同时核目标和路径中链接自身状态。增加一次 SAM 权重读取及状态查询，不逐帧重读大模型，不更改签认阈值或推理算法。只读 CPU 权重全张量与原载入结果逐一相等。并不防止所有挂载或文件系统瞬态。

- **M2 补充 [通用规则]**。复审在目录已就位而公开模型回执未写入时改动清单计数，曾可获签。只有一份可读清单不足以识别中断后的改写。目录就位前单独记录待发布原件的整文件摘要，恢复时逐字节核对，发布成功后回收该临时凭据。正文、计数、遗漏字段及空白改动、凭据缺失或链接均拒绝，重复失败不写模型回执。新增逐分量注册名查验；密集阶段与冻结入口共用来源、整组父级及实物复核。只接收同一父级的完整继承。无新建模阈值。

- **M2-R1 [通用规则]**。复审发现两类融合执行完成后，只核相机来源仍可能签入不同版本的对齐文件，冻结与重开判断也不一致。保留 [COLMAP 相机与影像文件](https://colmap.github.io/format.html)（BSD-3-Clause）和既有 [Python 字节摘要](https://docs.python.org/3/library/hashlib.html)（PSF）两层检查，共用来源清单、对齐摘要、分量实物与密集计划。发布、外层首次签认、重开、冻结复查都核对。代价为增加外层首签时的地图读取和融合前后的来源复查。
- 配对分辨率试验的相机组必须整组继承，密集与语义成果全部本地。普通整景继承仍需完整父级。修复正常配对被当作混合云的误拒，补齐配对与整景交叉引用、帧名单重复等反例。限原有交接语义，未增加算法参数或变更阈值。

- **M2-R2 [通用规则]**。首次冻结和冻结复查比密集结果重开少了相机、去畸变影像、深度和法线实物校验，九帧双路径 8 组改写均会误放。冻结直接共用密集复查并取回已经核对的米制模型和稀疏清单。避免两处分别维护检查表。代价是每次冻结和复查读完所登记的各帧实物。不改变签认格式、求解算法或任何数值限值。

- **CP02终审-T1、SAM-T1 [通用规则]**。在测试副本逐一禁用检查，原有单模块未发现矛盾载荷、编码面积、类别、SAM 设备和配置、颜色形状、立体计划、程序和浏览页等 9 处变化。补齐具名帧、位图、回执一致的矛盾负载、原有阈值两侧、生成与交接中途漂移。焊接和 LoD2.2 的报告负例只替换外部进程返回或交换件，并保留完整读回测试。未修改生产算法、接受条件、原断言或旧测试名称。

- **BLAS 提示 [运行环境]**。基于 CP02 同代码真实 CPU 求解，原输出与保留原输出的诊断两组各 20、32 对进程，分别 1/40 和 1/64 见到 `Bad memory unallocation`，警告均在 OMP 设 1 的组。每次 12 个测试通过、注册 13/13。跟踪命中的那一次，格式串来自 PyCOLMAP 4.2.1 的原生扩展，在穷举配对开始之后、配对结束之前打印。扩展报告 BLAS 线程数 1。对照 [OpenBLAS 分配器](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.31/driver/others/memory.c#L2939-L2988)和[并发调用说明](https://www.openmathlib.org/OpenBLAS/docs/faq/)（BSD-3-Clause），线程数为 1 不能证明并发调用安全。上游版本仅供比对，未确认内嵌库编译选项或根因。
- 方案一是维持运行时 BLAS 线程限制，用 [threadpoolctl](https://github.com/joblib/threadpoolctl#known-limitations)（BSD-3-Clause）和扩展自身线程查询相互核对，后者可发现前者未单列的库。方案二是减少 [COLMAP](https://github.com/colmap/colmap/blob/main/src/pycolmap/feature/matching.cc)（BSD-3-Clause）的匹配工作线程。同一份特征库只读留底，按轮交换顺序跑 36 对独立副本。单工人与十工人均 36/36 完整性检查通过，每次 78/78，均未复现警告。单工人用时中位数 3.359 秒、十工人 0.909 秒，原始匹配和几何内点逐对内容摘要种类分别 1/1 与 3/34。保留生产配置，未屏蔽告警。并行差异、提示和数值有效性分别记录，不能据此宣布根治或认定损坏。
- **独评缺项 [验证环境]**。沿用既有编译入口、固定模板和解释器。旧安装目录的光栅库缺少 `raster_camera`，隔离留存后按当前源文件重建。原缺 7 个 RC5、8 个 V5p、2 个粗模方法只走固定离线命令，基线只读。评审交互环境仅看只读代码、测试产物和日志。

- **T1-a / T1-b [通用规则]**。目标网格必须真实变化，无关网格需保持。校验器预期异常退出 4，其他非零码即使诊断文本相同也不合格。两个细分条件单独变异在旧用例未被发现。补充正式反例，保留原断言和外部程序实跑，不更改生产逻辑。

- **M3 交叉写入 [通用规则]**。181 帧合成序列的配对表若链接到另一批次的已签库，直接写入会截断该库。单独检查主库也不能保护经 WAL、共享内存或回滚日志传递的写入。比较 [SQLite 日志与数据库成组要求](https://www.sqlite.org/howtocorrupt.html#_mispairing_database_files_and_hot_journals)（公有领域）与 [Python 私有临时目录](https://docs.python.org/3.12/library/tempfile.html#tempfile.mkdtemp)、[同盘替换](https://docs.python.org/3.12/library/os.html#os.replace)（PSF）。持锁写前检查主库和三种伴随文件的类型、链接和所有权，保留正常本地日志恢复。配对表先检查目标，再从同目录私有暂存区整体替换，避免原位截断。增加数次元数据查询及一份列表空间，不改变匹配方法、顺序、帧数分界或线程。

- **V21-M1 [通用规则]**。13 帧真实特征提取被终止后，直接在残库上追加会拆分单相机内参，双相机预检则可能永远报组内冲突。比较 [COLMAP 既有相机 ID 和相机组策略](https://github.com/colmap/colmap/blob/main/src/colmap/controllers/image_reader.cc)（BSD-3-Clause）与[隔离临时目录](https://docs.python.org/3.12/library/tempfile.html#tempfile.mkdtemp)（PSF）再从原输入重提。既有 ID 缺少来源凭据，不能仅凭已落库帧数选取。保留已签路径的原有恢复，未签且没有下游结果才将残库和[伴随日志](https://www.sqlite.org/wal.html#the_wal_file)（SQLite 公有领域）逐件移到同一私有目录，全部移完才开始首提，不把旧 WAL 拼到新库。每次此类重试保留一份未签残留，多一次完整提取。若移动时再中断，残留可能分散在多个隔离目录，不承诺原子归档。
- 原有 SINGLE、分组 SINGLE 和直接 PER_IMAGE 维持各自语义。提取结束核对相机、关键点、帧名、维度和分组一一关系。已签特征后中途停在匹配则保留本地日志自然恢复。不以焦距相等代替相机归组，不宣称合成几何数值可重复。

- **M3-A1 [通用规则]**。回执临时名如果与本次进程号重合，旧代码直接打开残留路径，硬链或软链可让另一已签库被改成 JSON。比较 [独占临时文件](https://docs.python.org/3.12/library/tempfile.html#tempfile.NamedTemporaryFile) 和 [独立临时子目录](https://docs.python.org/3.12/library/tempfile.html#tempfile.TemporaryDirectory)（均 PSF）。前者写已独占打开的句柄并[同目录替换](https://docs.python.org/3.12/library/os.html#os.replace)，适合单一回执。后者适合求解器创建的一组文件。沿用通用 JSON 序列化和原子替换，仅改变暂存方式，增加随机临时名和失败后的清理。强制终止或掉电仍可能留下临时文件，后续进程不重用原路径。

- **V21-M1-R1 [通用规则]**。已有特征回执、尚无匹配回执时，用同一组帧按两批提取的库替换原库，曾能把实际 3+10 两套内参签成单组。比较 [SQLite 整库备份](https://www.sqlite.org/backup.html)（公有领域）与 [COLMAP 特征表](https://colmap.github.io/database.html)（BSD-3-Clause）按影像 ID 稳定读取。整库摘要在新增匹配后必然变化，选用按行读取相机、影像、关键点和描述子，将计数、形状、元数据和数据字节摘要与原特征回执绑定。空特征仍允许 0 行。匹配前后都核实，匹配签发后继续使用整个闭库摘要。恢复求解会再次核对实际特征。旧回执缺少特征实物依据则拒绝，不在原件上补签。保持既有分组、逐帧模式和求解参数。
- 只在持锁且无有效日志时使用 [SQLite immutable](https://www.sqlite.org/uri.html#uriimmutable) 只读。未签匹配的正常本地 WAL 经 SQLite 读取。验证文件路径和摘要，先保护合法 WAL 记录，再覆盖仅存在 WAL 中的错误内参。每次复核增加一遍顺序遍历与分帧摘要，占用主要是一帧的原始数据和逐帧摘要。既有 446 帧档案做了无图像挂载下的只读核验，未替换或重新签认历史结果。

- **V21-T1/T2、M3-T1/T2、M3-A1 格式 [通用规则]**。首审只有 35/37 个改动的检查语句见到拒绝。补上匹配后、求解前改变回执的反例和求解器临时目录整体换链，分别核误调用与误发布。配对表检查旧文件句柄及新文件身份，普通文件定义用不打开的单链接 FIFO 验证。补原 180/181 帧切换、负数及不等的关键点与描述子行数、固定 UTF-8 字节。均为已有规则的测试，无新增算法参数。

- **V21-M1-R1-T1 等零正例 [通用规则]**。[COLMAP 特征表格式](https://colmap.github.io/database.html#keypoints-and-descriptors)（BSD-3-Clause）允许一帧没有特征，仍要登记关键点与描述子两表。原先把非负收紧成正数也能通过指定测试。现用 13 帧原生提取后、特征首次签发前的受控首帧，验证两个计数同时为零仍可签发，首跑和复开全名单都在。行数不一致或为负须在签发和匹配前拒绝。只补测试，保留生产规则和原有分母。

### CP02.2 · V21-R2-M1 受管混合相机 [通用规则]

实测预检后缺特征回执仍可从 7+6 变成逐帧 13 组，注册数不变。[COLMAP 的相机关系](https://colmap.github.io/database.html#cameras-and-images)与[读取器分组策略](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/controllers/image_reader.cc)（BSD-3-Clause）分别支持组内共享和每帧独立。比较两种恢复策略。预检把临时特征摘要一并签死可拒绝丢失，但丢失后即使尚无匹配也需另开批次。采用现有分组提取器，按受管批次中已索引的建模帧分组，只有未签且未发布时隔离残库并重提，代价为一次重新提取和一份旧库空间。工作流记录或内参预检回执均表明批次受管，不授权非分组回执。单组仍用 SINGLE，独立混合输入仍用 PER_IMAGE。合成 13 帧实跑两次恢复，原件正常和丢失回执均保持两组与 13 帧注册，不依赖注册数判定分组。无新增算法阈值。

### CP02.2 · V21-R2-m1 特征实物长度 [通用规则]

[COLMAP 数据库格式](https://colmap.github.io/database.html#keypoints-and-descriptors)及 [4.2.1 版读入器](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/scene/database_sqlite.cc)（BSD-3-Clause）允许关键点 2、4、6 列，每项 float32 占 4 字节。本流程的 [SIFT](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/feature/types.h) 类型为 0，描述子固定 128 个 uint8。本机原生提取有纹理图 692 行分别为 16608 和 88576 字节，空白图两表零行均为 NULL。只针对既有提取器，不推及其他特征类型。

比较用 [SQLite typeof 与 length](https://www.sqlite.org/lang_corefunc.html#length)（公有领域）加查布局，及在当前 Python 逐行取出的字节上检查类型和长度（PSF）。采用后者。原来已读全行做摘要，增加每帧常数次校验，不额外扫描数据库。空 BLOB 或 NULL 只对零行合法。空或截短的正行数据曾在 SQLite 完整性正常时获得回执并进入匹配入口，修改后首发与重试均在签发前拒绝。历史 446 帧只读复核计数一致。结构检查无法判断字节数相同而首签前语义已损坏的任意内容。

### CP03.1 · W1 初始水域记录 [通用规则]

冻结版先发编号再扣坝，干坝两边共用高度。编号若混合稳定与暂定格，后续无法逐池核对。先恢复封存实验的账表防线。只允许干地码 0 且水位为空，水格码 2 或 4，逐号核对类别、来源和水位。对有岸段记录或新支持字段的稳定池验证既有岸段约束。旧版无岸段的锁定记录继续可读。未改变复核写回、扇区数或双证据比例。合成反例先失败，记录修复后 52 项通过。

[四邻域标记](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)与[稀疏无向分量](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.connected_components.html)均可使用项目已有的 [SciPy，BSD-3-Clause](https://github.com/scipy/scipy/blob/main/LICENSE.txt)。前者用掩膜直接分区，后者要显式建边，适于独立的禁跨边。当前输入仅有栅格，采用前者，后者可作独立核查。普通[开运算](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_opening.html)会侵蚀实证窄口。[标记分水岭](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html)需要可靠种子并引入竞争边界，额外标定易把相通水面切开，本轮不引入（[scikit-image 许可清单](https://github.com/scikit-image/scikit-image/blob/main/LICENSE.txt)，主体 BSD-3-Clause）。三版封存实验中，前两版额外制造 46、2 处内部干区，第三版恢复原数但误投与真开口仍会丢失整池。后续以全量同源重放复核。

### CP03.1 · W1 #89 先断坝再估高 [通用规则]

保留原全部水票门槛、24 格下限、上下 0.47/1.2 米、18 分位、1 米内 12 点、边带和稳定判据。先找两端实测落差的脊，再检查短误票带是否延续坡面。只在两边都能独立成池时预切，之后逐次剔除异常格，四连通重分区并在分裂时重估。子池不借相邻池高程，已剔除格不能再作为本池岸证。无池内高程或仅剩被剔除点的区域拒绝签发。原记录只剩坝顶作岸高时会把水池整片删除或抬高，有足够内部观测时改用独立内点定基准。明细分别记录未知、争议和拒绝原因，水位均属推断。

复查[二值闭运算](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_closing.html)与[掩膜传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)后保留定向的有界扫描，加[分区中位数](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median.html)否决局部凹槽造成的假峰，均沿用 SciPy 的 BSD-3-Clause 依赖。全局填隙会封住真开口，无界传播会沿噪点绕行。窄误票剖面复用 3 格岸带，双向脊证之间每格距至少一端不超过 3 格，最多横跨 6 格缺口。用原 0.47 米容差而非逐点相等判坡面连续。以上为半米网格的经验约束，不能判定不可见涵洞或推断超过支持范围的断线，未新增实测水尺。

原版、封存第三版、单纯四邻、开运算、旧筛后重号、重号并重估及本版按相同 136 例逐格判断，分别通过 32、80、28、32、40、80、120 例。其余 16 例是原始极小池，拓扑单测保留，生产门槛未降。噪声与缺高双池 72 例中，前两版均为 0，本版 72 例满足独立双池、误差和干坝条件，仍缺 78696 / 691200 个真值水格。早期候选被 1 毫米落差击穿，修正后另测 216 次误票带微扰。固定模型输入上共号断池由 1 降至 0，最大水域湿格增删均为 0，原稳定水格未丢失。争议区继续按旧证据门槛拒绝，保留争议掩膜。无投票的另一路只复核原生结果。实景水位、对岸真实性、可选复核与写回均不在本次结论内。

### CP03.1 · 干坝端点和宽开口复审 [通用规则]

4588243 在图边紧邻坝顶处撤去一个高程，未动的池由 120 格变成 0；真开口长 3 至 6 格且两端局部有低槽时中段被误切；斜坡少一个岸样本也能使整池丢失。新增两组边界测试，修前 104 个子例失败。斜坡测试另有 6 处失败。比较同一 SciPy 依赖（BSD-3-Clause）的[掩膜膨胀](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_dilation.html)和[一维最大滤波](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.maximum_filter1d.html)。前者能约束范围但不记起点高度，后者的固定窗口会遗漏宽口中部或引入无关池。改用定向扫描，将相邻分区的高度否决传至连续候选脊段内部。已有连续脊仅在原 3 格岸带允许的短距离内向端部延伸，遇到实测低口终止。坡面缺测只沿非候选格找最近有效干岸，仍需剖面内直接观测。均为半米格经验规则，扫描随栅格数线性增长。

补测后 85 项定向通过。无噪声的原真开口和带波动真开口均保留；同一组带噪坡面独立撤去岸侧或误票带 1 个样本的 888 个位置，修正前 55 个符合双池、坝面和水位约束，修正后 888 个符合。原 136 个逐格试次与 72 个专题试次结果不变，另测 216 个毫米级误票带偏置和 72 个随机坝面扰动均通过相应约束。整片不可见、无水尺、亚格涵洞仍无实测依据。

### CP03.1 · 稀疏内点与低干岸 [通用规则]

独评在 cca29d2 发现，右池只有 11 个有效内点且实测均为 0 m 时，单凭 1.1 m 外岸也能签出 132 格水面。比较已有 [NumPy 岸带分位数](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html) 和[池内中位数](https://numpy.org/doc/stable/reference/generated/numpy.median.html)（[BSD-3-Clause](https://numpy.org/doc/stable/license.html)）。后者只作冲突检查，多做一次局部统计，不把不足 12 点的证据升级为足量。原高程扣除保留。仍需外岸回退且有效目标不足 12 点时，若已无目标或水位与剩余实测内点中位数的差超过原 0.47 m 允许起伏，则记为冲突拒绝。这个保守判据不代表现场标定。旧反例 32 处失败，修后 87 项定向通过。无矛盾的稀疏岸证和 12 点充分内证仍通过。六景结果、原 136 例和专题 72 例分母及通过数不变。

### CP03.2 · #88 · 对岸须有可回查的相向岸段 [通用规则]

**问题。** 8c559f7 在 40×40 水域仅见上岸时，把从 1 排到 2 排的同岸加密解释成 2 到 4 个扇区，误把 1,600 个格从 `temporary` 提升到 `inferred`，复筛也认为对岸一致。两排上岸与上下岸各一排，样本数量相同，证据的空间含义不同。

**方案与许可。** [RivWidthCloud](https://github.com/seanyx/RivWidthCloudPaper) 的横断线与端点质量标志可借鉴，[MIT](https://github.com/seanyx/RivWidthCloudPaper/blob/master/license)。引入 Earth Engine、中心线和卫星预处理的成本高，且不提供现有水格的两岸观测独立性。用 [Rasterio shapes](https://rasterio.readthedocs.io/en/stable/api/rasterio.features.html#rasterio.features.shapes) 取岸界可保留多边形和岛洞，[BSD-3-Clause](https://github.com/rasterio/rasterio/blob/main/pyproject.toml)。需要 GDAL 及矢量与栅格之间的再匹配，成本中等。采用现有 [SciPy 连通标记](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html) 及[从外部识别孔洞](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_fill_holes.html)，[主体 BSD-3-Clause](https://docs.scipy.org/doc/scipy/dev/core-dev/index.html#licensing)。在已有窗口内计算，无新依赖，无外部服务。三者比较限于方法和接入成本，未引入或运行前两者。

**取舍。** 对同一水体从行和列取连续水段。只把紧邻水格、可见且高程有限的干格用于对岸判定。原来的三格岸带仍参与初估并保留 `edge_support`。候选水、邻池、切除格、内岛及所有投影均遭遮挡的格不能提供干岸支持。沿岸按八邻接合并外岸接触格。开弧须有独立岸段，整段和局部的内法线都要相向。局部法线取湿干界面两侧的 Sobel 梯度和，横断线沿两端法线共有的主轴。方向相反程度以反向后更接近平行而非垂直判定，属于几何筛选假设。闭合可见外缘允许从一条完整环上取相向两段，孔洞仍保留为干地。

原来至少 3 组、每组至少 8 个样本，现改为两侧各按 8 个独立位置分组，组数合计仍须 ≥3。两侧对应位置成对出现，实际至少需各 16 个横断面端点。每点与水位差仍须 <0.52 m。逐岸中位数及所有连续 8 点组中位数的总跨度须 ≤0.45 m，重叠窗口只作反证。任一足量的冲突横断组均可否决。初选仍要求至少 30 个内点、两个模型各自覆盖比例 >15%。复筛从格网重算，保留原双模型同格确认路径。旧字段 `sectors` 现存相向两岸不重叠分组的中位数，不能凭手填数值获得新对岸支持。`shore.banks` 表示有证据支持的最低岸数，`pairs` 至多记一对相容见证，`crossings` 表示所选见证的截线数量。历史无候选台账和无候选票的已锁水按原约保留。其同高接壤、内点齐全且旧记录符合接触范围的临时扩展只保留原状态并标 `legacy_extension`，不认定对岸。

**根据实景反例保留原高程冲突否决。** 第一版只查成对直岸，六套旧投票复测中水库主池的 57,850 格凭 17 条截线被整体升级。原两格岸带六个分区的中位数跨度约 0.52 m，超过 0.45 m 上限。同一池局部两岸相容不能排除其他区域的高程冲突。初选和复筛均重算原两格岸带八方位中位数，仅当每组至少 8 格、有至少 3 组且组间跨度超过 0.45 m 时否决。旧分区数不能提供正向对岸证明。保留 `margin_medians`、`margin_conflict` 与截线数。旧同高稳定记录须由实格重建对应的旧中位数并通过新几何判据，伪造字段不能复用。合成 38 条相向截线、外圈 1.5/2.5 m 时，旧岸带分区跨度 0.50 m，四次旋转均保留几何配对事实并拒绝升级。另有仅两组的对照按原门槛不作冲突。

**实测。** W05 的岸带样本 40→80，直接接触均为 40，均保留 1 岸 0 对。W06 可见上下岸时为 2 岸、1 对、38 条相向横断，水位 2 m。遮住下岸后为 1 岸、0 对。上述各例均有双模型票，故 1,600 格均保留，单岸不升级。单模型仅在双岸时保留。28 个新增方法及 90 个相关原方法均通过。另测 180 方向的单岸和双岸共 360 例均符合预期。12 例连续或局部断开的单弧均未误配。双弧仅 3/4 识别，半径 20 格样例的相向截线不足，仍为漏判。测试只证明栅格支持的几何独立性，不证明原始照片轨迹独立、实测水位、复杂多分支岸段完整性或整景验收。回退可用上个冻结水体版本，需重新运行初选和复筛。

六套原初选和复筛在相同输入重放，湿区、编号、水位和争议区逐格不变，原 1,661 格缺乏独立岸对证据，重新初选时改标为临时。新增稳定格为零。此处重算和另一条无同源票据的原生链分列。重新初选的置信类别变化不等于允许复核改写锁定水位。

### CP03.2 · 原池复核、阻挡和重开 #87 #86 #94 #258 [通用规则]

冻结版把相邻语义和旧水面按八邻合并。单侧有票时，另一池 36 格零票仍改高。分开实测的两池合拟坡度还能错撤 72 格。双稳定池间一格足以让两池共 50 格从复核分母消失。另有道路上的旧水继续传播，以及只检查新增标高导致调整值为 99 或非有限时重开仍放行。基线先做原附件、补造机制反例和落盘测试，新增断言在生产修改前失败。

比较 [标记分水岭](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.watershed)（[BSD-3-Clause](https://scikit-image.org/docs/stable/license.html)）与 [SciPy 掩膜传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)和[四邻分量](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)（[BSD-3-Clause](https://raw.githubusercontent.com/scipy/scipy/main/LICENSE.txt)）。前者能分配相邻域，但需要定义坝高代价，队列顺序与邻接标记会影响分水线。采用后者逐池传播，最坏每池各扫一次全图，按格网线性占用额外空间，无新依赖。原池编号和水位决定投影，争议、坝、W1 高差裁剪、直接道路和实体同时约束起点和路径。沿用 24 个连续未阻种子，只允许从多向强票起步。旧投影时缺实体信息，全部暂缓多池共同可达格会漏掉 8 组合法扩展。现仅在安排投影时以市街距离分配尝试，等距暂缓，实际落盘还须有实体约束后仅本池可达的路径。无物理分隔时仍不写争用格。

坡度只在本池原区域估计，退回需逐格干地支持，沿用原可见数、占比和冲突限值作为保守经验门槛。重投旧水位本身不能证明调高，保留调整通道并检查有限性与精确一致。临时扩展沿用编号，稳定池的新增格分连通片建临时子记录。投票必须绑定同源水体和原面，装配面如非原件须完整复演屋下修正。每池另核九列投票、位置与方向，整体总数相同也不能换池。采用 [NumPy 有限检查](https://numpy.org/doc/stable/reference/generated/numpy.isfinite.html) 和[逐数组相等](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html)（[BSD-3-Clause](https://numpy.org/doc/stable/license.html)）。比只看摘要多一次决策和数组复算，可以拒绝错误归属、计数和局部隐藏的证据变更。信任起点是冻结的源投票记录，未防全部源文件与收据被同时重造。

合成 72 组从 4 组达成完整追加和身份要求到 72 组，68 组写入后检查，4 组零票不写。192 组阻挡越界从 96 到 0，32 组两池全部逐池记账。故障重开 16 组从拒绝 4 到拒绝 16，合法对照保留。收集至重开模拟链 7 个正例通过，计划、写入、重开分别拒绝 12、5、4 个故障。写入异常仍会留下未完成子目录，无完成凭据，需改用新输出名。此处相机和 Blender 回执为合成夹具。故障和变换有共用输入，不相加充作独立样本。回退应成组回退写入和检查器，旧投票不得补签。

### CP03.2 · 实际装配的坡度回执 [通用规则]

同源屋下修正有非空记录时，重放得到二维斜率向量，JSON 内则是列表。直接比较记录会因数组真值不明确而拒绝合法父件。400 格非平坡屋面先复现相同错误。复用生产 JSON 的向量转换后再精确比较，避免只检行数或忽略斜率。每个分量单独偏移十万分之一均拒绝，原非空记录与空记录均通过。139 项定向通过。没有变更屋下算法、阈值或原验收代码。

### CP03.2 · 复筛、观测血缘与检查凭据 [通用规则]

独评发现旧筛结果重筛会丢掉 36 个争议标记，原始水体也可绕过筛查。冲突较多的强水票还能充当干岸，足以推翻当前水位的连续 8 个岸点被误当作正证数量不足而跳过。稳定池还可能拿已经改变的内点重签。旧读者入口缺一份复核记录即退回普通父件。候选版另有一项历史深度预检因新增依赖失败，不能发布。

保留既有争议并核前后分母，写回重演复筛。原池投影可用于独立分析，不能据此取得落盘权限。重复多数判水的接触格不作干岸。稳定池有完整观测时复用初选复算内点和标高，保留原高差限值。比较 [SciPy 中值滤波](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html) 与 [NumPy 滑动窗口](https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.sliding_window_view.html)，均沿用 BSD-3-Clause 依赖。滤波需处理端点填充值，选择原有窗口中位数，8 点连续反证先于双侧成组充分性判断。各池的重算最多增加一次全图初选，未加入新库。检查读者入口的全套凭据，任意一件留存就不能转成未复核件。保留基础深度预检接口，投影和授权都强制重新绑定完整格网、对齐与稀疏相机文件。

上述负例先复现再修复，7 组新方法覆盖强水干岸、短反证、内点变化、重筛、严格相机绑定、原始父件和丢失回执等。定向 164 项通过，原 865 项中没有改写测试。72 组合成身份与水位、192 组阻断、32 组复核分母及同一批故障注入保持通过。受限实景与完整回归另列检查点报告。

### CP03.2 · 争议格位置复核 [通用规则]

复筛并集能保留旧标记，但平移一列还能通过面积复核。禁止只核总数。正式授权前沿用本轮 SciPy 连通和 NumPy 精确数组检查，原生带池内记录的水体或含争议区时，从原投票重建初选和筛查，对齐全部格号、水位、状态和争议位置。旧格网另检查每格是否仍有 W1 候选票。多做一次原图计算，不以邻池补证。测试在争议格平移、旧水票变为冲突时均拒绝。补齐第三池全阻、退池账本、重筛驱动凭据及改件测试。交接夹具首次未提供全部目标，第二次创建缺失目标的链接时报错，补齐模拟地图件后定向 168 项通过。原测试文件未动。

### CP03.2 · 投影时先判断可达性 [通用规则]

两个池在投影时尚不知道道路位置，按距离预留观测位置。此前距离比较还纳入了干行另一端的无关第三池。独评对该漏补严重度有不同判断，四次旋转都能从 72 格复现到 45 格，按独立性要求处理。比较 [SciPy 市街距离](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_cdt.html) 与[受限传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)，同为已用 BSD-3-Clause 组件。仅使用距离会跨越禁区，仅做传播则无法事先给后续实体隔开的两侧预投影。保留两步骤，只在存在争用时重建各池的可达域，允许实际可达者竞争。以一次传播换取免存逐池整幅掩膜。仍有等距离、待确定归属的格子未补。

独立于投影目录摘要，另核原生池内点数、岸证、双模型计数和水位来源，防止初次签收前出现旧记录。新反例先出现 8 处失败。修后第三池存否均两侧各新增 36 格，四转逐格对应，已全阻第三池的用例另核各自支持面积。四项记录错配均拒绝，170 项定向通过。未沿用旧版实景追加数量。

### CP03.2a · A · 缺测脊线与复核范围 [通用规则]

冻结版只沿列或行原位找高脊延续。单格斜坝中心缺测时，0 和 0.30 m 的两池被合成 601 格、0.15 m，端点带票时还会损失低池。另有 W2 独有候选可能从 W1 未检查的缺口重连。

比较 [SciPy 四邻标记](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)和[稀疏删边](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.connected_components.html)（[BSD-3-Clause](https://github.com/scipy/scipy/blob/main/LICENSE.txt)）。10×24 全湿格禁止中间 10 条公共边时，图法保留 240 格分 2 池，与独立队列遍历相同，保留一个通路则为 1 池。只有格心观测时没有真实亚格断边的输入，保留扣坝后四邻标记，避免多存全图边和跨阶段第二种连通语义。三格方形开运算删除真实窄口，闭运算误填 4、8、12 格。还比较了[约束形态重建](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.reconstruction)（BSD-3-Clause），无方向的邻域传播在 0.40 m 高斯扰动下漏格由 9,844 增至 45,640，未采用。此为本地原理对照，未运行第三方项目。

改为对横断面两侧都有落差的连续剖面作有向追踪。沿八邻干脊每行横移至多一格，仍使用 0.47 m 起伏限值。至少两道截面才可起步，内段双向、端部必须能走到边缘。每端最多承担原 3 格岸带，合计最多 6 个中间格。高脊平移与缺测拓宽用实际横断面区分。已有实测绕行时，只有一端能再提供完整 3 步连续实测支持才单独扣留未决口。上述长度沿用半米格的支持尺度，是经验判据。缺测只扣留通道，不填高。对 W2 独有强票在并集上重做物理否决。桥下水层、涵洞及超过支持距离的整段缺失没有可靠外检。每次沿固定方向作有界次数扫描，空间随格数线性增长，无新依赖。

旋转镜像、缺测及投影新增测试修前有 45 处失败，修后 156 项定向通过。450 格网组合从 372 到 450 通过，900 组局部挑战均满足解析真值。原初选 120/136，16 个小图继续受面积下限约束。带噪双池水位与分区 72/72，严格掩膜 0/72，漏格 78,696 不变。六套原票据复算逐格无差异。回退须同时回退分区和投影，并重做初选、复筛和复核票。

### CP03.2a · A 复审 · 截断横断面与多格缺测 [通用规则]

首批独评发现两格纵向缺测的移动宽脊被合成 577 格，截断在侧边的窄脊也能合成 602 格。W2 对另一侧单独安排投影后仍能跨过空缺，分别多写 283、133 格。另有源端缺测填充值参与比较，使整体抬高 10 m 后的归属不一致。直接投影还允许高程广播。这些反例均已复核。

比较 [SciPy 掩膜传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html) 和[沿栅格最小代价路径](https://scikit-image.org/docs/stable/api/skimage.graph.html)的适用性。连通传播可表达施工禁区，最小代价还需给未知点定代价，单路径不能还原宽脊，均不单独承担缺测分类。另查[直线霍夫变换](https://scikit-image.org/docs/stable/auto_examples/edges/plot_line_hough_transform.html)及[数字直线段](https://www.dgtal.org/doc/2.1/moduleArithDSSReco.html)。SciPy 与 scikit-image 主体为 BSD-3-Clause，[DGtal](https://github.com/DGtal-team/DGtal) 为 LGPL-3.0，后两者只参考原理，未移植或分发。霍夫峰不直接给可逐格验证的宽度和开口。以现有 NumPy、SciPy 自行验证光栅条带，保持原生读者。

分离脊线模块，初选和复核共用。两张有效剖面容许平移一列，缺测两端均不参加数值比较，任一实测低口中断传播。连续观测要求相邻三道剖面构成相容的链，真实断口附近保留有对应见证的短臂。截断在侧边时核对实际高点。为保护绕行侧未决格，双向均需持续证据或确实到边。另对高程跨度不超过原起伏限值、宽度不超过双向支持跨度的等宽段，以最小截距跨度拟合格线，只在全部观测可容入一格宽且不少于 7 道剖面时使用。斜率取自最多 13 道剖面的点对，单端无观测时最多扣留 3 格。7、13 分别由原 3 格半径的一次和二次双向跨度加中心格导出，是半米栅格经验尺度。只有整宽均测到的截面可排除正交方向的错误拓宽。该限制不外推水位。新增模块参与复筛交接和投影绑定。直接投影拒绝错形状和错类型高程。

先前 450 与额外 900 组没有暴露上述纵向缺测。新增 7,060 组沿行移动断点、变换截断位置及宽度的对照，冻结版有 1,155 组合池，单纯跟踪移动剖面仍有 212 组误占、15 组多扣，联合整宽证据后全部满足湿域与池数。首批审查中的 4 个问题有单独回归，含两类真实低口的投影、追加和子账本。原 72 组带噪双池漏失不变。另测只有均匀噪声和误票的 18 组，完整分池从 0 组到 12 组，仍有误拆。工程副本中百万格斜坝初选和复筛约 1 秒，增加方向扫描时间，空间为格数线性量级。回退回到冻结版分区、投影与驱动清单，重建原始投票后的水面和复核凭据。

### CP03.2a · A 复审二 · 纵向起伏与截断相位 [通用规则]

复审在实测 4 m 直坝单点抬高 0.60 m 时发现少 300 个低池格。又在 7/9 斜率截断处多取一个未测格。以三道剖面同高作为一切高脊的必要条件会在真实坝顶起伏时丢失已测屏障。直接接受全部横断面峰值会将带均匀扰动且含误连的 18 组完整分池从 12 组降到 0 组。仅要求相邻行有高点仍有 8/288 组错误。

参考 [SciPy 峰突出度](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_prominences.html)与[一维最大滤波](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.maximum_filter1d.html)（BSD-3-Clause）。逐峰寻谷需要定义全局盆地，掩盖相邻小池，保留有界横断面。每侧在原双向跨度内找最低的完整岸窗，以窗内最高观测作约束，要求高于两肩且连续三道相邻剖面成立。只给实测格补充支持，缺测仍需原相容性证据。截断端以实测肩部排除相冲突的相位，只可原位或向延伸方向移动一格。缺测还需核对下一道截面中所有移动都必须经过的公共部分。沿用半米格经验支持尺度和 0.47 m，无新库，新增两向线性扫描。未观测的任意曲折无法由该模型恢复。

新增测试修前 66 处失败，修后定向 165 项通过。288 组实测坝顶高差和随机扰动从 77 组错判降到 0，另 3000 组有理斜率、截断相位、实测低口与缺测从 8 组多取、2 组少取到全部符合湿格与池数。上述 18 组仍有 6 组误拆，0.40 m 高斯档仍漏 9398 格。回退此批可回到 3cda18e，须重做相同上游的初选、复筛和复核投影。

### CP03.2a · A 复审三 · 高脊与缺测交互 [通用规则]

独立复核将 4 m 坝缺口的两侧同时抬到 4.6 m，初选误并 601 格，复核跨池多写 301 格。另将低池内部两点设为未测也会消失整池。分开测过高差和缺测，仍不能说明二者叠加时正确。旧追踪把局部高差、沿坝同高、断点连续同时当作必要条件，远处缺测还会作废相邻全部肩部观测。

另对比 [形态模板命中](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_hit_or_miss.html)和[一维数字曲线的分段](https://www.dgtal.org/doc/stable/moduleGridCurveAnalysis.html)。前者复用 SciPy（BSD-3-Clause），适合固定形状，不能表达不同相位的变宽截面。后者参考 DGtal（LGPL-3.0）原理，自行用相邻左缘分组，不引入依赖。实测保留横向相对高差，肩窗中只看已有观测，连续三剖面见证的高点可以核对一格内的实测延续。无任何观测的肩窗不参与。起伏较大时，至少 3 道有独立高差支持的剖面才能给等宽直段作证。只有横向完整截面能决定宽度，实测低值中断直段。用已证实的整宽约束附近未测格，避免对随机缺测作横向扩张。短弯段仍用双向高程相容，限于未知通道。沿用原格距、3 格岸带和双向跨度，等宽分组最多 6 次图幅扫描。稀疏弯坝和低矮堤埂仍有歧义。

另造 4560 组变化高脊与缺测交互，旧候选 2143 组湿域或池数不符。仅把脊线转为二值支持虽能过此组，原斜坡回归仍有 32 处失败。分开判定实测和缺口后 4560、288、3000、7060、450 及另 900 组均通过。新增正式回归在旧候选有 32 处失败，包含复核追加 0 和实测低口合法追加 301 的配对。新候选定向 168 项通过。带均匀扰动无缺测的 9 组和额外误连 18 组均能分池，缺测叠加误连的 18 组仍漏 19674 格。上述组合重叠，不能相加为独立样本。回退可回到 48410ed 并重新派生所有水体凭据。

### CP03.2a · A 复审四 · 相邻多坝与旋转一致性 [通用规则]

独评在两个 4 m 坝间发现 1.75 m 的 75 格水池会被跨坝取肩误删，两个宽 4 格的坝间 50 格水池也会失去分区。横向半径未能覆盖 12 格的完整实测高平台。远端弯折影响另一端缺口判断，四转镜像中有四向跨口误写 241 格。独立复现后取消单向预筛，两端独立核对。删除已被调用方排除的全测高平移分支。

比较[外接框直径筛选](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.diameter_opening)和沿行有向检查（[SciPy 一维滤波](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.minimum_filter1d.html)，两者 BSD-3-Clause）。外接范围不保证高点逐行贯通。沿用 NumPy 和 SciPy，从完整实测剖面分别找峰和谷，连续证据须经过当前格，上下合计达到双向支持跨度加中心格，短图须贯穿图幅。成本为有限次线性扫描，增加峰谷工作数组。高峰不能越过实测高坝把相邻低槽当坝顶。中间一行缺测时，核对两侧各一道截面，排除同侧和已有实测可解释的横向空隙。单独把这一判断当永久禁区在 18 组均匀扰动、缺测和误连下多扣 42 格，保留分区见证要求。两个障碍之间的小片无法证明独立水体，仍可参与查找共同分隔的两侧大池，只关联障碍，不把小片当坝。

新方法修前 15 处断言失败，修后 172 项定向通过。另造 3120 组多宽度平台和 2000 组三池。冻结版分别 3084 和 1988 组达成按面积过滤后的分区，前版为 2495 和 1542+88，修后均达成。三池原解析图中有 100 组宽一格、逐行斜移的水道实际仅角接，按理想三池逐格仅 1900 组相同。另用四邻队列和不变的 24 格下限核生产预期，保留两个口径。4560、7060、3000 和原斜坡对照均保留。仍需验证非恒定宽度、遮挡及更复杂交叉结构，不将本批结果外推为真实水文精度。回退可到 8693452，重新生成分区及派生票。

### CP03.2a · A 复审五 · 短池、连续中槽及阶梯坝 [通用规则]

复审发现 6×6 高池被外围低地误扣，另有 25 格实测中槽因一侧缺测被误分成 12+12。它们在冻结版成立。另有旧问题，宽 12 列的 4 m 台面紧邻 4.6 m 坝顶，低池 300 格消失。原因分别是只核连续长度、以缺肩代替断水和只取最顶一阶。新的摘要绑定也需实际的陈旧交接和投影拒绝测试。

对比[连通面积筛选](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.area_opening)、[掩膜内传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)和[一维平台峰](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html)（均 BSD-3-Clause）。沿用 SciPy 标记 4 邻实测谷底，用原 24 格或已有连续链作证。环边只复核紧邻且有完整横断面高差的实测峰。只在缺测附近沿有效水格连续的面、相邻高差不超过 0.47 m 时延续谷底支持，范围最多原 3 格岸带。实测剖面参与核定缺口的宽度。每侧看连续上升各级的起始肩，两侧都须有高差，排除中间谷地，额外阶梯只在持续多道剖面时采用。新增有限次线性扫描及格网缓冲，无新增依赖。该判据不证明真实地物的水力联系。

前版在环池、双坝缺测、台阶试验分别有 170/3393、124/1716、48/1040 组不符，冻结版为 0、320、96。只用面积仍有 42 组环池失败。全域传播使含均匀扰动和误连的 18 组完整分池从 18 降到 6。把多级斜坡一律视为连续峰则 18 组全错。限制后上述三组无误，噪声 18 组都保持双池，仍漏 35622 格。另核 23 格中槽拒因为小片、24 和 25 格保留及子账本，补两处驱动摘要过期的拒绝验证。回退到 77ba754 时同步重算水面、复筛与投影。

### CP03.2a · A 复审六 · 分隔物的完整横断面和交点 [通用规则]

两类新回归能通过所有总数检查。第一类，中槽内三格从 −0.24 m 到 +0.24 m 再回落，相邻高差超过 0.47 m，但都与整槽相容，不能仅据此切断。第二类，十字坝交点没有裸露的双肩，漏掉的 25 格被反向用作整条坝的水位参考，产生 225 格假水。另有旧问题，双列坝仅一侧有误票时，水票子集只接触一个池，隔壁干坝会主导这个池的初估。

比较[区域邻接图](https://scikit-image.org/docs/stable/api/skimage.graph.html#skimage.graph.RAG)、[连通传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)、[全局填孔](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_fill_holes.html)、[分区中位数](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median.html)（BSD-3-Clause）。图不自带高程约束。仍用已有 SciPy 和 NumPy。谷地上局部峰只在高出本谷中位数超过上裁限时可作环边见证。仅在两段实测剖面与缺口另一端的实测回波一致时补充交点前的单格未知通道保护。横向看不到双肩时，沿每条来向各取原岸带半径内连续实测剖面的最低峰，遇低口或缺测停止，再要求两端在实测横截面上有相容位置，逐面及累计起伏都不能超过原上裁限。仅当水票脊线与同一干坝在公共面上有相容实测时，才让干坝参与两侧池号的查找。干格不会进入候选或拒绝数。增加按格扫描和有支持的谷区统计，不用稠密图。对多层桥、无证涵洞与无法区分的遮挡不推断水文连接。

在 1830 组交叉及内池对照中，原版 282 组不符，上版 374 组。全局填孔 397 组不符，另误删环池 1044/3393。只延续同高直段 288 组起伏假水未解。容许支撑向任意邻列传播会使 8 组最高高斯噪声全部误分区。最终双侧约束在交叉组均符合逐格真值，缺测交点、实测真口、实测高坝的 630 组复核排程从 56 组越区到 0。1728 组部分误票由 1002 组不符降到 0。直接合并所有干脊会使最高噪声档多漏 39 格，核对接触面后回到原 9398 格。六份同源格网与本轮冻结版一致。只表明覆盖这些构造和回放。回退至 c5faf0c 须重算初选、复筛、投影凭据。

### CP03.2a · A 复审七 · 封闭低池与交叉阶梯 [通用规则]

阶梯低侧虽已具备连续横断面，在交点又被单阶峰掩膜排除，导致 204 格水池消失。另一方面，中间高起的环堤不能允许外部两条较低的坝穿过去影响整个内池。两个问题都需先区分封闭区与交点再裁决。另补单臂正例，修改双侧交集为并集时应失败。

比较[面积闭运算](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.area_closing)与[逐分区最低接触高程](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.minimum.html)，均为 BSD-3-Clause。前者难以区分同面积的实测低池和漏检高台。选择 NumPy 与 SciPy 标记及线性归约。先保护有谷底证据的封闭面。交叉口两侧核全部已证的实测台阶，交点之后仍围合的面，只有所有内部格均有测量且不低于最低边缘超过原上裁限时才作高台。掩膜填孔只界定了内部候选，从不直接切断未知口或实测低口。图幅端若具有原岸带半径上的连续横截面或窄脊高差证据，纵向长度判定每端最多减去这一半径。图外没有高程或投票。增加按格扫描，不分配全图邻接矩阵。

新增阶梯交叉 1984 组，原版 426 组不符，前版 147 组。仅扩大交点可用台阶仍有 90 组不符。直接缩短所有近边扫描长度会使 9 组均匀噪声仅 3 组正确。由临边实测剖面约束后，阶梯交叉全部符合，均匀噪声 9 组仍完整分池。环堤接坝 1296 组从原版 72、前版 144 组不符减到 0，另有 1830 组交叉对照全部符合。18 组误连和均匀噪声都保持双池，漏格由 35325 增至 35999，仍须保留代价。没有由合成反例验证真实涵洞、天然河道或单个未知格的物理性质。回退可到 b906243，须同步重算初选、复筛与投影。

### CP03.2a · B · 裁后分区与水位证据 [通用规则]

原估计在只余一片时沿用裁前中位数，800 个零值仍可认作 0.4995 m。高干岸与部分误票重合时，同一个支持窗还会把岸当成主体。新流程把裁剪用的提议值和记录用的估计分开。可见干岸只约束水位，不能把有充分内点的水面向上拉。若提议显著高于岸，要求原有双岸检验和至少原 12 个贯穿两侧的实测低值段支持，才以这些内点重新提出裁剪中心。分裂时各池从头处理。未分裂时掩膜固定，按留下的实测点重算一次，中位数投影到上下裁限的可行区间。投影若移过本池的绝对中位差，保留中位数，记录冲突，禁止升为稳定。存入单精度前用相邻可表示数复核边界。再核对内点、岸证和模型支持，未改 24 格、0.47 m、1.2 m、1 m 或投票阈值。

对比 [GRASS 水面低分位](https://grass.osgeo.org/grass-stable/manuals/addons/r.hydro.flatten.html)（GPL，仅读方法，本次 14% 来自调研）、[删失数据似然](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.CensoredData.html)、[绝对中位差](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html)、[顺序统计量](https://numpy.org/doc/stable/reference/generated/numpy.partition.html)和[分组留出](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneGroupOut.html)（后三个库均 BSD-3-Clause）。删失秩估计依赖被删样本数和归属，易受错误分区影响。仅用已有 NumPy 和 SciPy，成本为按池扫描与中位数，外加每格 1 字节互斥拒因和 4 字节原池号。分区记录版本 2 覆盖误差裁剪、硬坝、缺测断点、小片、缺证及后续争议。复核前按原平面再生成并逐格比对，不由旧件补签新凭据。

在同一保留集上，误连、均匀噪声及缺测组合共 36 池，全点中位数、重新居中和 14% 分位的 MAE 约 0.165、0.165、0.622 m，受约束中位数 0.0119 m。另造 1800 组中预先指定可判的 96 组，前版 18 组不符，本版 0。高干岸误投的 144 组不再丢失整池，仍有 4 组误差超过研究对照 0.05 m。普通岸抬高 0.4 m 时，MAE 从 0.0329 降至 0.0094 m，代价是漏格由 4120 增至 6198。误连且有均匀噪声、无缺测的 18 组仍均分对，漏格 35999 增至 36899，MAE 0.01344 降至 0.00960 m。最高高斯档漏 9398 格，MAE 0.00702 变为 0.00703 m。得失分列，不推断实景精度。

水尺与水线另作研究接口。合成留出 6 组共 30 池，按足迹、轨迹和测期去重后用分岸中位数等权，MAE 0.00226 m，全点 0.02333 m。百倍复制单岸时去重结果不变。不相容的同期区间不合并。生产没有相应同期测量源，不把普通干地或占位面算作水尺。回退至 334eaae 时同步回退记录与格网读者，并重新生成初选、复筛、投影和派生场景。

### CP03.2a · A 联合复审 · 图幅边界处的实测槽底 [通用规则]

交叉坝和内池叠加时，要求槽底在图内完全封闭会抹去通边渠道。独评的 184 格连通实测槽在一次误票后完全消失，另使合法追加的 8 格失去投影。此项在冻结版成立，主因是把图幅边界解释为可以被坝顶跨越的外部区。用 B 版复现，单独调整 A。给双臂求交补原语测试，改成并集时实际触发失败。

比较 SciPy 的[补集灌入](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_fill_holes.html)与 scikit-image 的[允许触边的区域极小值](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.local_minima)（均 BSD-3-Clause）。不增依赖。已有的实测谷底证据按面标记，实际有一圈四面相接的低值格，或两个轴均有实测上升沿，才可阻止交叉臂压过该谷底。此条件表达二维面或有端点的实测槽，限于交会处。只计图内高差，不在图外虚设高程。增加一次标记与面扫描。整个图幅延伸的一格宽、无实测端点的槽和坝面起伏仍可能不可辨，须保留局限。

3888 组通边变形含重合输入，原版 0 组错，上版 288 组错。直接排除全部谷底虽修复通边，却使 1984 组阶梯交叉错 124 组，1830 组起伏等交叉错 288 组。按触及两边判断也仍错 34 组。改用实测上下关系后三组均无误，复筛、复核和子账本补测通过，634 组共同报表与 12c868c 全部一致。回退至 12c868c 后重算初选、复筛及派生观测。

### CP03.2a · B 复审 · 实测支撑、原池编号与复核前置条件 [通用规则]

同一低侧只将一行的缺测从 8 格改到 9 格，旧的全实测连续段就只剩 11 条，整池跳往高侧，普通干岸高 0.47 m 时还会误升稳定。对比[连通标记](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)与[受限形态重建](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.reconstruction)（BSD-3-Clause），区分掩膜和读数参照 [GDAL 有效性掩膜](https://gdal.org/en/stable/development/rfc/rfc15_nodatabitmask.html)（MIT）。保留本池上直接相向的截线，缺测可属于已判湿面，不能算测量。每条获计的截线须含实际内点。无观测整条、异高断面和内陆斑块不能当作双岸读数。仍须有双岸和原 12 点支持。以现有 NumPy 做行前缀计数，不补插高程。2560 组不同比例、缺测形状、岸高和偏差组合中，未达到解析掩膜与水位的从 572 降为 0，误升由 208 降为 0。含重合变形。634 组共同报表不变。另有稀疏区和极少数高点的置信约束，不能由此推断真实缺测部位的水深。

查出复筛只复算原有稳定池，临时池换测量面仍能进入落盘。删掉分区与拟合字段再改行和格网水位，曾可用重新投影取得错误水位。改为原生分区在复筛前按输入面再生成，逐格核验初选和复筛历史，缓存岸证不能用来授权。W2 写入和复开均要求版本化分区。完整观测的旧临时提案只可预览，旧水面不能被重新签发为新版。争议池号与活跃池号互斥，临时子号从全部历史原号之后发。保留投影计划与落盘的分别检查。付出一次初选的时间和缓冲成本，不加新依赖。

追加的 28 组流程旧输入为手填无分区件，原有 7 个成功复开预期现在明确失败，全部旧件未发凭据。这一组不再验证写入中断。另用当前初选、原掩膜及两侧原水位构造有来源的父件，对候选改用复核专用票、早期限制由可用掩膜给出，原检查断言保留，7 组合法写入复开，12 组计划损坏、5 组落盘损坏、4 组复开损坏均被拒。原有 72 组分池、192 组阻隔、32 组分组、16 组损坏加正例另跑，保持原判据。回退到 8bc401d 需停用旧授权入口并重建本批下游。

### CP03.2a · A 复审九 · 先计连通槽底，再核交点和缺测角 [通用规则]

全实测 40 格直角槽的转角 4 格没有完整水平或垂直横断面，先分别筛选两条 18 格直臂会使槽底失去保护。上轮通边修复对直槽有效，仍会丢整条弯道及复核的端部两格。比较[区域极小值](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.local_minima)、[最小值滤波](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.minimum_filter.html)与[击中击不中变换](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_hit_or_miss.html)（BSD-3-Clause）。不增依赖。仅靠高低格的转角形状不能区分外角和弯道内侧。以已有 NumPy、SciPy 按面看下落，连通低地必须有实测横断面、24 个实测支撑和二维面或两个轴的实测上升沿。缺测可连接已有湿面中没有物理阻断且至少碰到两个实测低格的部分，不计入读数。此判据仅限制局部峰及交点，不能撤销完整高坝。缺测外角另需两条测得完整肩部的坝臂，各延续一个原岸带半径、互相相容且共同肩点更低。测得低口不封。代价为格网标记、局部滤波和固定方向扫描。

3920 组直角拐弯对照，原版 60 组不符，前版 363 组，修后 0。另 1920 组弯道及遮挡变形，原版 264 组，前版 138 组。只看测得的连通分量仍错 138 组，允许缺口参与连通后余 32 组外角多认一格。只要求两个高端点会错 576 组且改变一份实景格网。验证实测方向和共同低肩后全部符合，634 组共同报表和六景格网与 5bdaee0 一致。端面、断点与缺测角三处变异均被测试检出。方向和端部在合成输入可判，真实遮挡下的水力关系仍未实证。回退至 5bdaee0 后重新生成初选、复筛、投影和子件。

### CP03.2a · B 再审 · 近岸实测分量与发布入口 [通用规则]

上一版把截线数当成读数下限。仅增加一列岸线缺测，即使低侧仍有数百点，估高也会跳到另一侧。比较按完整截线计数、只看低侧连通、按同一低侧分量汇集观测，同时核对两个方向端部。采用 [SciPy 标记](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)和现有 NumPy 前缀计数。低侧须在本池，有相向可见岸，排除岛，至少 24 格、12 个真实内点，两个岸端在原 3 格岸带宽内各有实测支持。两端可以来自该分量不同截线。只要求同一截线某处有读数会误采缺测带包围的内陆低区。可信双岸低于全部读数且超过上裁窗，或存在有支持但无法由单一水位解释的两簇时，保留推断并限制置信。比较[全局直方图分割](https://scikit-image.org/docs/stable/auto_examples/applications/plot_thresholding_guide.html)与[保留集排序](https://numpy.org/doc/stable/reference/generated/numpy.sort.html)。后者只在跨度足够时查两侧各有 12 点的实测空档，按原上裁窗标记冲突，不切池。上述库均为 BSD-3-Clause，无新增包。代价是局部标记、前缀和及必要的排序。

4200 个组合中预设可判 988 个，上一版错 256 个，要求 12 条完整截线的变体错 192 个，采用方案 0 个。原 2560 个缺测组合正确，634 个共同评估结果与 133bf01 相同。压力集另有 13 组稳定高侧命中诊断警报，岸高与主读数差 0.46 m，低侧仅 0 至 11 点，输入不足以断言主读数错误。未改全局容差。无分区的旧件在发布新场景前即拒绝，避免进入后续复核才被拦下。回退至 133bf01 后重新生成分区与复核件，旧件保留为只读。

### CP03.2a · A 保护条件补测 [通用规则]

独评发现转角两臂的实测高差及共同低肩条件即使失效，上版测试也可能仍通过。保留四向同高缺角对照，另对不等高坝臂沿程与整臂两种输入，核对初选、复筛、复核提案逐格结果。函数级独立检验低肩缺测、实测高肩、短臂及已观测开口。分别去掉两侧高差限制、共同低肩高度和实测要求，四个变异都被检出。只追加测试，未改生产。

### CP03.2a · B 第三次复评 · 直接双岸对背景地面的约束 [通用规则]

外围实测干地的数量可以远大于真正接触水面的岸线。保留原 3 格背景带及 18 分位提议，同时只用有实测接触、外侧相向且截线有效的双岸限制候选。两岸都低于拟合值且超过原上裁窗时，在初选先检索本池有效的低侧分量，在固定保留区再验置信。不能以岸高减常数充当测量。对比 [SciPy 邻面膨胀](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_dilation.html)和[距离变换](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html)（BSD-3-Clause）。前者只构造直接接触的筛选掩膜，不膨胀障碍，后者记录近点需要额外的整图距离与索引，对本题的公共边并无帮助。必要时多算一次岸证，无新增依赖。

1200 组背景与近岸对照，544 个预设可判组合中冻结版错 163 组，上版错 87 组。只对最后一对岸限高仍错 42 组。只用第一圈干岸估计可通过，但实景一份格网少 1 格，另有 57849 个共同湿格改变标高。双岸约束试验 544 组均符合，634 组共同结果与六景逐格输出和 366d32a 相同。另有新缺陷，排序空档的上端多取一位，令仅有 11 点的组也算 12 点。改成空档右边实际点数，补两端 10 至 13 点、保留 30 至 33 点的置信检查，以及两岸端部与小于 24 格的区域反例。回退至 9188c27 后重算初选、复筛和派生凭据，注意原有的误升与误降。

### CP03.2a · A 追加混合缺测测试 [通用规则]

已观测开口同时在远端缺一个读数，避免全测提前返回掩盖对局部有效性的检查。四转测试正常通过，去掉逐格有效性条件的变异被检出。不改变生产或原有断言。

### CP03.2a · B 稀疏内点与相向岸 [通用规则]

稀疏估计的 12 点界限用于确认强支持。以 9 或 11 个测点的低池为例，背景干地可把与双岸一致的读数全删，也可把原本与岸冲突的少量内点全收。直接取稀疏中位数会破坏现有冲突保护，40 项子例和末端测点保护均失败。比较[样本极差](https://numpy.org/doc/stable/reference/generated/numpy.ptp.html)与[中位数及稳健残差](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html)，另考虑[随机抽样拟合](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.ransac)（均 BSD-3-Clause）。只有极少数点，不另定内点比例或引入抽样。稀疏时只让直接外岸参与背景判断。可复核的两岸均在原上裁容差内时由实测中位数提议，其余保留原裁剪及稀疏冲突否决。没有直接岸等同于无岸，禁止借用岛高。等级仍受原稳定支持下限约束。复用接触检测，额外代价只发生在稀疏岸带，无新依赖。

3600 个组合中可判 610 个，冻结版错 272，上版错 188，采用方案 0。另 768 组形状变化，只看第一圈仍错 192 组，验证相向岸后全符。无直接外岸时 144 组从 80 个错误降至 0。以极差限制初始提议会让单个高点取消正常支持，162 组长窄池仍错 108，先验相向岸和中位数再按原界限裁剪后为 0。634 组共同评估及六景格网保持不变。另补内部低岛与固定保留区最终复算出冲突才降级的测试。退回 76cd81a 需重新初选并重算派生件，恢复原风险。

### CP03.2a · C 按可达旧分量授权扩张，按完整原池核验撤回 [通用规则]

旧整池拟合让被阻的 24 个测点给 96 个无测点的旧格授权。先按实际道路、实体、既有争议、物理禁区、高程窗和唯一归属确定本池有效种子，再分别拟合面连通分量。沿用 24 个实测点、1 m 支持窗及原坡度和多视阈值。复核票只参与分类。扩张须从同一合格分量上有正票的前沿出发，新增路径每格有正票。整池撤回单独使用原临时池全量读数、坡度和逐格显式干地证据。稳定父池只可新增临时子池，调整禁写并在复开时再次明确拒绝。

对比逐源[掩膜传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)、[标记分水岭](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.watershed)及[连通域窗口](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.find_objects.html)（BSD-3-Clause）。保留原逐父池调度及唯一归属裁决，不能用距离破除所有权冲突。扩张域一次标记，面接触归属到有证据的本池分量。多个合格分量触及相同扩张域时按扫描号记录一个可验证来源。增加少量逐格数组和局部拟合，免建稠密图，无新依赖。

5280 组变形含重合输入，独立遍历指定 1944 个阳性。旧整池错 728 组，直接排除保护格后整池合算错 768 组，要求每个旧格都有新票会改变合法分量，错 1176 组。采用方案误增和漏加均为 0，应加 78480 格全保留。另跑 48 组合成盘流，28 个写入，8640 格加 1296 减 720 等于 9216，调整 0。144 次破坏被独立读回检测。原参数 72 组与新版凭据 7 组控制逐格复核通过。测试使用合成投影，几何与现场另验。

复核记录保存帧组及逐池证据标识、父分区版本、分量、实测支持、拒因、实际保护掩膜和新增来源。时间戳仅表示运行时刻。同一组票不能累加成新证据。区分原生争议与未决格，发布摘要及复开分别核对。票组、授权、检查器版本变化后旧票重采；回退至 2c34b96 时禁用未经本次分量校验的落盘。

### CP03.2a · B 统一提议与稀疏冲突的岸证作用域 [通用规则]

提议阶段缩小了干岸范围，裁后冲突还在使用诊断宽带。仅加入一个隔空的远地点就能把 1597 格临时水全部撤掉。把参与估高的岸带定义移至调用方。少于 12 个内点时只取直接接触的外岸，其余允许沿连续实测干地向内陆再走两步。宽带样本量另作诊断。孤岛、缺测隔断后的干地均不能凭距离影响估高或触发稀疏冲突。

比较 SciPy [全域传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)、[带掩膜的限步膨胀](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_dilation.html) 与 scikit-image 灰度重建（均 BSD-3-Clause）。限步传播只占局部布尔缓冲，沿用既有三格范围，无需额外依赖。384 对多层内点、远地与孤岛变形，冻结版改变 208 对，上次改变 144 对，只限制稀疏输入仍改变 48 对。只判断有没有直接岸和逐步限定连通的方案均为 0 对，另测有直接接触却隔空的第二条带，仅后者排除无关地面。补测正负两侧裁窗、内岛与真实低外岸并存、连接通路和远地不变性。回退 a0363bd 时须重算 W1 及下游，注意恢复旧版远岸影响。

### CP03.2a · C 拒绝错误测量来源并核对复核摘要 [通用规则]

旧拟合允许单行密度通过 [NumPy 广播](https://numpy.org/doc/stable/user/basics.broadcasting.html) 充当整池实测，18 行共 180 格被撤回且复开通过。仅查形状还会接受同形全零计数并授权 36 格。要求每个格都有独立存储位置，按原生产者的计数范围和测高来源复核。点数和深度同意次数各用各自分母，保留历史整数宽度及纯拟合数组入口。原生含分位数的格网按 domain.grade 的已选来源[逐格相等](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html)核对，紧凑测试件只能核必要条件。两种方案均用现有 NumPy（BSD-3-Clause），增量为顺序扫描和短期数组。

参考 [SLSA 的输入依赖清单](https://slsa.dev/spec/v1.1/provenance) 及 [Reproducible Builds 环境记录](https://reproducible-builds.org/docs/recording/)，只借鉴方法，未引入工具或代码，不宣称通过外部认证。仅记录环境或顶层脚本会漏掉上游实现变更。复开签收与摘要发布改用同一驱动清单及协议摘要，旧回执失效。沿用 Python [JSON](https://docs.python.org/3/library/json.html) 按键排序区分布尔和整数编号，成本为小型记录序列化。未决和争议独立显示，纯撤回不显示新增依据。

20 组错误密度或来源不能写出成功回执，保留合法撤回。当前签收通过，逐项改动驱动、协议、复核或检查脚本后均禁止沿用旧签收。新增对角接触、同一父池多个可用来源、实测支持下界、授权与守恒故障测试，12 种单独变异均检出。5280 组授权、48 组合成写读与历史盘流同口径。网页用三组盘流重放，争议均为 108，未决分别从 72 到 36、72 到 0、0 到 0。回退 43c3783 时须重新采票，旧版本缺少上述核查，禁止发布其未验证摘要。

### CP03.2a · A 限制槽底连通证据跨越缺测肩部 [通用规则]

前版将弯槽内两侧都有测点的缺格用于槽底连通，未验证相邻实测高度。坝顶局部下凹恰遇侧面缺测时会借用池底面积，抹去分区证据，再经估高整池裁掉。逐格复开定位到变高脊 4560 组中自 133bf01 起回退 45 组，共丢 13251 格，均为失去一池，无两池合并。旧研究脚本按池数减少给出的 merge 标签不用于定性。

完全禁止槽底跨缺测关联可修复上述例，但 1920 组弯槽中有 106 组退化，原转角测试也失败。改为对缺测点所有相邻实测槽底使用 [最小值](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.minimum_filter.html)和[最大值](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.maximum_filter.html)判断是否在原 0.47 m 台阶范围。SciPy BSD-3-Clause，局部缺测存在时临时使用两张高程图。只约束槽底证据，不改水域四邻或赋予缺测点高程。

修前新增断言失败 9 次，修后 260 项通过。4560、1920 和 3920 组全部符合，另造 3168 组波动坝顶与缺测肩部交叉验证从 339 组失池降至 0。原 45 组经初选写读、复筛和再次核验逐格恢复。634 组共同摘要及六景格网无变化。回退至 815aa6f 即恢复这一退化，需重筛并废弃后续票据。

### CP03.2a · B 估高约束只问直接外岸，稳定判定保留宽带否决 [通用规则]

上一批的提议和稀疏冲突已共用连通岸带，但调用相向岸判定时传入了全部测点。隔空地面可通过旧两格方向统计抹掉低岸反证，导致 3552 格整池误拒、560 格低水变成 1600 格高水，或把原本冲突的 1600 格全部误升。内岛和全遮挡测点也可触发。将初值、上界和裁后复核所问的岸对统一限制在实际接触的可见外岸。最终置信与复筛继续使用原有宽带冲突否决，宽带无权调整标高或代替实测高程。

复用既有邻接与孔洞排除，比较按全部干点过滤、忽略宽带约束以及对直接接触限定作用域。396 对背景切换中前版改变 156 对，仅过滤干地仍改变 156 对，其余两种均为 0。另测 1008 个不同直接岸读数、长度及方向组合，面积无差异。选择保留直接岸之间的冲突检验，避免移除近岸反证，范围内继续使用同一组米制阈值。仅在需问岸时生成局部接触掩膜，无额外依赖。

原新增三组回归修前均失败，修后定向 263 项通过。原 384 对无岸变形、历史写读、48 组合成复核，634 组共同摘要与六景结果均保持。回退到 1becfc6 后隔空测点仍可能影响本池，需重新生成下游来源和票据。

### CP03.2a · C 复核原池的相机支持上界 [通用规则]

每个深度格在 observation.grids_from_depth 中按[唯一格号](https://numpy.org/doc/stable/reference/generated/numpy.unique.html)先合并。一次注册图像对一个格最多提供一份深度记录。[COLMAP 图像索引](https://colmap.github.io/format.html)和工程相机表均按注册图像核对，不能用相机内参数量、图像编号最大值或实际投到水面的帧数代替。沿用现有 NumPy、COLMAP 读取链（BSD 许可），没有新依赖。写入前在既有相机集合及已绑定格网上增加计数扫描。复核观察计划允许只读预览，不构成授权。

比较只核整数上限、按本次投影帧数和按注册模型图像数核对。仅 8 帧注册却声称 12 份深度同意时，旧检查可将 180 格撤回并签收。改为 12 或 18 帧注册、仍仅 8 帧投到本池，应允许测量充分的撤回。按投影帧数设限会错拒。对照 11 组，有效撤回 4 组，合法无改动 1 组，其余 6 组均拒。同步检查原票的遮挡、可见及分类数量，融合点云点数独立。

保留上次 8 帧却声称 12 份支持的补充夹具作为拒绝对照，原 7 组成功写入不再采信。另补模型帧足够、复核票数不变的夹具，原来 7/12/5/4 组合法、计划坏件、写坏件和复开坏件的检查全部重跑。原有与上游密度无关的正式测试保持不动。上次整套 48 组补充盘流增补注册表后同口径重放。回退 aa5c245 时不得沿用旧支持计数放行写入。

### CP03.2a · A 以槽底本身的高度和连通范围限制借证 [通用规则]

弯坝内的高凹口可与较低的横槽连成一体，单凭槽的总面积就能取消缺口处的实测阻断。改为对够面积的槽使用已有槽内中位数和上裁窗，短槽保留原有连续实测链。5904 组弯坝压力由 20 次失池降为 0。完全取消槽证据会破坏原有 19 个断言，取消短槽连续性还会误判 23 格小片。

上一版逐点限制缺测两侧高差，两个相邻缺格仍可分别只有高测点和低测点，合在一起连通不同平面。按后续相同的四邻[标记缺口](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)，按整段实测接触的极差判定，缺测不增加支持数。比较全部禁用邻接缺口及逐点极值。前者误封同高底面，后者在 1920 例中丢池 30 次。选择整段极值，0 次失池。仍有 960 例各一格未测尖端被标为未决，逐例补回实测低程均恢复。与无条件[面积闭运算](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.area_closing)相比，不填真实低口，不外推高度。SciPy、NumPy 已有依赖（BSD-3-Clause），缺测时增加局部标签与两条按区域计的向量。没有新增库。

三个新测试在 1f55386 失败 25 个子例。候选 268 项通过，历史回放、共同 634 组与六景保持。另 1296 组含全坝误票与变高、缺测，完全符合由 962 升至 993，失池 58 降至 20，缺测坝口仍有 98 次误并，需另查。回退 1f55386 会恢复上述借证，需重算分区并废弃下游回执。

### CP03.2a · C 父票必须来自可同时成立的逐帧检测 [通用规则]

原始水投票先计两个模型各自阳性，再将有冲突的帧从净水票中去掉。复核投影则在计单模型票前排除了冲突帧。两版都满足净水票不超过两模型票之和，只有原始投票能在单模型阳性上超过净水票，但也不能超过净水票与冲突数之和。此前仅核总帧数和正向关系，14 帧中 7 水 2 冲突，单模型从 9 改为 10 就能从无新增变成写入 36 格并签收。若直接限制单模型不超过净水票，会错拒 8 水 2 冲突 10 阳性等合法样本。

用 Python [逐帧枚举](https://docs.python.org/3/library/itertools.html#itertools.product)合成 1 至 4 帧所有可达计数，与精确约束双向比对，补充 14、65534 帧控制。生产用已有 NumPy 显式[扩宽整数](https://numpy.org/doc/stable/reference/arrays.promotion.html)，复用整型加法结果，避免 uint16 溢出。无新增依赖。40 组写读中错误签收从 12 降为 0，20 组合法新增仍各 36 格，4 组合法不写，其余 16 组不可能计数均拒。269 项通过，历史组、634 组及六景同口径保持。

此处只解决原池的检测与净票关系。复核投影仍需另查逐帧与逐格之间能否同时成立。回退 e861ef7 会恢复不可能计数放行，必须重新核验父票和投影。

### CP03.2a · C 复核帧与格的共同观测记录 [通用规则]

逐帧与逐格的总数一致，不足以证明每个分类都来自可用帧。三个互斥类别（正票、有效非正、遮挡）分别通过二元矩阵的边际检查，仍可能没有共同分配。对三格三帧尾段枚举 19683 种分配，错误输入无解，同总数的合法不写与合法追加分别有 3 个解和 1 个解。对照[三色网格重建的复杂性研究](https://arxiv.org/abs/0904.3169)（只借鉴结论，无代码），直接从采样记录验证，无需反推分配。

比较仅按帧数与总数、七种类别合并的二元容量核查以及逐帧直接记录。前两种对三组四转的不可能计数分别错误放行 12 和 4 组，每次都能写出 36 格。另 16 组新记录损坏只由新读者识别。52 组中 28 个坏件全拒，12 组合法各增 36 格，12 组合规无改写。既有 48 组盘流、三组历史盘流及 634 个样本和六景重筛无回退。补注册来源、父票形状、宽整数及事件变异，另 14 处删改各自可检出。

在 [NumPy 位打包](https://numpy.org/doc/stable/reference/generated/numpy.packbits.html)和[按行稀疏存储](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_array.html)（均 BSD-3-Clause）之间选择后者的布局。无需新库或帧数乘整景大小的稠密表。原投影直接写入按帧名排序的本地足迹序号和状态，每条投中记录未压缩 6 字节。复核与复开重建全部九栏、八方向、正方向、逐帧格数，并核与池、帧名和父件共同绑定的摘要。混合观测不能只靠合计取得授权。对有完整本版来源的紧凑数组，仅当三类覆盖关系分别是所列格与帧的完整笛卡尔积、单格分类一致时才可按帧组作证，不捏造每帧方向。

分类身份仍采用第一版，内含独立版本的逐帧记录或一致帧组说明。缺字段、缺新来源或沿用旧凭据不得签发。回退 12194db 须重新生成观测和复核，不得以旧读者签收新记录。

### CP03.2a · C 水体观测核对生产标定与像素对应 [通用规则]

相机文件和去畸变回执各自有摘要，仍可能在采集前已经不配套。等长深度图换行宽也会让前景遮挡落到别处。12 台合成相机、每帧 252 个投影的对照中，原姿态不写，合法重新登记新增 36 格，有遮挡不写。只改一帧平移或只改深度头都能错误新增 36 格。九组不一致输入，单查来源仍放过五组，单查尺寸仍放过四组，合并后全拒。原生投影、掩膜解码、写读和父件链接实跑，上游执行记录、建模与质检为合成夹具。

沿用 [COLMAP 相机与深度格式](https://colmap.github.io/format.html)、[去畸变工具](https://colmap.github.io/cli.html)和既有校验函数（COLMAP 核心 BSD-3-Clause，外部依赖各有许可）。不重新估计姿态。归档检查可单独预检深度命令，完整观测及复开必须有标定文件，核对原回执、计划、来源与对齐。投影还核对范围、逐帧账本尺寸、相机和读入深度矩阵。成本是读取稀疏模型和已有账本，无新依赖。旧批次缺标定不得直接签发。若需重建，隔离重做去畸变，并逐帧独立核对注册子集、像素摘要、位姿、内参及旧深度对应。回退 1128bdf 须重采复核票，并在外部先执行同等核验。

### CP03.2a · C 观测域、融合与分类来源 [通用规则]

同形格网可能有不同原点。深度或姿态的单件记录可复核，也不能证明仍是本次融合的输入。只替换语义批次及其帧记录还会使复核和初选观察不同内容。将登记清单、测区和参考系与首装前的 map 对齐，逐项验证原有融合输入、网格点数与裁切数、语义批次与投票帧数。装配若改动地形，复算屋顶下的高程修正，其他格网、域和分类证据仍须一致。沿用已有点数范围校验，兼容 64 位整型保存的旧计数。

对照 [GDAL 仿射格网](https://gdal.org/en/stable/tutorials/geotransforms_tut.html)（核心 MIT）和 [Rasterio 像素中心变换](https://rasterio.readthedocs.io/en/stable/topics/transforms.html)（BSD-3-Clause），继续用原生米制、行向正 y、半格中心与固定格距。两库均不新增，避免引入坐标换向及外部二进制依赖。复用既有融合验证，代价是再读云、可见性及网格证据。不改变配准、融合或投票算法。

12 台合成相机经真实投影、计划、写入、复开，融合执行及成景模拟。53 组中原版本放过 31 组错误输入，各误增 36 格。只验域和融合仍漏 6 组。联合校验拒绝全部 43 组错误输入，5 个正常对照各增 36 格，另 5 个保持不写。缺原始生产证据须按来源重新生成。回退 9bbe808 要重做投影与复核，此前读者不检测这些失配。比较生产记录可以拒绝错配，无法证明相互一致的一整套外部替换件经过真实执行。

### CP03.2a · C 子批共享输入复开 [通用规则]

仅从父批重放，无法发现子批的观测链接被改到另一套输入。签收时再对当前子批直接做摘要，会承认已经换错的几何。比较 Python 标准库 [Path.readlink](https://docs.python.org/3/library/pathlib.html#pathlib.Path.readlink) 的直接目标检查、[samefile](https://docs.python.org/3/library/os.path.html#os.path.samefile) 的最终对象检查及[文件摘要](https://docs.python.org/3/library/hashlib.html#file-hashing)（PSF 许可）。同一文件可从不同父批间接到达，光查最终对象不能证明交接关系。复用结构阶段共享清单，提交前逐项检查直接父链，复开时同时核对观测绑定，展示时对照已签收结果。保留不含完整上游的局部账本检查，不能用它创建整景索引。

同一合成扩张 36 格，首次复开前的 65 组断链、等字节复制、绕接、换件，旧检查全漏，只重算来源仍漏 30 组。只检查直接父链能拒绝上述变体，但首次签收后 13 次原位换件仍漏 10 次。联合检查覆盖这两组和签收后 65 次链接变更。另在写出中绕接 18 项共享输入，保留中间诊断，拒绝完成记录。未扰动的对照仍能签收。核对包含融合文件和来源清单的读取代价，逐帧原始观测与已采集投票分开追溯。回退 48c446f 需按该版重建投影和子批，不认可新签收。

### CP03.2a · C 投票读取的实测格网 [通用规则]

相同点数、形状和测区不足以证明两个格网来自同一融合。正常工作流按步骤核收输出，试验中 24 组测量步骤输出改变均拒绝复用。分步直接接续时，投票原先会接受另一批的同尺寸实测格，平岸与高岸的 72 格扩张裁决可对调。单验云格摘要能拦下 4 组单文件替换，连旧收据一起调换仍可通过。

格网生成前后核对来源，将融合、采集清单、标定与测区绑定到测量结果。投票按同一份压缩文件快照验摘要、解码、核计数，再将这次测量和分类输出一起登记在地图域内。首装、复筛装配和复核均核对实际地图输入。没有分阶段来源的单目录数组计算仍能独立运行，无法提供可装配的测量凭据。旧批需从测量和投票重生，不能给旧件补签。以本地可信生产者为前提，摘要不证明原始观测的物理精度，也不防联合伪造整条生产链。

比较 [file_digest](https://docs.python.org/3/library/hashlib.html#hashlib.file_digest) 复读与 [BytesIO](https://docs.python.org/3/library/io.html#io.BytesIO) 快照（Python 标准库，PSF 许可）。消费时用后者和 [NumPy load](https://numpy.org/doc/stable/reference/generated/numpy.load.html)（BSD 三条款，禁用 pickle），增加一份压缩文件的瞬时内存，避免哈希后重开读到另一件。后续只验摘要的阶段沿用流式读。两个合成测区共 60 组，原分步接续在 52 个异常中放过 36 个，另 4 个移位已导致初选错误。联合检查在复核采集前全部拒绝，合法高岸 4 组新增 0，平岸 4 组各新增 72。相同 634 组合和历史七景投票重筛的水体格位、标高与前版一致。

### CP03.2a · C 首装核对实际 W1 水面 [通用规则]

两个初选各有 180 格，水体账本可以完全相同。仅换水面文件后，单步首装能把水面整体错放；另一对 162 格亦然。复筛已有重建检查，流程的投票收据也在 48 个输出改动中全部拒绝复用。单独调用装配仍需验证水体。

按地图的生产阶段从当前票面重建初选或复筛结果。复用 [NumPy array_equal](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html)（BSD 三条款）的逐格比较，另验类型与有序账本字段。与单看原有 [file_digest](https://docs.python.org/3/library/hashlib.html#hashlib.file_digest) 记录（PSF）相比，在脱离调度的装配入口多一次计算，能核对本批记录是否由本票面产生。复筛仍排除仅供展示、受数值库影响的斜率拟合统计。

两组位置互换、两阶段和对照共 104 项。只验池内账本漏 96 项，检查候选归属后漏 64 项，复用宽容旧岸证缓存的复算仍漏 12 项，完整阶段检查 96 项全拒、8 项合法通过。合法与单件错位对照执行真实装配和几何入口，其他变体检到算子启动前。旧输入的兼容阅读不授予新装配权限。

### CP03.2a · C 把校验与读取放在同一份输入上 [通用规则]

点云在场景打开之后、格网生成时短暂被另一份等点数等范围的点云替换，结束前又恢复，会把两种边岸在补水中的 72 和 0 格互换。此例要求外部并发改写。两个测区各做平、高对照，打开时、解析前、深度采样时和投票时分别换件，另保留原件对照。共 20 项。解析前把路径原子替换时，即使读取前重算摘要，仍有 4 组裁决反转。用同一快照校验与解析保住 4 组对照和 4 组已取得正确快照的解析，其余 12 组在受影响的凭据生成前报错。与测量和投票的收尾检查共同使用。

沿用 [plyfile](https://python-plyfile.readthedocs.io/en/latest/usage.html) 1.1.5（现有 GPLv3 依赖，本次不分发包）。对比 [BytesIO](https://docs.python.org/3/library/io.html#io.BytesIO) 和 [TemporaryFile](https://docs.python.org/3/library/tempfile.html#tempfile.TemporaryFile)（PSF）。大点云采用匿名临时文件，拷贝时流式计算摘要，保留映射解码，需要临时空间约一个点云。实测约 232 万点逐项字节流解析 23.34 秒，私有映射 0.41 秒。三种规模到约 2890 万点均与原读法的坐标、颜色数组逐字节一致。计时受缓存影响，不推断原读法更慢。单帧深度用 [NumPy frombuffer](https://numpy.org/doc/stable/reference/generated/numpy.frombuffer.html)（BSD 三条款）只读逐帧快照，核对来源、长宽、长度及有限性。未改变相机配准、解算方法或判据。完成后的文件仍需由上游保管。

另将两项来源检查的空占位夹具换为合法空水域并保留原断言，避免前置判据缺失时只检测到下游读文件异常。原 27、16、本轮 7、11 项定向判据变异均由断言检出。

### CP03.2a · C 从复筛批核对到装配实际读取的地图 [通用规则]

复筛地图改链到初选时，先解析最终目录会丢失调用批的身份。现场算子合成试验中，已转争议的 180 格和 216 格会全部复活，连续地形也会继承错误结果。保留首装和连续地形的合法继承，复筛批必须持有自己的地图，连续地形逐级核对直接父件与交接版本。两个测区共 12 组合法、14 组错接或断链。原先漏 10 组，现全部按预期处理。

两份装配副本相同也可能与验过的源不同。两个布局分别试整格错位、等量换池、水位改变以及其他图层变化。共 168 组，8 组合法均通过。原来漏检 160 组，其中 24 组影响本次装配的水域位置或水位。仅比较副本漏 32 组。改用校验前记录的摘要，同时检查基底和装配副本，160 组全部在地形计算前拒绝。使用 [Path.readlink](https://docs.python.org/3/library/pathlib.html#pathlib.Path.readlink) 与现有 [文件摘要](https://docs.python.org/3/library/hashlib.html#hashlib.file_digest)（PSF），增加地图线性读取，不依赖路径时间戳。保管方仍须隔离已验证输出，检查不监控后续任意写入。补测了投影接收转置深度形状的防线，独立于解码器的前置校验。

### CP03.2a · C 校验投票实际使用的相机 [通用规则]

同一批云和深度，投票前把相机主点横移一像素，湿格总数仍为 180，错加和漏失各 18。上游完整重启和下游投影可拒绝持续错件，单独启动的 W1 仍会使用它。投票后恢复相机，W2 还能签收 54 个新增格，结果漏 18。错四像素可错加 36、漏 72。另测一帧外参偏移，W1 多 18，W2 最终正确，两类分开统计。这需要外部改件。

按照 [COLMAP 格式](https://colmap.github.io/format.html)（本地 pycolmap 4.2.1，BSD 三条款）二进制优先规则，直接验证原路径和经 [TemporaryDirectory](https://docs.python.org/3/library/tempfile.html#tempfile.TemporaryDirectory) 与 [copyfile](https://docs.python.org/3/library/shutil.html#shutil.copyfile)（PSF）核验私有副本两种读法都挡住 30 组已错件输入。只在解码时替换路径的另 10 组，前者全错且最终 8 组签错，后者全对。8 组原件及重新生成对照均保住平岸新增 72、高岸 0。保留原相机解算和投影，核对本次解码的标定文件全集，并阻止已打开的视图套用新一轮观测凭据。只用原有依赖。三组二进制测区共 1869 台次，视图名、内外参和尺寸逐字节相同。最大组单次临时空间约 182 MB，热读两次约 0.67 和 0.73 秒，原路径热读约 0.51 秒。旧测量须由核实过的输入重建才可作为本阶段证据。

### CP03.2a · C 签收时重验观测与真正参与裁决的保护层 [通用规则]

一票的身份需要同时核对生产清单和实际观测。沿用语义生产者的清单、逐帧收据和内容摘要，核对已登记帧的掩膜与几何深度。只验原始清单会漏掉内容改变但字节数与文件时间相同的替换。比较 [文件属性](https://docs.python.org/3/library/pathlib.html#pathlib.Path.stat)、[内容摘要](https://docs.python.org/3/library/hashlib.html#hashlib.file_digest)（PSF）与 [DVC 内容寻址](https://dvc.org/doc/user-guide/project-structure/internal-files)（Apache 2.0）。现有按文件校验能复用本地生产记录，无需引入缓存服务或网络。代价是采集、计划、签收和复开重新顺序读取，省去同一父批的重复校验，不重跑模型。禁止仅凭修改时间复用结论。

两个布局各试采集、计划、写入前、写入中、签收前和签收后换件。90 项含 12 次合法新增 72 格和 6 次高岸 0 格。原流程对 72 个错件漏检 56，单验语义清单漏 40。逐帧重验可拦住签收，但 12 个写入中变化仍残留成功凭据，故在提交前也核对。另 84 项在目标格变动道路、占用、地表、水域及观测记录。12 合法对照均通过，72 个错件原先漏 22，其中已签后读者漏 18。两批改后均在相应边界拒绝，写入中失败保留诊断数组，不产生成功标记。现有参与投影的帧和支持计数不变。

原生地图的补水凭据新增 inputs 版本 1。投影后可合法加入道路和实体，写入开始时才固定父件及观测，提交和读回核对父件、子件共享层与原始射线。增加真实本地场景索引的正例与缺测区凭据拒绝项。历史局部记录只能本地核查，不能通过索引代替当前签收。旧批须由同源输入重新生成。此验证不提供对人为同步伪造全套文件的防护。

### CP03.2a · C 原点属于复核证据 [通用规则]

仅验格数、尺寸和当前磁盘范围仍会漏掉已装入内存的错误原点。合成左右岸分别有 8/16 和 14/16 票，读取范围时将横坐标平移 1 m 后立刻恢复，旧投影仍新增 36 格，总数仍为 216 格，左右岸正好相反。此例需外部中途换件，未观察到无外干预时触发。

两种布局分别做对称双岸和非对称真岸，覆盖读取瞬间换件、已打开的内存原点变化及不变对照，共 96 项，包含高岸零新增。原来 64 组最终水域变化，其中 6 组等量换岸。现在 88 组错位全部在采集前拒绝，8 组对照保留 72、36 或 0 格。比照 [栅格仿射坐标](https://rasterio.readthedocs.io/en/stable/topics/transforms.html)（Rasterio，BSD 三条款）与 [NumPy 精确比较](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html)（BSD 三条款）。本项目已有固定半米网格。直接从已核对的测区范围取得原点，对投影所用同一个二元数组核实，常数额外空间，不引入通用地理变换依赖。W1 装载测格也核对实际原点。已登记相机不可因打开后移走目录退回深度清单预检。补充纯二进制、同存冲突文本、二进制与文本分别更换对照，采用生产标定的文件全集和原生解码顺序。

### CP03.2a · C 复核签收前必须核对装配来源和实际回放的内容 [通用规则]

父件同形不足以证明地面来源相同。原生合成低岸误接高岸地面，72 格原观测变占位，旧签收仍记录新增 72 格。用旧的空掩膜替换含合成建筑的 126 格足迹，会由合法追加 44 格变成 72 格，28 格侵入。沿用已有高度、实体清单和几何摘要。原生装配另存材料依据版本 1，按字段、类型、形状和内容绑定，利用观测来源、类别和直接原因还原原有道路。规划前核对建筑清单与足迹。后到的保护可增加，不能撤掉原有保护。未改变建筑识别、晋级或道路几何。原生父件签收 inputs 升至 2 并绑定 coarse.json，旧版整景须从装配开始重建，缺原始测格凭据的还须重建上游。最小观察预览仍不能替代完整装配。

比较 [Shapely 格心判定](https://shapely.readthedocs.io/en/stable/reference/shapely.contains_xy.html) 与两种装配路径共用的[多边形合并](https://shapely.readthedocs.io/en/stable/reference/shapely.union_all.html)和 [OpenCV 栅格化](https://docs.opencv.org/4.x/d6/d6e/group__imgproc__draw.html)。288 个解析矩形中 281 个的格心法和既有保护定义有差异，共少覆盖 2,567 格，多 12 格。核实原保护下限采用装配原规则，格心落在多边形内但栅格未覆盖的部分另查。沿用现有 Shapely 2.2（BSD，GEOS 为 LGPL）、OpenCV 5（Apache 2.0），增加每批一次足迹重建。两种原生装配布局 36 项，22 项错件全部在计划阶段拒绝，14 项合法均保留，含两次高岸零新增。前版错件有 18 项能签收。这组试验使用真实格网投票、初装、复筛、实体和写入，图像及场景复开摘要为合成输入。

再次打开文件取摘要，会把回放后换入的新内容错误计入。对比 [文件摘要](https://docs.python.org/3/library/hashlib.html#hashlib.file_digest) 与一次读取后[内存解码](https://docs.python.org/3/library/io.html#io.BytesIO)并在签收前复验，采用后者（Python PSF、NumPy BSD 三条款），临时多持有一份当前压缩层。既验内容也验回放时使用的字节，场景、装配、质检、台账及父件随签收核对。两个布局 120 项中，旧版 108 项外部换件有 48 项产生签收，其中 10 项可被读者采用。现全部在签收前拒绝，12 次合法复开不变。该试验在规定边界注入单次外部替换，不宣称多文件具有任意并发事务保护。另核裸帧名、使用其他批计划时的来源、已开场景撤去测格和标定的负例。20 项变异逐一命中。复核 634 项格网、七景同源投票重筛与前版一致。

### CP03.2a · C 补上参考格心落入斜墙的保护 [通用规则]

装配原掩膜完整仍不一定覆盖建筑内所有格心。实景两处、五次重算共 15 个装配层，格心在建筑内而原保护未标记的 24 次差异对应 7 个位置，均非水格、无复核候选票也未被投影调度。另造 12 与 16 帧两种布局，7 种角度、两个偏移和两个方向，使用原生几何生成有效建筑，解析半平面和独立四邻遍历给真值。56 项中，旧结果 48 项正确，8 项各多写 1 格且通过签收。只要边斜过格心就可能重现，未观察到实际场景发生误写。

对照 [Rasterio 栅格策略](https://rasterio.readthedocs.io/en/stable/api/rasterio.features.html#rasterio.features.rasterize) 的整格触碰与格心规则，既有保护下限加 [Shapely intersects_xy](https://shapely.readthedocs.io/en/stable/reference/shapely.intersects_xy.html) 判断。没有引入 Rasterio/GDAL（BSD/宽松许可），沿用已安装 Shapely 2.2，增加整景布尔网格和一次矢量判定。对照四邻扩一格会额外挡住 298 个合法格，未采用。现 56 项逐格正确，3,580 格合法新增全保留，覆盖 0。内部空院保留，确实触墙的格心受保护。复开核验原保护与本次实体保护均未被新增或撤回穿越，8 项变异均命中。仅改变复核时实体禁写范围，不改装配、建筑、道路和首轮水面。完整体素相交和物理水力关系未验证。

### CP03.2a · C 父批质量基准及晚到保护 [通用规则]

旧签收以子件的模型摘要作核对，却能引用其他批次的质量基准。合成建筑相邻水面扩张 54 格，建筑内没有新增，但建筑旁 18 格地面支撑全部被覆盖。正常诊断能拦截。仅用子批健康记录替换父件，旧版也能在该退化下签收。另一处是 13 格追加道路保护。若误作直接观测，真实诊断会拒绝，恰是原有灰色道路外观时又可能被误记成实测。

比较 [SLSA 的制品核对](https://slsa.dev/spec/v1.2/verifying-artifacts) 与 [DVC 的分阶段输入依赖](https://dvc.org/doc/user-guide/project-structure/dvcyaml-files)。沿用本地摘要，将父模型、渲染检查和诊断共同作为输入，按实际读入内容核对导出对象、接触、水量和建筑边缘计数，签收比较后重新核摘要，读者复验。有完整诊断时逐项复核，缺详细字段的轻量摘要仅供旧接口与离线试验。保持相同的接触和不退化标准。原始材料决定直接路面，新增禁入区只参与禁止通过和写入，追加非空时单独记录逐格掩膜、分组数目。没有引入外部服务、DVC 环境或信任根，沿用 Python PSF 和 NumPy BSD 三条款。增加两份小报告校验及一次额外布尔交集，不防恶意协同伪造全部输入。

两个投影布局 56 项原生装配与诊断（模拟二进制和渲染摘要）。10 项合法复开由 8 增至 10，追加禁入时仍写入 59 格，没有增加 13 格虚假直接道路。34 项异常在签收前全部拦截，旧版误签 30 项。12 项签收之后替换，旧版错误复开 10 项，新版全部拒绝。补上首次签收前的静态装配错件、核验中测区丢失的负例和合法复开，19 项变异均由断言检出。634 项同源格网与七景投票重筛较前版不变。沿用既有格式的版本号，当前原生输入的质量字段必核，脚本版本和摘要变化需重建受影响凭据。

### CP03.2a · C 复开调用与无输入路径 [通用规则]

保护函数自身覆盖新增与退水，不足以证明复开仍传入全部格网。增加一次从提交到读回的检查，建筑原掩膜、含树干的禁入区、新增和退水各自不同，整次删除、重复调用、替换禁区、互换掩膜、重复新增五个变异均有独立断言。前批新加父质量检查时，旧变异“取消初始父件快照”提前触发了空对象类型错误。保留原异常记录，质量检查改为由实际快照的存在性控制，事务完成仍按测区强制核对父件。原变异与断言均不改，16 个旧变异重新全部命中，另核 19 个诊断变异。未改处理阈值或写入权限。

### CP03.2a · A 缺口方向和转角底部 [通用规则]

沿用四邻湿域与八邻干地。独立反例中，L 形水道外侧一个缺测可让一处高误票放走整条水道，569 格三池变成 513 格两池。V 形尖端四处缺测使两个不同水位串接，600 格仅余 351 格。另有外侧五缺测扰动起伏直坝。共同机制是局部横断面在转角处失去沿程参照，低洼与高脊进入同一补接候选。

对照 [形态学重建](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.reconstruction)、[基于代价的路径](https://scikit-image.org/docs/stable/api/skimage.graph.html#skimage.graph.MCP_Geometric) 和 [SciPy 局部极值](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.minimum_filter.html) + [连通标记](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)（均 BSD 三条款）。不增加依赖和全景路径成本栅格。已有形态学对照会吞掉真开口。新方案先排除直接落向低邻格的伪槽底。开口需跨完整测宽，不准沿旁侧缺测绕过已测低口。连接单格缺测时先试同列、单解斜向，再试相邻两个离散位置，仍须沿线持续。两侧测到兼容槽底时保护沟槽。补认高岸须紧靠槽底且高于附近已测槽底，不能把无票地物算作候选拒绝。临时数组随格数线性增长。

同源转角 3528 组逐格正确 3276→3507，起伏转折 3360 组 2790→3114（过早放弃补接的另案 3106）。两组无新增失败、无已测漏格、无失池或误并。另 1296 组压力 993→1083，旧 20 次失池、98 次误并不再出现，仍有一例原漏 16 格现漏 17 格，增加一格为未测，已测漏格仍 4。多弯交叉 1056 组 791→806，仍有 73 组失池或误并待处理。634 组共同对照只见一档带噪缺测组合少漏 36 格，七景重筛无格网差异。12 项定向变异逐项触发断言。缺测归属不等同于实测水力通路。

### CP03.2a · C 非空退水与诊断边界回归 [通用规则]

空退水格网的传参验证无法区分丢弃真实撤回。增加两个 180 格池、仅一个完整满足退水的事务对照，实际落盘、相邻池保留、复开核对和签收读回，代用上游投影与模型摘要。接触诊断覆盖正负 20 厘米和缺测，另验树木、建筑支撑非负、质量明细、晚到保护互斥及覆盖。11 个变异均由断言命中。仅增加测试，不改变诊断、几何或判断门槛。

### CP03.2a · C 道路保护负例隔离 [通用规则]

晚到道路重复与遗漏两个变异均能被原断言直接检出，但重复时错误生成的签收会污染后一个子例，造成一次变异报两处失败。保留原断言、输入和测试编号，将遗漏单列为独立方法，各自创建并验证临时事务。变异删除并集约束仅遗漏失败，删除互斥约束仅重复失败，11 项变异均触发断言，没有以运行异常充数。

### CP03.2a · A 两端合证和横向遮断 [通用规则]

单格坝横移一格，转向前缺测。一个方向推算的开口扩到邻列，曾抹掉另一方向已定位的缺测坝。高差 1.75 m 时 600 格两池变成 314 格一池，0.30 m 时两池合号。反向错误发生在起伏宽坝，低口两侧的未知格被同时封闭，夹在中间的实测低口被当作碎片。另有高槽旁横坝跨过更高实测脊线借用同高水面，导致已经证实的横坝消失。

比较 [有权路径](https://scikit-image.org/docs/stable/api/skimage.graph.html#skimage.graph.route_through_array)、[受限传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html) 与 [逐行累积](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.accumulate.html)（BSD 三条款）。保留既有四邻格和短程线拟合。避免为路径搜索另设无标定的缺测代价。分向记录同一实测开口，只有两端重合时才可推翻邻列独立阻断。已知两步横移两格时优先唯一中点。两个整段实测低口可否决其旁的弱推测，一处未测或仍高均不得补成整段。垂直方向的高点只有存在实测落差才可并入拟合。连续高点的两侧须各自具有可用池、实测低肩及相容中位数，才允许优先采用无遮挡面的参照。未测不充当高点。仍为线性尺寸辅助数组，没有增设依赖或更改门槛。

独立变向坝高差组 1400 例，整池精确 1001→1043，29 次失池、14 次误并均清零，实测漏格 10937→0。仍有 122 个误增、330 个漏格，11 组从精确变为仅未测格错误。只用单方向高点另在多弯新失两池，未取。直接沿任一高点断开参照令一组噪声压力漏格 36863→37301，仅用池中位数仍漏 36945，双低肩方案维持 36863。634 例共同表及七景重筛相对上一批不变。

变向低口 1400 例，整池精确 1211→1265，分裂 128→99，实测漏格 6→0。新增分裂 21 例，含原精确 20 例，每例都能仅在未测位置补出另一条同宽且移位不超过一格的连续坝，观测完全相同。无此种或缩窄替代的 722 例中无分裂，仍有 27 例边界不精确。在未能判通的格保留不确定和禁止穿越，结果不能宣称恢复真实水力连接。起伏组 3114→3132/3360，480 个低口分裂 8→0。扰动组 1083→1105/1296，多弯 806→808/1056，仍有 66 组失池或误并须另查。前批 12 项变异中两项改由补充夹具识别，原夹具保留。另 14 项变异均为断言检出，含负高程下的未测零占位。

### CP03.2a · 复筛保留首装地面实测支持 [通用规则]

撤回一块未获互证的临时水面会改变干地邻域。原装配重新填充局部窗口、检验粗糙度时，可能连带排除未改水域旁边已经测得的地面点。连续坡面传播只锁住第二次选出的种子，末端的原地面逐格相等检查会阻止发布。保留这道检查，保留有效争议格重新取得实测地面支持的机会。

比较 [中值窗口](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.median_filter.html) 复算与 [掩膜内重建](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.reconstruction) 的标记保留思路。SciPy 与 scikit-image 均为 BSD-3-Clause。选择前者的同源双次测量，取两套合格实测支持的并集，再沿用有坡度约束的增长。单独传播旧标记不能补回独立通过新测量的地面。初选禁区由已核验的初始归属、争议和当前未决掩膜重建。两次测量使用同一份改坡后的高程和语义格网，不从旧显示面回填，也不扩展水体授权。无新释放地面时免去额外测量。直接重装复筛图和正式复筛共用同一入口。无新依赖，回退须以原版重建复筛装配和下游凭据。

平地中部撤回交错高差带，单个合成输入首装 576 个实测格，单次复算漏 8 个并新增 40 个。合并后 616 个格均与对应实测高度一致。七种剖面、六档高差、两类覆盖和八个方向共 672 个对照，复算漏失旧点 176 例共 4672 格，继承旧集单独传播的测量入口缺少新点 37840 格。合并后这两类损失均为零。保留待核区、无效点、旧植被来源及错误凭证对照。此项只检查来源和高度保持，不证明争议处已测得裸地或真水位。

### CP03.2a · 复筛父件的连续地面命令入口 [通用规则]

脚本直接启动时，解释器在 [顶层模块](https://docs.python.org/3/library/__main__.html) 中创建的函数与导入同名文件后取得的函数可能是[两个对象](https://docs.python.org/3/reference/import.html#special-considerations-for-main)（Python 标准库，PSF）。旧入口用前者调用后者的身份检查，合法复筛父件会被拒。按函数名比较会放过同名替代，改由命令入口委派给导入模块，保留绑定校验和原独占写锁。无需安装依赖。

两套 13 帧和 16 帧的合成相机、图像和点云上，首装、复筛、重复复筛及模块调用原可用，连续地面脚本对复筛父件 0/2 成功，修后 2/2，继续从子件调用亦一致。逐项核对地面、水域及材料数组。场景二进制和质量单在此入口试验中模拟。回退该提交会恢复误拒。

### CP03.2a · 连续地面父件的水体复筛和重装 [通用规则]

复筛释放后，原先靠连续路径取得的合法实测可能直接通过粗糙度窗口。两条路径对植被的判断依据不同，裸地和植被身份会改变。继承初选水图的独立装配还可能跳过原先启用的连续路径。将已校验的继承图与复筛图同样绑定至原连续工作面，将这一规则保留在装配入口。

[SciPy 掩膜传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html) 可由布尔种子求可达集，[灰度重建](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.reconstruction) 可限制逐点强度。两者 BSD-3-Clause，均不能直接表达既有的逐边高差、传播步数和植被来源。原支持与新支持竞争时，重放既有连续路径，仅在原路径实测且新窗口通过的重叠区保留来源，增长点不转为下一次传播的种子。多一次有界重放，无新依赖。回退需重建继承批及其复筛和签收件。

三档高差、三类光谱的九组合成原生装配，旧版边界辅助植被分值落在两个判据之间时分别有 9、11、24 个原植被点变更来源，末检拒绝；直接重装另有六组丢失增长点。修后原地面逐格保留，直接重装和重复复筛的地面与水体六组数组均一致。补充土壤路径、传播上限、继承验证顺序和空争议异形掩膜。十项变异均由断言检出，其中误把土壤覆盖为植被的变异由新土壤对照识别。

### CP03.2a · 装配的语义来源与水体写入凭据 [通用规则]

原 V5 可通过同目录的旧逐点语义档切换输入。已核验的初选和复筛快照未把它列为输入，直接重装时，单个额外文件却能覆盖格网投票，改变原地面或植被身份，且这些结果会被签收。比较使用[新临时目录](https://docs.python.org/3/library/tempfile.html#tempfile.TemporaryDirectory)重做每个工作面，与[不跟随链接的文件状态检查](https://docs.python.org/3/library/pathlib.html#pathlib.Path.lstat)及显式输入绑定（Python 标准库，PSF）。仅换新目录可保本次装配干净，不能识别历史产物或后续写入路径中的污染，整体搬移还会引入额外复制。采用后者。

独立 V5 保留原选择，当前装配绑定格网投票，在复制两套输入前、读入和交接时拒绝未绑定的档案，包含悬空链接。共享目录仍可作只读结构父件。复核投影、写入、签收和读回检查输入目录。装配的 domain 保存 terrain_votes=grid.npz:vote/v1，由装配阶段声明，不能从投票阶段继承；写入时要求同一版本且来源层与已核快照逐项相符。只移除旧档无从证明旧装配当时读取了什么。旧域可诊断，不据此获写权。投影驱动补入适配和底层选择代码。无新增依赖。回退需用相同版本重做装配、投影与下游签收，不得用删除旧档或编辑回执补签。

13 帧合成原生对照，场景文件与质量输入模拟。干净版新增 72 格，原地面覆盖 72 格，保留 378 格。旧档一处改写可令覆盖少 1，改在相邻外部可令保留少 1，六乘六窗口可令保留少 36 或把 36 格改为植被。旧版移走档案后仍能签收这些错误。新版本装配、父子交接、签收与读回 30 个残留档案场景均拒绝，另 4 个旧域或错域均拒绝，两个干净对照保留。20 个入口、绑定及来源变异由断言检出。

### CP03.2a · 复筛前检查直接父件与祖先 [通用规则]

从连续工作面再次复筛，已有入口能用原投票重建分区，仍可能接受中间环节的错误来源。Python 标准库（PSF）的[同文件比较](https://docs.python.org/3/library/os.path.html#os.path.samefile)可判定目标相同，却不能辨别跳过一次继承的链接。沿用装配端的[逐跳检查](https://docs.python.org/3/library/pathlib.html#pathlib.Path.readlink)，在创建任何派生文件前确认每一层以及图的初选或复筛身份。成本随祖先深度增长，无新依赖。保留旧件只读检查。回退须按同一版本重新生成守卫与下游凭据。

31 帧合成两组四层连续继承，覆盖原始图和复筛图。旧版在 25 个错误来源中有 16 个成功生成新结果，另 9 个晚拒。成功者水面及原地面与干净对照一致，证实的是来源核验不一致。新入口 25 个均在复制前拒绝，4 个合法对照均通过；同源且跳过中间批的链接也被拒。4 项变异由断言检出。场景二进制与质量输入为模拟。

### CP03.2a · 绑定装配实际输出与后续地面修订 [通用规则]

单独声明投票来源，无法排除把另一份干净装配的声明移植到不同地面的情况。参考 [SLSA provenance](https://slsa.dev/spec/v1.1/provenance)（Community Specification License 1.0）和 [in-toto statement](https://github.com/in-toto/attestation/blob/main/spec/v1/statement.md)（Apache-2.0）区分输入和输出对象。引入整套外部证明系统需要新的可信执行端、分发和验证工具。这里沿用 [Python 内容摘要](https://docs.python.org/3/library/hashlib.html#hashlib.file_digest)（PSF）和已有装配记录，额外成本是交接时重读地面与材料，逐层核对地面修订。适用于本地受控生产和误配检查，不保证对抗联合伪造。

装配完成两套工作面、检查实际落盘地面后，写入 terrain_land 版本 1，绑定原始地面、算子选择和材料分类。允许在复核时叠加更严格的道路保护。后续结构修订须逐跳提供父模型、地面和降级图记录。写入及读回按父件重建来源，旧域只读。回退时从同版装配重新生成，禁止移植声明替代重跑。

13 与 17 帧合成，场景文件和质量输入模拟。旧版在 8 个配对试验中均可用同源声明继承另一份地面。另一个 13 帧台阶反例使原有 71 格的合法新增变为 72 格，多盖 1 格实测路面。修后保留干净对照，拒绝旧域、替换域及逆向移植，包含与台阶相符的重投影。另测实际独立算子读取旧输入、目标目录提前拒绝、地面修订与 21 项定向变异。无新增依赖。

### CP03.2a · 共用观测逐层核验到原图 [通用规则]

连续工作面可继承整个图，复筛会另存水面，但仍借用原投票、格网、平面及凭据五个文件。只查到最近一次复筛，会遗漏更早的实际来源。比较 Python 标准库的 [samefile](https://docs.python.org/3/library/pathlib.html#pathlib.Path.samefile) 与 [readlink](https://docs.python.org/3/library/pathlib.html#pathlib.Path.readlink)（PSF）。前者适用于文件身份，无法证明直接父件。采用后者逐跳核对，复用同一套复筛记录构造逻辑，核对代码、观测来源和父模型。复核在结构修订之后继续检查这条链，写入和重开同时绑定 water_map 版本 1。独立保存且没有借用观测的图仍须通过原分区和证据检查。代价是逐层重读小记录和父模型摘要。回退须重建同版派生图和审批，无新依赖。

13 和 17 帧分别经一或两次复筛，含连续继承。模拟场景二进制、界面及质量输入。旧版 54 组错误中 46 组完成复筛，52 组成功签收及复开，成功输出与对照逐格相同。本次修复覆盖来源缺失，不据此声称发生错误扩张。新版本 54 组全部在复筛复制前和实际写入前拒绝，旧的签收也无法通过重验。四个干净对照均保留新增 72、覆盖 72、保留实测地面 378。17 项变异由断言检出。

### CP03.2a · 结构修订不能抹去水体复核所需的地面和限制 [通用规则]

结构调整重算材料，可能漏掉修订前的附加保护。事后重读父地面，也不能证明修订当时实际读了哪一份。比较[文件属性](https://docs.python.org/3/library/os.html#os.stat)与[在内存中读取同一份数据](https://docs.python.org/3/library/io.html#io.BytesIO)并用 [NumPy 解析](https://numpy.org/doc/stable/reference/generated/numpy.load.html)。采用后者，记录格网、平面、地面和材料的实际内容，对照交接副本和原始清单。结构提案、晋级、地面估值与道路插值规则不变。

写入范围取历次有效修订保护的[逐格并集](https://numpy.org/doc/stable/reference/generated/numpy.logical_or.html)，不采用[连通传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)，后者会把相邻合法位置一起屏蔽。复开另从各材料层按位置核算。附加保护只作否决，不能计入现版实测道路。已用于修订的父层改变时必须重新修订。仍可在最终工作面追加限制。沿用 Python（PSF）、NumPy 与 SciPy（BSD-3-Clause），代价是单份压缩层暂存和依修订数重读凭据，无新依赖。旧结构层可作诊断，正式补水需同版重装并重新投影。回退同理。

13 和 17 帧台阶，指定远处结构提案、实际修订及投影，场景二进制与质量输入模拟。旧版在修订时误用旧层再恢复父件，可令 71 格新增变 72、19 格实测道路变 18、298 格保留实测地面变 297。修后四个错层均提前拒绝，八个合法对照保留。另测 24 条跨修订记录，修前 12 条丢失早期额外限制，现逐格保留所有限制和余下合法新增。22 项变异由断言检出。

### CP03.2a · 发布前访问原观测 [通用规则]

逐跳核验链接不保证链终点仍可读取。比较 [访问标志](https://docs.python.org/3/library/os.html#os.access)与[直接打开](https://docs.python.org/3/library/pathlib.html#pathlib.Path.open)（Python，PSF）。选择后者，在首次借用或沿链追到源头时，对五个普通文件逐一尝试读取首字节。后续仍核完整内容和来源。仅在交接环节增加五次打开，自包含的独立诊断不要求发布材料。早期更宽的检查误拦七个诊断测试，已收回，原测试保留。无新依赖，回退后需重做派生批次。

13、17 帧原生对照，场景二进制、界面与质量输入模拟。旧版原文件缺失或空文件有 16 次在开始派生后才失败，无一次获得写入签收。新版 20 次缺失或空文件及 6 次非对象记录均在复制前拒绝。四个合法对照仍可追加及重开。另测读取失败，六项变异均由断言检出。

### CP03.2a · 道路复开检查器的独立拒绝条件 [通用规则]

完整验签会先经过父件回溯，容易掩盖独立检查器内的测试缺口。逐一移除循环、同级目录及真实目录条件后，原选取的 47 项测试分别仍全过。新增三项直接检查，包括单环与双环、同级目录别名、嵌套路径和合法逐格并集。循环测试限制同一记录只能读取一次。三项变异均触发断言。只补测试，无生产变化和新依赖。

### CP03.2a · 转弯缺测段按横截面续接 [通用规则]

两端局部斜率不能唯一决定拐点，单个假峰也可能和缺测带串成脊线。对照 [DGtal 数字直线](https://www.dgtal.org/doc/stable/moduleArithDSSReco.html)的斜率约束（LGPL，未引入或复制库代码）、[线性规划](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html)、[栅格路径](https://scikit-image.org/docs/stable/api/skimage.graph.html#skimage.graph.route_through_array)及 [一维最小值](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.minimum_filter1d.html)（后面三者 BSD-3-Clause）。在两侧短窗口求共同斜率会错过折线。对所有可行路径取并能消除部分误并，但在两翼也遮挡时逐格全对从 788/1800 降至 264/1800。也不宜为每个缺口建图或求解全局规划。

选用已有 SciPy 作双向有限步动态规划。横截面以起列和宽度表示，优先最近端、复用既有阻断、再最小侧移，同一缺测带内比较，等代价保守待核。大步侧移要求整个缺口同宽且至少角接。两侧半径共用中点，附近需连续五排实测脊顶，去掉此条件会使带噪压力组增加漏格。单排要有两边旁证。实测低口不填，只核查相邻未测端。没有推算新高程，也不把缺测转为干地观测。工作数组按格数线性增长，扫描上限六格，无新增依赖。变更写入复筛及可选复核来源。回退或升级要重做水面、复筛和复核派生件。

转折缺口、起伏顶分别从 1490、1143 提高到各 1800/1800，平行双坝 2339→2592/2592。另组正弦绘图有 11/1800 本身并非双池，仍报总分 1791/1800，连贯的 1789 组全对。两翼同时缺测仍有 938/1800 局部归属不符，无整池消失或误并。多弯窄渠 808→807/1056，2 组恢复，3 组新增缺测漏格，误并 17→15，仍需单独处理槽底。六景重筛无格网变化。独立递归核对代价，31 项本批变异均检出。

### CP03.2a · 陡折面取证并消除方向差 [通用规则]

按整排横截面续接后，单排仍只查左右一列，最后只核起列的近邻。倾斜宽坝每排可以移动自身宽度而保持角接。原先两边都能到达的缺口仍可能删掉一边实测水体。比较 [Hough 线检测](https://scikit-image.org/docs/stable/api/skimage.transform.html#skimage.transform.probabilistic_hough_line)（scikit-image，BSD-3-Clause，需定角度、长度、容许空隙和采样）、[数字拓扑](https://www.dgtal.org/doc/2.2/moduleDigitalTopology.html)的互补邻接（DGtal，LGPL，未引库）及已有有限步路径。采用截面宽度约束和实测链，不需要直线或额外依赖。

孤立断面先核对齐、交叉或两支折转。若两臂同向偏移，只有完整缺段且两边实测各自足够长、横向有实测旁证才可再阻断。纵向支持沿同宽的实际缺段传播，遇断即止，不增大全局邻域。邻近支持须覆盖横截面两端，取任一端会借用旁边无关的高点。仍只标未知。不写入缺失格高程。回退需重算投票水面后的派生结果。

900 组陡坡原有 481 精确、332 失池、87 仅未知格有差。只放宽单排几何可得 512 精确，单独扩大实测路径取证 837，合用 900。镜像原有 87 组类别差、307 组格位差，修后均为零。实测高坝、完整低口、起伏坝和同水位组各 900 全对。另一组随机变向 1442→2400/2400。对岸端部的 504 组开口中，6 组从正确转为多分一池，合计 14 组未恢复。每组唯一缺测格改为高和低可产生两种不同真值，实测点和票完全相同。两种揭示后均恢复，未揭示时保留阻断，全部实测低口及实测连通路径保留，复核投影不填。该代价单列。补上路径代价与区间两端接线断言，18 项新变异均检出。

### CP03.2a · 按相接横断面传递实测脊线证据 [通用规则]

实测坝顶增宽会截断按同宽计数的支持链。仅判横向距离，又能把两条分离的支脉拼作同一条证据。比较 [路径开运算](https://perso.esiee.fr/~talboth/articles/Mine/heijmans-buckley-talbot-JMIV-2005.pdf)的有向连通、[最小代价栅格路径](https://scikit-image.org/docs/stable/api/skimage.graph.html)和 [SciPy 受掩膜传播](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)。论文用于原理参考，未复制实现。两库 BSD-3-Clause。仅接续原同宽最小代价路径会在两端宽度不同的地方漏掉已实测水面。采用现有 SciPy，以一排连续截面作一节点，每步沿八邻接到下一排。实测链长度仍覆盖两个岸带半径共用中心。附近证明也须可沿实测顶或缺测区到达。对变宽缺段分两向求最短排数，沿脊最多两个半径，横向中点离可见侧翼至多一个完整跨度。仅连接两个实测臂，优先已有可持续的窄路径，分辨一条脊上的两翼缺测和两个彼此独立的截面。证据仍记为未知。工作数组与格数成正比，无新依赖，回退后须重建初筛、复筛与投影。

远处增宽 900 组，原先 507 精确、337 整池丢失、56 仅未知错误。只限邻近证据可达会使精确数降至 480，改为按截面计实测链后 900 全对。缺口侧多遮一格的 900 组，290 失池、232 误并均消除，117 全对，783 仍在未知格有差。随机变宽 1200 组，168→1200 精确。直接填满两臂间的空段会在另组 48 个可见低口丢失实测格，已排除。双坝变宽 810 组中 9 组生成图本身在一个可见池中赋予两个不同水位，另列冲突。其余 801 组 253→799 精确，余 2 组多收 4 格缺测，未丢实测格。多弯高渠 807→800/1056，失池场景 56→55，误并 15→16，需继续单独处理槽底，暂不放行。450 个水域及守卫测试通过，分区旧测试、变异及新增 19 项变异已复核。无场地和坐标分支。

### CP03.2a · 区分高位槽底和二次横坝 [通用规则]

弯道旁的洼地可能比更远的外部水面高，沿一个方向取峰会把另一方向的槽底截断。缺口附近直接放过连片低值又会穿越真正的横坝。比较 [分水岭](https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.watershed)、[区域边界图](https://scikit-image.org/docs/stable/api/skimage.graph.html#skimage.graph.rag_boundary)、[按连通面积开运算](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.area_opening)、[连通标记](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.label.html)与[一维极值](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.maximum_filter1d.html)（两库均 BSD-3-Clause）。分水岭需稳定种子且空段缺少代价，按高度相近合并或只按面积滤除无法区分同高水域的横坝。

采用现有 SciPy 和 NumPy。区分四邻接实测底面、两侧较高的横断面、缺测段与实测墙。上、下、左、右沿墙向外找到第一个实测槽底，不跳过缺失。一个缺口可以接触多个底面，横坝证据必须匹配其中两个实际分量，与编号顺序无关。单格喉道另查横向双侧高壁。转弯处保留槽底，只有附近兼容的高岸才能延续。沿槽方向需要两个岸带半径的连续横断面来确认另有横坝。只按连片比例确认会受远处加宽影响，把两个方向混用会把曲折单坝当成两岸。既有面积、上下裁剪及票阈值不变。按格存标签与短跨度临时数组，缺口邻接关系用稀疏整数对排序，无全图邻接矩阵和新依赖。上游及可选复核均签入本模块；回退或升级需从水体初选重做后续派生件。

多弯高渠 1056 组，逐格全对 800→987，失池场景 55→0，误并 16→0，实测漏格 9064→7。仍多收 147 个未知格，漏 127 格，含上述 7 个实测格。横坝中间缺口在早期无横断面约束的候选中有 148/432 误并，现 432/432 精确，端部缺口同样全对。无坝、真低口、实测坝与绕行均保留。另加一格不可见肩部时 432 组各漏一个未知格，贴近面积门槛的另一组有 36 组因可用面积不足仍失池。窄渠通向宽池并遇缺测横坝 491→540/540，两组高、低揭示各 540 全对。六景重筛无变化。新增 23 项变异均能检出。两翼同时缺测的独立组仍有 9 误并和 1 失池。连续多处遮挡另批处理，不据本批放行。
