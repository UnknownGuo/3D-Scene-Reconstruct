# LoD1 → LoD2.2 单景交接（HOLD）

**交接范围：**单个已批准开发场景（记为 **Site A**）。本次同步是代码与证据交接，不是验收、生产替代或扩景授权。保留现场，暂停实景重跑、七景复验、LoD2.3 和合并 `main`。本文没有影像、点云、模型、资产二进制、实测坐标、原始日志或实验室路径。

## 版本与已交接修复

- 目标：`refactor/lod1-lod22`；试验起点 `31844686b6a771e0816a5dd00c9abc1d419a3606`；只读 `main` 对照 `18604ccb98ba52d36429352da7d2adff3741e81c`。源码提交不是实物出件的版本标记；不反写旧回执。本文所在提交的 SHA 以远端分支读回为准。
- **I-02 [`6a242d644cebb87932c88c846c429319afa809d8`](https://github.com/UnknownGuo/3D-Scene-Reconstruct/commit/6a242d644cebb87932c88c846c429319afa809d8)**：在候选建筑与继承障碍物的交叠里扣除原 LoD1 实体，只拒绝新占用；不借旧交叠放过新侵入。基准上的三项实接口合成夹具：新增／扩大树冠侵入两项按预期红，原有且不扩大的接触对照通过；修复后同三项及三项策略测试共 6/6 通过。单景同一 LoD1 交换重放前后都是 6/11 晋级，RT 几何和材料不变；45 个继承对象在这次实景没有近邻候选进入狭相碰撞计算，故不证明实景触发该缺陷。
- **I-11 [`e10d9a8c03341bc2730629fe8369be8c86ca8023`](https://github.com/UnknownGuo/3D-Scene-Reconstruct/commit/e10d9a8c03341bc2730629fe8369be8c86ca8023)**：从来源已绑定的闭合车体/四轮资源重打包，保留四个接触点、不重建三角网、不放松水密检查。旧库 7/7 台保留车辆至少有 1 件开口，原 LoD1 交换重现 `invalid solid`；新库 8/8 模板通过来源校验，7 台 ×5 件共 35/35 件通过实际摆位的闭合与 CGAL 核验。重打包单测 3/3 通过，含真实开口及损坏摘要拒绝。**Git 只有源码、清单与测试**；闭合资源仍须从授权本地库取得，按 [安装说明](reconstruction/README.md) 在新目录准备。仅检出代码不是安装资产。
- **复用的收口测试**：精确源码导出上，组合树 `reconstruction/check.sh` 的 Outdoor **339/339**、V5 **19/19** 通过；没有运行 `--with-baselines`，不据此宣称七景通过。回归入口：[树冠接触](reconstruction/pipeline/outdoor/test_inherited_collision.py)、[策略](reconstruction/pipeline/outdoor/test_lod22_policy.py)、[车辆库](reconstruction/pipeline/outdoor/test_prepare_lod22_vehicle_library.py)。两修复可单独 `git revert`；回退只在授权的新工作树和新批次操作，不覆盖历史实验。

## 单景出件边界

- 原版从批准航片起跑，完成几何、语义等前置工作；首次因 Xvfb/EGL 启动阻断退出。仅更换显示运行配置后，续跑走到 LoD1 对象交换，因展示用车辆模板不是独立闭合实体再退出。这两次都不是完整冷跑成功。
- 车辆修正版复用逐文件核验的几何缓存（446 注册相机，未复制旧阶段回执），重算语义和下游后通过正式入口出件：Blender 实际复开并校验 19 次编辑，默认焊接 Sionna RT 加载通过，59 个形状及世界网格核对。本批只代表**缓存辅助出件**；修正版全冷跑、整体独立代码审核和项目验收均 **UNVERIFIED**。审核交由接手 Agent。
- 旧与新建模相机分母为 473 与 446，不是同输入。旧 R5、新结果的建筑晋级分别是 9/10 与 6/11；新 11 栋 ×23 模式共 253 条尝试，108 生成、29 合格。用几何匹配及分母解读差异，不把数字当作同输入退化归因。冻结同输入重新装配另有对照，不代表新航片都通过。

## I-12：全胎面局部低于地面（第一阶段 A5）

- **复现**：用两版实际交付的默认焊接 LoD2.2 网格，遍历全部车辆橡胶轮胎，与实际地面三角面在 XY 逐片求交，取交叠内最小 `z_tire − z_ground`。旧 0/28 为负（最小 +0.0040 m）；新 **13/28 为负**，涉及 7/7 辆，28/28 轮胎投影覆盖完整，最差 **−0.187668 m**。这是局部诊断，不将 13 件计为整胎穿地，也不新增硬阈值。
- **源码和定位**：[接触点读回](reconstruction/pipeline/outdoor/scene_pipeline/delivery/reader.py#L140-L158) 每车只看四个模板点；[点位 QA](reconstruction/pipeline/outdoor/scene_pipeline/delivery/reader.py#L205-L223) 可有 `over=0`，未覆盖全胎最低处。[摆位入口](reconstruction/pipeline/outdoor/scene_pipeline/lod1/placement.py#L41-L51) 和 [支撑重摆位](reconstruction/pipeline/src/v5p/transport.py#L101-L133) 是下一轮证据入口。
- **已排除/待核查**：锁定新地形及同一车辆姿态，只换旧/闭合轮壳，28/28 净距完全不变；不是车辆库修复引入。地形与车辆摆位的各自贡献 **UNVERIFIED**。建议获准后先做地形×姿态固定输入对照并追踪支撑面来源，再修改主因；不应默认整体抬车或删除车辆。

## I-13：两组沥青目标反射未复现（第一阶段 A6）

- **复现**：同一物理收发站位分别用种子 42、73，比较旧 R5 和新默认焊接包。3.5 GHz，Sionna RT 2.2.0，CPU，`merge_shapes=False`，每组 1,000,000 条采样，`max_depth=1`，`diffraction=True`、`edge_diffraction=False`。指定沥青目标的镜面反射均 **3→0**；有效路径分别 47→34、49→35，但两组直射均 1→1。28 组全保留，14/28 组目标身份可对照，余 14 组目标结论为 **UNVERIFIED**，未按零计。
- **实测与源码**：3 个旧命中位置在新地面均落于干土，地表高约 **+0.29 至 +0.42 m**；新场景仍有沥青形状。材料加载读回核过（旧 60、新 59 个形状）；冻结同输入换编译器的 28 组同层对照路径和增益一致。[地面标签](reconstruction/pipeline/outdoor/votes.py#L176-L179) → [交换地形](reconstruction/pipeline/outdoor/scene_pipeline/bridge/terrain.py#L54-L80) → [地形材质分组](reconstruction/pipeline/outdoor/scene_pipeline/welded/meshes.py#L81-L92)；[默认导出参数](reconstruction/pipeline/outdoor/scene_pipeline/welded/compiler.py#L81-L82)。这不是 RT 编译器或求解器缺陷的直接证据。
- **建议，当前未执行**：固定收发点、求解参数、其余场景；先分别只换局部材料、只换高程/法向、再交叉控制，并检查可见性。垂直基准及各因子因果贡献 **UNVERIFIED**。不改站位或参数绕过失败。

## 接手边界

- 未解事项：轮胎支撑、A6 指定反射；共同冻结核心掩膜下的地形内部开边验收、桥/墩/履带迁移、保硬边法向平滑、公用屋型的跨场景等价及修正版全冷跑均未清除。局部内部开边诊断不能当作共同有效核心验收。
- 精确站位、网格、样本清单、环境及运行命令、冻结/新出件回执只在项目授权的内部检查点账本中。接手先通过项目负责人取用指定版本的证据，保持旧数据及失败记录只读；未授权不加载封存数据、不向外部模型或 GitHub 发送私有资产。代码审核与进一步实测均须分开登记，保持 **HOLD**。
