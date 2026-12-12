# C01 几何链核查（mini-A）

## 坐标变换链表

| # | 环节 | 代码 / 文件 | 输入 → 输出 | 数值/证据 | 状态 | 是否已应用 |
|---|---|---|---|---|---|---|
| 0 | WGS84 → EPSG:32650 → 局部 | `frozen/coordinate_frame.json` | 经纬度 → UTM50N → 减去 local_origin `[687571.328,3510032.541,132.204]` | 轴：x=东, y=北, z=上；地面约 z=-105…-110 | 冻结框架 | 上游已完成，不在本链 |
| 1 | COLMAP 模型相机 | `gate1/g1_model_io.py:63-77` | `qvec/tvec` → `R_m`(world→camera), `C_m=-R_m^T tvec` | 当前 A 区 `cams={1: OPENCV, 8192x5460, 8 参数}` | 已核实 | 是 |
| 2 | COLMAP 模型 → 先验/局部 | `gate3/g3_export_poses.py:37` | `R,t = kabsch(M=C_m, P=manifest xyz)` | `chain_R` 角 **1.042°**；`chain_t=[272.078,-248.424,0.004]` | 已核实 | 是 |
| 3 | 局部相机中心 | `gate3/g3_export_poses.py:46` | `C_local = chain_R @ C_m + chain_t` | 与 `poses_local.json` 的 `C` 最大差 **2.8e-14** | 已核实 | 是 |
| 4 | 局部相机旋转 | `gate3/g3_export_poses.py:45` | `R_wc = R_m @ chain_R.T`（world→camera） | 与 `poses_local.json` 的 `R_wc` 最大差 **1.1e-16**；COLMAP 点重投影中位 ~1 px | 已核实 | 是 |
| 5 | 位姿文件 | `pilot_miniA_3d/gate/gate3/poses_local.json` | 27 帧 `R_wc/C/K/wh` | 与全量 A/B 同名帧 R/C 逐元素相同 | 已核实 | 是（chain 已在其中） |
| 6 | Terra 原始块 → MINIA.obj | `pipeline/build_miniA_mesh.py` | 4 个 Terra block → 按 bbox/z 过滤面 → `np.unique` 顶点 → 重编号 → 写 OBJ（4 位小数） | 顶点 429,799；面 850,876；与按同逻辑重算的 `V` 最大差 **5.34e-5**（仅 4 位小数误差），面数组完全相等 | 已核实 | 仅裁剪+重编号，无平移/换轴/缩放 |
| 7 | **先验/局部帧 → Terra 网格帧** | **未找到/未应用** | `X_terra = Q X_local + q`（Q,q 未知） | 冻结控制点（Terra 坐标，最近网格顶点 0.065–0.262 m）用 `R_wc/C` 投到 4 张原图：closed-loop cp10 388/413 px，cp8 345 px；cp2/cp3/cp7/cp9 204–451 px。mesh bbox 中心用 `R_wc` 投到画面外，用 `R_wc.T` 投到画面内 | **缺失环节 / pose–mesh 待查** | **否** |
| 8 | 相机方向 → 世界方向（投票端） | `pipeline/gate3_vote.py:144-150, 218-220` | `d_world = d_cam @ R_wc`（行向量） | C01 合成墙/地测试：新 `[1,1,2,2]` 通过，旧 `[0,0,2,2]` 失败；真实 mini-A 新 hit 0.20% vs 旧 31.35% | 已修，但被 #7 阻塞 | 是（C01 分支） |

## 结论

- **相机端没有重复套链**：`poses_local` 的 `R_wc/C` 已经把 `chain_R/chain_t` 应用了一次；再用一次会错。
- **网格端没有隐藏变换**：`MINIA.obj` 相对 Terra 原始块只做了 bbox 裁剪、顶点去重和重编号，顶点坐标只差 4 位小数写入误差（≤5.34e-5 m），没有平移/换轴/缩放。
- **缺的是 #7：先验/局部帧与 Terra 网格帧之间的刚体变换**。冻结控制点本身是 Terra 坐标、离网格顶点 ≤0.262 m，但用当前 `R_wc/C` 投影到原图仍有 200–451 px 的误差；同时 `R_wc` 把 mesh bbox 投到画面外、`R_wc.T` 投到画面内。旧投票的 31% 命中率是错误公式碰巧补偿，不是几何正确。
- 在 #7 找到并用**未参与拟合的照片/地标**复验前，不回 mini-A 重跑投票；C02–C09 总图也不做。
