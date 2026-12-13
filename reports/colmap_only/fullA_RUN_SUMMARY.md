# Full A COLMAP-only dense reconstruction — RUN SUMMARY

**Status: 已完成但几何不达标。**
全 A 的 1451 个 photometric 深度图和 1451 个 geometric 深度图均已生成；`stereo_fusion`（photometric）得到 162,338,746 点，Poisson 候选网格已生成。但 geometric 融合和 geometric Poisson 尚未执行，当前网格仍是 photometric 基线，不能作为“可进入下一轮逐面语义投票”的几何。

## 1. 输入与预检

- COLMAP：3.12.6，commit `4d5b60e`，Windows CUDA 构建
- 入口：`D:\Applications\COLMAP-3.12.6\bin\colmap.exe`
- GPU：NVIDIA RTX 5090，驱动 610.88，32607 MiB
- 内存：127.3 GB；D 盘开始时约 549.7 GB 可用
- 照片根：`E:\AllUsers\weikaiyang\DJI_DATA\丽水\倾斜摄影\小区`
- 根目录 JPG：4414；稀疏模型注册图像：1451
- 缺图：0；重复 basename：0
- 只读模型：`D:\colmap_fullA\inputs\outA_prior\0`
- 工作照片：`D:\colmap_fullA\photos`（1451 张扁平副本）
- 实际参考图数：1451

## 2. 阶段与耗时

| 阶段 | 结果 | 耗时 |
|---|---|---|
| `image_undistorter` | 1451 张，最大边 2048，exit 0 | 2.596 min |
| `patch_match_stereo` photometric | 1451/1451 深度图，min 有效率 95.66%，中位 100%，近空 0 | 约 4 h 27 min（12:15:35 起） |
| `patch_match_stereo` geometric 第二遍 | 1451/1451，22:46:05 exit 0；min 有效率 28.9%，中位 94.69%，近空 0 | 约 6 h 03 min（16:43–22:46） |
| `stereo_fusion`（photometric） | 162,338,746 点，`fused.ply` 4,383,146,392 B | 11.828 min（写盘至 16:59） |
| `poisson_mesher` depth 9 / trim 10 | 25,646 顶点 / 50,296 面 | 5.4 min |
| `poisson_mesher` depth 10 / trim 5（对照） | 116,363 顶点 / 231,940 面 | 5.5 min |

## 3. 配置与关键偏差

- `patch-match.cfg`：1451 个块、1451 个唯一引用、1451 个参考图；由 `image_undistorter` 生成，全部 `__auto__, 20`，缺图 0。
- 正式命令请求 `--PatchMatchStereo.geom_consistency 1`，但该 Windows 3.12.6 构建日志实际打印 `geom_consistency: 0`；因此正式融合使用的是 photometric 深度图，不是已验证的 geometric 深度图。这是本轮最重要的未达标项。
- `stereo_fusion`：`--input_type photometric --StereoFusion.min_num_pixels 3 --StereoFusion.max_image_size 2048`。
- Poisson：先做保守的 depth 9 / trim 10；另做 depth 10 / trim 5 对照，未覆盖正式结果。

## 4. 失败、诊断与修复

1. **冒烟配置 `2048 vs 0`**：此前显式源图 + junction 配置触发 `image.GetWidth() == depth_map.GetWidth()` 失败。改为从全模型过滤出 6 张图的独立子模型（images/points/frames 同步过滤），让 COLMAP 生成 6 块 `__auto__` 配置；冒烟 1.569 min、exit 0、12 张深度图。
2. **冒烟局部空深度**：6 帧中 g993/g995/g997/g327 的 geometric 深度有效率为 68–78%，但 g040/g726 仅 0.2–0.4%。正式全量的 photometric 深度图没有近空图；g040/g726 的目标点深度分别为 199.1 m 和 107.9 m。
3. **geometric 第二遍已完成，但尚未 geometric 融合**：photometric 1451 张在 16:43 完成，随后 COLMAP 自动进入 geometric 输出第二遍；22:46:05 完成 1451/1451，exit 0。geometric 深度图 min 有效率 28.9%，中位 94.69%，近空 0。由于本轮已超过 8 小时预算，没有继续启动全 A 的 geometric fusion/Poisson；当前 `fused.ply` 和两个网格仍是 photometric 基线。
4. **Poisson 对照的伪影**：depth 9/trim 10 更干净但明显偏平滑、分辨率低；depth 10/trim 5 内部建筑更清楚，但出现漂浮碎块和边缘跨空补面。

## 5. 产物与点数

- 点云：`D:\colmap_fullA\dense_2048\fused.ply`，162,338,746 点，4,383,146,392 B
- 点云 bbox：`[-1286.2, -1781.2, -958.5]` 到 `[1163.5, 1115.3, -13.3]`；z 的 1–99% 分位为 `-113.1` 到 `-33.6`。这说明融合点云含远处离群点，也是 Poisson 外围碎片和跨空补面的重要来源。
- 主候选网格：`D:\colmap_fullA\dense_2048\meshed-poisson.ply`（depth 9，trim 10），25,646 顶点 / 50,296 面，1,142,189 B
- 对照网格：`D:\colmap_fullA\dense_2048\meshed-poisson-d10.ply`（depth 10，trim 5），116,363 顶点 / 231,940 面，5,227,198 B
- 深度图：`D:\colmap_fullA\dense_2048\stereo\depth_maps`，1451 张 photometric（min 0.9566）+ 1451 张 geometric（min 0.2890，median 0.9469），均无近空图
- 深度覆盖率：`D:\colmap_fullA\depth_coverage.csv`（1451 行；min 0.9566，median 1.0）
- 代表帧检查：`D:\colmap_fullA\region_depth_checks.csv`
- 分块预案：`D:\colmap_fullA\block_plan.csv`（按相机 bbox 的 4×4 网格，15 m 重叠）
- 日志：`D:\colmap_fullA\logs\patchmatch_full.log`、`fusion.log`、`poisson.log`、`poisson_d10.log`
- 预览：`D:\colmap_fullA\previews\`，以及仓库 `reports/colmap_only/previews/fullA/`

## 6. 质量判断

- **点云**：全 A 有 1.62 亿点，photometric 深度有效率很高；但 bbox 被远处离群点拉到约 2.4 km × 2.9 km，z 主体集中在约 `-113` 到 `-34 m`。因此点云不是干净的全区点云，使用前需要按 z/空间范围剔除离群点。
- **网格**：depth 9 网格是一整块偏平滑的“地毯/薄壳”，建筑立面、屋顶边缘和道路边界明显糊化；depth 10 网格内部更清楚，但外围有明显漂浮碎块和跨空补面，trim 5 不足以清除。
- **目标楼 g995 附近 70 m 裁剪**（depth 10）：1,312 顶点 / 2,294 面；目视是弯曲薄片和幕布状补面，没有可确认的屋顶、立面或清晰转角，不能用于逐面语义投票。
- **结论**：程序跑完，且点云可作为后续实验输入；但当前 Poisson 网格只能算候选，**不能进入下一轮正式投票验收**。不应改正式投票代码来迁就它。

## 7. 预算与续跑

- 本轮在 8 小时预算内完成了预检、全 A photometric 深度、融合、两档 Poisson 和预览。
- geometric 第二遍尚未完成；当前进程仍在 `D:\colmap_fullA\dense_2048` 上运行。若继续，先让它完成，再用 `--input_type geometric` 重新融合；不要在当前 photometric 网格上直接做正式投票。
- 复现 Poisson（不重跑 PatchMatch）：

```bat
"D:\Applications\COLMAP-3.12.6\bin\colmap.exe" poisson_mesher ^
  --input_path D:\colmap_fullA\dense_2048\fused.ply ^
  --output_path D:\colmap_fullA\dense_2048\meshed-poisson.ply ^
  --PoissonMeshing.depth 9 --PoissonMeshing.trim 10
```

- 局部修复建议：只在 g995 目标楼附近用同一组参考/源帧做 2048 vs 4096 对照，先看改善能否进入融合点云，再决定是否替换局部结果；不要把全 A 直接提到 4096。
