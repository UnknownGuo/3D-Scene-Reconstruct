# COLMAP-only mini-A 27-frame smoke run

日期：2026-12-13  
分支：`feat/colmap-only-mesh`（从 `fix/c01-vote-backprojection` 的 `60b664a` 开出）  
机器：lab，RTX 3060 12G，COLMAP 3.12.6 + CUDA 12.8  
工作区：`/home/guo/data2/colmap_dense/`

## 1. 原始 mini-A 27 帧（Terra 选帧）

- 输入：`stage1_sem/pilot_miniA_3d/gate/gate3/poses_local.json` 的 27 个 frame
- `image_undistorter --max_image_size 2048`
- `patch_match_stereo` 显式 26 个源帧
- 结果：
  - `fused.ply`：20,344 点
  - `meshed-poisson.ply`：348 顶点 / 653 面
  - 深度图有效率很低，部分帧为 0；网格是薄片，不可用
- 结论：这 27 帧不是连续/共视簇，不能直接做 COLMAP dense MVS

## 2. 重新选 27 帧共视簇（以 g995 为种子）

- 种子：`DJI_20260730085940_0995.JPG`
- 用 COLMAP `points3D` 共视关系选共享 3D 点最多的 26 帧，组成 27 帧
- 工作区：`/home/guo/data2/colmap_dense/colmap27_2048/`
- `patch_match_stereo`：每帧显式 20 个共视源帧，`max_image_size=2048`
- 深度图有效率：中位 20.2%，25/27 帧 >10%
- `stereo_fusion`：137,373 点
- `poisson_mesher`：197,750 顶点 / 392,188 面，bbox 约 97 × 109 × 78 m
- 结果：管线端到端跑通，但可视化仍是局部板状/条状表面，不是完整建筑

## 3. 结论

- COLMAP-only dense 管线在 lab 上可用，CUDA 正常。
- 27 帧（无论原始 Terra 选帧还是单一种子共视簇）不足以得到可用建筑网格；需要 60–100 帧、覆盖多个航带/视角的共视簇。
- 本轮未改生产代码，未合并、未推送。

## 4. 复现命令

```bash
source /home/guo/data2/tools/colmap/env.sh

colmap image_undistorter \
  --image_path /home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/A_images \
  --input_path /home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/outA_prior/0 \
  --output_path /home/guo/data2/colmap_dense/colmap27_2048 \
  --image_list_path /home/guo/data2/colmap_dense/colmap27_images.txt \
  --max_image_size 2048 --output_type COLMAP

colmap patch_match_stereo \
  --workspace_path /home/guo/data2/colmap_dense/colmap27_2048 \
  --workspace_format COLMAP \
  --PatchMatchStereo.geom_consistency 1 \
  --PatchMatchStereo.max_image_size 2048 \
  --PatchMatchStereo.gpu_index 0

colmap stereo_fusion \
  --workspace_path /home/guo/data2/colmap_dense/colmap27_2048 \
  --workspace_format COLMAP --input_type geometric \
  --output_path /home/guo/data2/colmap_dense/colmap27_2048/fused.ply \
  --StereoFusion.max_image_size 2048

colmap poisson_mesher \
  --input_path /home/guo/data2/colmap_dense/colmap27_2048/fused.ply \
  --output_path /home/guo/data2/colmap_dense/colmap27_2048/meshed-poisson.ply \
  --PoissonMeshing.trim 10
```
