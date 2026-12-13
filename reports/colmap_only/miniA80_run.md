# COLMAP-only 80-frame run + 5090 benchmark

日期：2026-12-13  
分支：`feat/colmap-only-mesh`  
lab：RTX 3060 12G，COLMAP 3.12.6 + CUDA 12.8  
5090：RTX 5090 32G，COLMAP 3.12.6 Windows CUDA 便携版

## 1. lab 80 帧共视簇

- 种子：`DJI_20260730085940_0995.JPG`
- 按共享 3D 点选 80 帧，每帧 20 个共视源帧
- 工作区：`/home/guo/data2/colmap_dense/colmap80_2048/`
- `patch_match_stereo`：37.99 分钟，160 张深度图
- `stereo_fusion`：220,599 点
- `poisson_mesher`：371,618 顶点 / 735,117 面
- bbox：约 116 × 252 × 80 m
- 结果：比 27 帧的 137,373 点提升到 220,599 点，但可视化仍是局部板状/条状表面，不是完整建筑

## 2. 5090 合成压力测试

- PyTorch 2.9.1+cu128，RTX 5090
- 16384×16384 FP16 matmul，持续 60 秒
- 1,485 次迭代，217.7 TFLOPS
- GPU 利用率：平均 99.3%，峰值 100%
- 功耗：平均 568.2 W，峰值 575.2 W
- 温度：平均 63.6°C，峰值 72°C
- SM 时钟：平均 2574.7 MHz，峰值 2640 MHz
- 显存：约 4.1 GB

## 3. 5090 COLMAP patch_match_stereo 冒烟

- 用 27 帧工作区拷贝到 `D:\colmap_dense\colmap27_2048`
- 实际处理 283 个视图（显式源帧配置在 Windows 端被当成独立视图，属于配置格式问题）
- 总耗时 26.86 分钟 → 约 5.7 秒/视图
- GPU 约 96%，功耗约 160 W，温度 44°C
- 最后一帧有 `depth_map.GetWidth() == 0` 错误，说明配置解析不干净；但 CUDA 路径已实际跑通

## 4. 全 A 估算

- lab 3060：约 12–14 小时
- 5090：按 5.7 秒/视图，1451 帧 patch-match 约 2.3 小时；加 fusion/Poisson，约 **3–4 小时**
- 5090 的瓶颈更多在 I/O 和 Poisson，不在 GPU 算力

## 5. 结论

- 5090 的 CUDA 和 COLMAP 可用，GPU 可拉满到 99–100%、575 W。
- 80 帧仍不足以得到完整建筑网格；下一步应换目标区域或扩大覆盖到多航带，而不是继续加同一簇的帧数。
- 未合并、未推送。
