# T14 — full-A depth/fusion inventory

## 结果

- 参考图像：**1451/1451**
- photometric 深度：**1451/1451**，min 有效率 **0.956585**，median **0.999994**
- geometric 深度：**1451/1451**，min 有效率 **0.289026**，median **0.946943**
- 失败清单：**0**
- COLMAP 深度文件只存深度，不含法线；法线来源是 `fused.ply`，这一点已写入 manifest，不能声称逐图法线齐全。
- 没有触发 SfM、PatchMatch 或新的全量计算。

## 融合产物

- `fused.ply`：4,383,146,392 B，sha256 `67a86a6e…`
- `meshed-poisson.ply`（d9/trim10）：1,142,189 B，sha256 `2c97abee…`
- `meshed-poisson-d10.ply`（d10/trim5）：5,227,198 B，sha256 `f32092d2…`

## 产物路径

- `D:\colmap_fullA\T14\depth_inventory.csv`
- `D:\colmap_fullA\T14\fusion_manifest.json`
- 仓库副本：`reports/audit_20261212/T14/`

## 边界

- geometric 深度已齐，但 geometric fusion 尚未运行；当前融合/网格仍是 photometric。
- 本清单只证明文件存在、尺寸可读、正值比例和摘要，不证明目标楼几何已通过。
