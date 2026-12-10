# miniA CloudCompare 审核文件

由现有 `miniA_04_mesh_semantic.ply`、`miniA_04_mesh_evidence.ply` 和
`miniA_04_mesh_attributes.npz` 直接导出，**没有重跑模型**，原文件未覆盖。

## 文件

| 文件 | 说明 |
| :--- | :--- |
| `miniA_semantic_cc.ply` | 语义 RGB 顶点色 + 顶点法线；850,876 面 / 2,552,628 顶点 |
| `miniA_evidence_cc.ply` | observed/inferred/unknown 证据色 + 顶点法线；同面数 |
| `miniA_face_centers_cc.ply` | 面中心语义点云，带 `face_id`、`label_id`，作备用 |
| `miniA_semantic_cc_legend.csv` | 类别/RGB/面数/占比图例 |
| `miniA_evidence_cc_legend.csv` | 证据色图例 |
| `miniA_cc_legend.jpg` | 类别与证据色图例图 |
| `cc_audit_report.json` | 回读核验结果 |

## CloudCompare 打开

1. 打开 `miniA_semantic_cc.ply`；
2. 导入对话框的 **Vertex** 下应能看到 `RGB`（uchar red/green/blue）；
3. 若显示纯色，检查 `Display > Colors > RGB` 或属性面板中的 `Colors`，不要用单一材质色；
4. 法线在 `Vertex` 下以 `nx/ny/nz` 读取，可用于光照/法线检查；
5. 证据文件同理，绿色=observed，黄色=inferred，灰色=unknown。

## 回读核验

- 面数不变：**850,876**；几何逐顶点一致；面顺序为 `3i,3i+1,3i+2`；
- 语义 RGB 与 NPZ 标签调色板逐面一致；**16 种颜色**，不是单一纯绿；
- 证据 RGB 逐面一致；**3 种颜色**；
- 每个三角形的三个顶点 RGB 完全相同，RGB 位于 `element vertex`；
- 法线已保存并与面法线一致；42 个退化面使用 `(0,0,1)` 回退法线。

## 边界

- 这些审核 `.ply` 只放在 Mac 本地交付目录，**未推 GitHub**；
- GitHub 只保留导出脚本、核验 JSON、图例 CSV/JPG。
