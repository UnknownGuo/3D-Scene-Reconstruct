# T01 — 生产版本锁定与差异清单

## 结论

- Mac 审阅版 `e0cfab0` 与新建 lab 工作树 `audit/t01@e562f00` 的 `pipeline/gate3_vote.py`、旋转测试和 `configs/default.yaml` 摘要一致。
- lab 默认目录 `main@3b9fc1b` 的 `pipeline/gate3_vote.py` 仍是旧公式 `dirs @ Rc.T`，不能作为正式投票入口。
- 已确认 C01：修复版单元 + 端到端测试通过；旧公式作为负例在 wall 面得到 `[0, 0]`，按预期失败。
- 本轮只建立隔离工作树和基线，没有改 lab 默认目录、Mac 分支或任何数据。

## 版本与文件摘要

| 项目 | Mac 审阅 | lab 默认 | lab 工作树 |
|---|---|---|---|
| 路径 | `3D-Scene-Reconstruct-git` | `3D-Scene-Construct` | `/home/guo/data2/worktrees/3D-Scene-Construct_t01` |
| 分支 | `feat/colmap-only-mesh` | `main` | `audit/t01` |
| 提交 | `e0cfab0` | `3b9fc1b` | `e562f00`（父 `3b9fc1b`） |
| `gate3_vote.py` | `7925670a…` | `3d48d82b…` | `7925670a…` |
| `test_gate3_vote_rotation.py` | `d84a96c7…` | 无 | `d84a96c7…` |
| `configs/default.yaml` | `dc598480…` | — | `dc598480…` |

## C01 核对

生产契约：

```text
x_cam = R_wc @ x_world
d_world = d_cam @ R_wc       # 行向量方向
```

- 修复版：`pipeline/gate3_vote.py` 使用 `dirs @ Rc`。
- 旧版：`pipeline/gate3_vote.py` 使用 `dirs @ Rc.T`。
- 验证：
  - `/home/guo/data/rt_venvs/gt_seg/bin/python tests/test_gate3_vote_rotation.py` → `ALL_PASS`
  - 旧文件作为 `GATE3_VOTE` 运行 e2e → `AssertionError: wall [0,0]`，证明负例被捕获。

## 既有风险

- lab 默认目录 `main@3b9fc1b` 不应直接跑正式投票；所有后续修复在 `audit/t01` 工作树进行。
- `pipeline/selftest.py` 仍有 `/proc` 和硬编码历史属性路径，待 T02/T03 处理。
- T01 未取得真实 NPZ、真实网格和真实相机清单，不把这些合成测试当作生产验收。

## 下一步

T02：在 `audit/t01` 上拆开 `common.load_config` 的导入副作用，增加 `resolve_run` / `write_run_meta`，统一配置、manifest、模型、选区和输出根；先用无数据、无 GPU 环境做预检。
