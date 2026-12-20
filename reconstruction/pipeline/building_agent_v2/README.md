# 单栋建筑精修 Agent

这套可选框架把已有室外粗模中的一栋建筑交给 Pi Agent。它可以查询训练侧照片、查看投影、编辑模型、回看渲染并把选中的几何装回场景副本。正常完成会写出一份单栋文件和一份带周边对象的场景。它不会替换原始场景。该接口与[粗模主流程](../../README.md)内置的本地视觉工具分开运行。

## 环境与离线测试

从仓库根目录执行。测试环境使用 Linux x86-64、Python 3.12、Node.js 22.23、npm 10.9、Blender 5.2.2 的独立 Linux 发行目录、tmux、flock、bubblewrap 和 prlimit。需要可用的非特权用户命名空间、当前用户的运行时目录，以及带 pexpect 的系统 Python。隔离程序会把 Blender 所在目录作为只读目录挂入子进程，应使用独立解压的发行版。请勿关闭隔离检查或使用 `python -O`。

```bash
cd reconstruction
source .venv/bin/activate
# Python 环境与主流程共用，安装方式见上级 README
export RECON_PYTHON="$(command -v python)"
export RECON_BLENDER="/path/to/blender-5.2.2-linux-x64/blender"
cd pipeline/building_agent_v2
npm ci --ignore-scripts --no-audit --no-fund
bash tests/check.sh
```

[离线测试](tests/check.sh) 使用临时用户目录，验证界面、调度、长度截断后的恢复、证据边界、合成几何与渲染。无需账户或外部推理。真实场景回归用 `bash tests/check.sh --with-scenes`，它额外要求本地已完成 `vineyard/judge02:B002` 和 `industrial/wide01:B045` 的粗模批次与对应的公开数据。此模式也运行离线模型替身、投影检查和场景回装测试。完整测试用到这些既有批次，单独下载原图无法复现这些批次的全部中间结果。

## 使用已有粗模

目标格式为 `场景/批次:建筑编号`。从 `assembly/inventory.json` 选取已确认建筑。只提供 Blender 文件无法恢复所需的相机和证据关系。程序检查 `assembly/qa.json`、`coarse.json`、模型与清单摘要，核对注册相机、深度、帧角色及原图来源。

- `BA_JOBS` 默认为相邻的 `outdoor/jobs/`。`RECON_UAV_DIR` 默认指向 `reconstruction/public_uav/`，仅应指向获准使用的数据根目录。设置环境变量时使用绝对路径。
- 实际调用模型时，程序会将选取的图像、文本、几何说明与工具结果交给所配置的模型提供方，可能产生费用。只对获准传送的材料启动。使用 Pi 的登录与模型设置，或由外部环境提供所需的凭据。不要把令牌写进项目或命令参数。
- 可用 `./agent ui` 打开控制台。用 `/login`、`/model` 和 `/thinking` 配置支持看图的模型，再用 `/refine 场景/批次:建筑编号` 开始。已启动任务可用 `/attach 任务名` 绑定。`./agent list` 与 `./agent status 任务名` 只查询状态。
- `./autonomous` 增加阶段监督，`./unattended` 还允许在最终选版因长度截断时重试一次。两种模式可能增加调用次数。默认提供方及模型见 [provider.mjs](src/provider.mjs)，实际可用性取决于本机授权。基础粗模无需这两种模式。

## 如何判断任务结果

[证据模块](src/evidence.py) 校验可用影像和几何来源。[主机侧接口](src/bridge.py) 记录每次工具调用，并要求实景对照、几何预览、纹理检查和决策说明。Blender 编辑经 [隔离进程](src/isolate.py) 执行，带只读输入、网络隔离、资源限制和输出检查。遇到不允许的环境应停止执行。

工作目录为 `runs/<任务名>/`。每次候选编辑保留独立版本。通过装配检查后，从 `delivery.json` 读取 `folder`，进入相应目录查看 `Building.blend` 与 `Context.blend`。交付记录中的 `independent_acceptance` 仍需独立复核，工具链测试通过不能证明每个窗洞或屋面细节真实。实际航片、运行日志、历史对话和模型产物不随源码发布。
