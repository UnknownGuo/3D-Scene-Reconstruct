# 从航片生成可编辑的室外粗模

新场景从 [run_outdoor.sh](pipeline/outdoor/run_outdoor.sh) 进入。它读取有位置、高程且相互重叠的 JPEG 航片，生成局部米制场景。地面、水面、建筑、树木和车辆分开组织，默认显示确认存在的对象。可疑候选保留在单独视图。算法仍可能漏掉小目标、错误合并相邻屋面或在弱纹理区域留下空洞。

需要从已有粗模单独精修某栋建筑时，可选用 [Pi 建筑 Agent](pipeline/building_agent_v2/README.md)。可先离线验证工具与编辑流程，使用外部模型前请确认图像传送授权。

已有相机、已分类网格和配准点云时，可使用[整区装配程序](coarse/README.md)。该目录同时保存 A 区第二版与第三版的几何、浏览和复开算法。

已有 V5 配准装配、逐帧掩膜和深度时，见[自动粗模与 Sionna RT 导出](coarse_auto/README.md)。独立合成回归可在该目录安装几何依赖后执行 `python tests/test_core.py`。

## LoD1 与 LoD2.2

[主线结构与运行说明](pipeline/outdoor/ARCHITECTURE.md) 提供航片到整景双端交付的命令。`--through lod22` 先完成 LoD1 结构修订，再按栋生成并审查候选，最后从同一份网格生成 `model.blend` 和默认焊接 `rt/`。未晋级建筑沿用 LoD1 原件。已有冻结对象交换件时可直接使用 [assemble_release.py](pipeline/outdoor/assemble_release.py)。

## 从干净检出验证代码

以下命令从仓库根目录执行。开发环境为 Linux x86-64、Python 3.12、Blender 5.2.2。需要 Bash、C 编译器、GNU coreutils、Xvfb、xauth、mcookie 和支持 GLX 的软件渲染环境。无显示器也可生成界面模板。请保留 Python 断言，勿用 `python -O`。

```bash
cd reconstruction
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r pipeline/outdoor/requirements-lod22.txt
# Blender 不在 PATH 时设置 RECON_BLENDER，Xvfb 同理设置 RECON_XVFB
bash prepare.sh
bash check.sh
```

[prepare.sh](prepare.sh) 编译本地栅格库，生成并重开三视图 Blender 模板。若已有同名文件，请保留原目录并用全新检出验证。默认 [check.sh](check.sh) 做语法检查，运行全部 outdoor 和 V5 用例，包括生成 24 张带合成 EXIF 的 JPEG，在含空格与中文的路径执行两次命令行输入检查。这个步骤不下载图片，不需要 GPU 或私有场景。

`bash check.sh --with-baselines` 额外执行 RC5 与 V5p 的实景回归。该模式要求已有的 `pipeline/runs/`、`pipeline/configs/site_*.json`、`pipeline/configs/v5/review.json`、`pipeline/releases/v5-01/manifest.json` 和下述车辆库。缺少基准时命令会失败。它检查既有结果与封存规则，不能证明新场景已达到测绘精度。

## 跑一个新区域

把输入目录放在工作区外，保持照片原始朝向、时间与定位信息，先拆分相距很远的测区。归一化前应至少有六张带有效定位和高程的照片。该下限仅用于输入检查，几何重建还需要纹理、视差和足够的影像重叠。

```bash
# 在 reconstruction/ 中，沿用上面的 Python 环境
export PHOTOS="/path/to/overlapping-JPEGs"
bash pipeline/outdoor/run_outdoor.sh --id my_site --batch inspect01 \
  --images "$PHOTOS" --through inspect

# 准备完下一节的全部依赖后执行
bash check_assets.sh
bash pipeline/outdoor/run_outdoor.sh --id my_site --batch r01 \
  --images "$PHOTOS" --through coarse

# 整景交付也可以直接从航片起跑。相同输入、资产与代码下复用已通过核查的粗模。
# RT_PYTHON 指向另一个装有 sionna-rt 2.2.x 的 Python，RUN 是与照片及 jobs 分开的私有目录。
bash pipeline/outdoor/run_outdoor.sh --id my_site --batch r01 \
  --images "$PHOTOS" --through lod22 --rt-python "${RT_PYTHON:?}" \
  --lod22-work "${RUN:?}/private" --dest "$RUN/delivery"
```

可停在 `inspect`、`sparse`、`geometry` 或 `coarse`。只做粗模时请显式写 `--through coarse`。整景交付请显式写 `--through lod22`，此时场景名仅支持英文字母、数字与下划线，不能指定单栋。原研究入口默认继续到 `refined`，会调用本地单栋建筑工具。`audit` 会进一步锁定并检查该批次的核查帧，应先确定照片的使用授权与分组。既有保留组和备用组不得作为新场景输入。

相同输入与代码可以复用通过校验的阶段记录。更换照片、资产、模板、程序或影响结果的参数时，请用新的 `--batch`。初次检查后才补齐车辆资产或更改环境时请换批次。场景名用字母或数字开头，只使用字母、数字、下划线和连字符，并为派生批次留出长度。

| 相对于 `pipeline/outdoor/jobs/my_site/r01/` 的输出 | 用途 |
| --- | --- |
| `assembly/Scene.blend` | 可编辑模型，含地理原点及相似变换 |
| `Browse.html` | 本地交互预览 |
| `assembly/qa.json` 与 `assembly/Scene.ui.json` | 重开、编辑、接地和视图核对记录 |
| `assembly/inventory.json` | 单个对象的来源、状态与复核线索 |

## 完整粗模的外部依赖

公开库只放代码、参数、校验摘要和模板源文件。`bash check_assets.sh` 在本地核查可执行程序、CUDA、模型路径和车辆资产，不下载数据，不启动推理。没有下列外部资产时，仍能执行前面的输入检查和默认测试。

| 依赖 | 使用方式 |
| --- | --- |
| 几何与导出 | `RECON_PYTHON` 默认取当前 `python3`。`RECON_COLMAP` 指向带 CUDA 的 COLMAP 3.12.6，`RECON_BLENDER` 指向 Blender，另需 ImageMagick 的 `import` 命令。开发环境的 pycolmap 版本见 [requirements.txt](coarse/requirements.txt)。 |
| 语义环境 | `RECON_SEG_PYTHON` 指向独立的 Python 解释器，缺省沿用主环境。开发机使用 PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121、transformers 4.57.6、huggingface-hub 0.36.2、SAM-2 1.0、Pillow 和 NumPy。CUDA 轮子按实际驱动选择。 |
| 检测与分割 | 提前在 `HF_HOME` 缓存 `IDEA-Research/grounding-dino-base`。`RECON_SAM2` 指向 `sam2.1_hiera_large.pt`，默认在 `pipeline/assets/sam2/`。在 `pipeline/assets/ade/` 放置 `nvidia/segformer-b0-finetuned-ade-512-512` 的 `config.json`、`preprocessor_config.json` 与 `model.safetensors`。程序校验 ADE 权重摘要。 |
| 车辆 | [library.json](pipeline/assets/vehicles/library.json) 记录八种米制模板的名称、出处、尺寸和 SHA-256。须把匹配的 `<车型>.npz` 放在同一目录，包含 `v`、`f`、`rgb`、`names`、`contacts`。原型以 Kenney Car Kit（CC0）为基础，另含参数化客车。LoD2.2 需要分别闭合的车体与四个车轮，旧仅供显示的开口模板不满足此契约；不在对象交换阶段补洞或删车。 |
| 可选单栋试验 | [工具流程](pipeline/outdoor/AGENT_FRAMEWORK.md) 只对选中的建筑尝试精修。需要 [固定版本](pipeline/outdoor/models/Qwen3-VL-4B-Instruct/PINNED.json) 的本地 Qwen3-VL 模型。可使用 `--building B001` 指定清单中的实际编号。证据不足时工具可以放弃。 |

仓库不附模型二进制。转换车辆库时，`RAW_LIBRARY` 应包含旧版原始模板和对应的原始 `library.json`，`CLOSED_LIBRARY` 应包含已验闭合件和生产清单。`PRODUCER_MANIFEST_SHA` 取自可信生产回执，`PACKED` 指向尚不存在的新目录。在 `reconstruction/` 下运行以下命令。

```bash
source pipeline/outdoor/runtime.sh
"$V" "$X/prepare_lod22_vehicle_library.py" --raw "$RAW_LIBRARY" \
    --closed "$CLOSED_LIBRARY" --closed-manifest-sha "$PRODUCER_MANIFEST_SHA" \
    --dest "$PACKED"
```

保留仓库随附的车辆清单作为核对依据。命令会核对全部车型、两端资产摘要、名义尺寸 `dims` 和实际占地 `span`，并验证分件与整车在原精度和 Blender 单精度下的几何。转换不改变已验闭合件的顶点、三角面或轮胎接触点。安装前对照 `$PACKED/library.json` 与仓库清单，切换车辆库后新建批次。

[公开样例清单](pipeline/outdoor/sources.json) 保存工业区、葡萄园和 Plymouth 的上游仓库、版本、文件大小、摘要及来源信息。可选择运行 `python pipeline/outdoor/fetch.py vineyard`，按上游授权使用数据。默认写入 `public_uav/vineyard/images/` 及同级的归属和校验记录。更改根目录时在下载和运行前统一设置 `U` 与 `RECON_UAV_DIR`。航片、相机、重建结果、权重、登录凭据和私有评测清单均应留在本地。

## 结果应如何解释

本版用公开三地的已有装配数据重新导出，验证文件可重开、对象移动另存和三种浏览模式。下表为 Blender 对象数，包括地形分块等，不能直接当作独立建筑数。三地已经用于调试，属于开发回归。

| 场景 | 场景总对象数 | 默认可见 | 工程编辑 | 证据核查 |
| --- | ---: | ---: | ---: | ---: |
| 工业区 | 75 | 68 | 30 | 75 |
| 葡萄园 | 28 | 26 | 12 | 28 |
| Plymouth | 983 | 954 | 142 | 983 |

`pipeline/src/rc5/`、`v5/` 与 `v5p/` 提供共享算法和分阶段检查。标有特定历史批次的脚本需要相应本地结果。实测、推算与缺少证据的区域应分别解读。随片定位只能说明与随片信息的一致性，绝对精度需要独立控制点。建筑与树群为可编辑粗略体量，车辆模板用于可视化，未做物理材料标定。
