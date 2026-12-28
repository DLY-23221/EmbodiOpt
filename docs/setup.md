# EmbodiOpt 环境准备

首次获取源码时运行以下命令。已有本地副本可直接进入原目录。

```bash
git clone https://github.com/DLY-23221/EmbodiOpt.git
cd EmbodiOpt
```

项目以源码目录运行。启动器、模型、设备子进程和输出目录按仓库根目录解析路径。基础环境与本地大模型环境分开安装。

## 运行条件

| 功能 | 环境 |
| --- | --- |
| 工具校验和合成日报示例 | CPython 3.10 标准库 |
| 规划仿真、跟随和回归 | Linux x86_64、CPython 3.10、venv、Bash、C++17、图形库 |
| SDK | 运行 `python3.10 scripts/fetch_assets.py` 准备固定版本的通信依赖和参考文件。基础安装已包含此步骤 |
| 本地 Qwen | 完成 CUDA 基础安装，需要兼容的 NVIDIA 驱动和显存，原始权重约 9.34 GB |
| GLIM、OctoMap | Ubuntu 22.04 amd64，按下文单独准备 |
| 视频和打印 | 录像使用 FFmpeg。PDF 导出及对应自检使用系统 Python 的 ReportLab 和文鼎明体。日常巡检使用 CSV 和 HTML |

检查 Ubuntu 22.04 的系统依赖。以下安装命令需要管理员权限。

```bash
sudo apt-get update
sudo apt-get install python3.10-venv g++ curl libgl1 libglib2.0-0 ffmpeg python3-reportlab fonts-arphic-uming
```

## 基础与可选组件

从项目根目录执行。`setup.sh` 创建 `.venv`，安装 [Python 依赖](../requirements.txt)，校验 YOLO 和 ReID 权重，并运行离线回归、SDK 模拟与模型预热。

```bash
bash scripts/setup.sh cpu
```

使用 NVIDIA 时把上面的 `cpu` 换成 `cu128`，再按需执行以下步骤。`setup_agent.sh` 创建 `.venv-agent`，复用基础环境的 PyTorch。下载位置在本项目的 `weights/`。

```bash
bash scripts/setup_agent.sh
.venv/bin/python scripts/qwen35.py --check-only
bash scripts/setup_lightglue96.sh
```

构建三维地图还需以下组件。安装器把校验后的软件包解到 `build/glim99/`。

```bash
sudo apt-get install libeigen3-dev libtbb-dev
.venv/bin/python scripts/setup_glim99.py
.venv/bin/python tests/glim99_smoke.py
```

## 配置本地地图

源码包不含私人场地图。新场地从[连续采集与建图](mapping99.md)开始，完成站位复核后再配置默认图。手册中的时间戳、场地名及 `patrol_low10` 都是路径示例。

如果已有完整的第八阶段巡检图，先读取现有版本。请将路径替换为本机实际目录。

```bash
ATLAS=/path/to/patrol_atlas
bash follow.sh --lab status --atlas "$ATLAS"
bash follow.sh --agent --lab-atlas "$ATLAS" '检查小车数量'
```

第二条指令只查看站位，第三条使用本地模型离线规划。运动预演需显式追加 `--motion-preview` 并接通设备。使用新目录独立实验时，请在本机 `reports/mapping99/` 下放置完整地图副本。`default_patrol.txt` 只写该副本的目录名，不能填写绝对路径。不要单独拷贝 `semantic.json`，它引用同一版本的网格、观测记录和站位。

跟随地图位于 `maps/as2_shared/`，与巡检图分开。执行 `bash follow.sh --maps` 可列出本地跟随地图。

## 权限与联网

本地 Agent 默认只读，`--allow-photo` 允许拍照，`--motion-preview` 用于设备只读规划，`--allow-motion` 可让设备执行运动。独立跟随入口用 `--preview` 和 `--live` 区分只读和运动。启动前请阅读[设备与数据说明](../SECURITY.md)。

独立跟随可调用云端视觉复核，密钥从环境变量 `DASHSCOPE_API_KEY` 或交互终端获取。不要将密钥写入项目文件。只使用本机选人时选择 `--local-qwen` 并关闭云端找回。具体参数见[跟随指南](following.md)。

本地设备选框 `configs/lab_equipment92.json` 与实验室照片分开保存。只在使用旧图集融合工具时需要，请用 `--labels` 指定自己图集的标注文件。
