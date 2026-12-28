<h1 align="center">AS2 Agent · 笨笨</h1>

<p align="center"><strong>用中文给宇树 AS2 安排实验室巡检、找物和人体跟随任务</strong></p>
<p align="center">Qwen3.5-4B　·　YOLO11s-seg　·　LiDAR　·　GLIM　·　Python 3.10</p>
<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="examples/README.md">离线示例</a> ·
  <a href="docs/agent.md">Agent</a> ·
  <a href="docs/inspection.md">巡检</a> ·
  <a href="docs/following.md">跟随</a> ·
  <a href="docs/mapping99.md">建图</a> ·
  <a href="docs/architecture.md">代码结构</a>
</p>

![跟随规划器在直角转弯、绕过窄缝、后退重规划三个合成场景的轨迹](docs/assets/trajectories.svg)

<p align="center"><sub>离线仿真 · 绿色为机身中心轨迹，黄色为目标。箭头表示停止时的朝向。图中不含实验室实测地图。</sub></p>

笨笨是一个运行在 Linux 控制电脑上的机器人 Agent。它用本地模型理解任务，把执行交给已有的运动、感知和报告模块。你可以用自然语言安排工作，也可以单独运行跟随、检查某个点位，或回放规划结果。

| 给笨笨的任务 | 执行过程 | 结果 |
| --- | --- | --- |
| 检查小车和机器人数量 | 在语义地图上定位，到各自观察点停稳取景 | 可见数量、登记差异、到站照片 |
| 检查三个位置的灭火器 | 分别前往 A、B、C 三处 | 每处检查结果和待复核项 |
| 看看会议室有没有人，灯开没开 | 检查入口，通行复核通过后进入室内，朝两个方向取景 | 门口状态、人员观测、照明估计 |
| 找到柱子前的盆栽并拍照 | 搜索、复核目标和参照物，调整朝向 | 目标位置和居中照片 |
| 跟随穿蓝色上衣的人 | 按描述选人，操作者确认，持续跟踪与避障 | 轨迹、状态和任务记录 |

**权限由启动参数决定。** 默认 Agent 按需读取传感器。移动巡检需要本机地图和显式运动授权。只有明确提出返程请求才安排返回，会议室出门路线未核实时禁止自动返程。描述跟随需要单独确认目标。

## 快速开始

### 1 · 先跑一个零依赖示例

在项目根目录执行以下命令。它们不连接设备，也不下载模型。

```bash
bash follow.sh --help
python3.10 examples/agent_tools.py
python3.10 examples/inspection_report.py
```

第二个 Python 示例会用合成数据生成可打开的巡检报告。示例中的机器人区登记 3 台、观察到 2 台，可以直接查看数量异常如何记录。示例存放在 `reports/examples/`，与正式巡检台账分开。

### 2 · 安装运行环境

目标平台为 Linux x86_64、CPython 3.10 和 Bash。所需系统软件及模型说明见[环境准备](docs/setup.md)。基础安装会下载并校验跟随权重以及通信依赖。已有 Python 环境可运行 `python3.10 scripts/fetch_assets.py` 单独准备 SDK 与回归数据。按机器配置二选一。

```bash
bash scripts/setup.sh cpu       # CPU 离线验证
# bash scripts/setup.sh cu128  # NVIDIA CUDA 环境
```

```bash
bash follow.sh --simulate
bash follow.sh --check
bash follow.sh --sdk-check
```

仿真会输出 `routes.html`。用浏览器打开，可逐帧查看路线、障碍物和控制状态。SDK 自检使用模拟响应，无需机器人。

### 3 · 启动本地 Agent

先完成 CUDA 基础安装，再准备本地 Qwen 模型。以下示例只运行仿真。

```bash
bash scripts/setup_agent.sh
bash follow.sh --agent '运行规划仿真'
```

启动对话用 `bash follow.sh --agent`。已连接传感器时可以说“先观察画面，再找椅子”。本地文件分析、拍照授权与工具范围见 [Agent 操作指南](docs/agent.md)。

### 4 · 单独验证巡检和跟随

| 命令 | 用途 | 设备 |
| --- | --- | --- |
| `bash follow.sh --lab status` | 查看本机已配置的底图和站位 | 无需连接 |
| `.venv/bin/python examples/follow_sim.py corner` | 输出拐角跟随状态变化 | 无需连接 |
| `bash follow.sh --lab here CART` | 人工到达小车区后，按空格取景并计数 | 只读采集，保存图像 |
| `bash follow.sh --preview --local-qwen` | 本地模型选人和跟随规划 | 只读预演 |
| `bash follow.sh --agent --motion-preview` | 在已配置的巡检图上预演站点任务 | 只读预演 |

> [!IMPORTANT]
> 实机运行前核对机型、标定、网卡、监管和停止方式。现场底图、相机原图、轨迹和模型权重均未随源码分发。**透明玻璃可能被雷达漏检**，测试进门前应固定好已完全打开的门并安排监护。穿门规划结果不能证明玻璃门处于打开状态。详见[实机边界](SECURITY.md)。

## 系统结构

```mermaid
flowchart LR
    U[中文指令] --> A[本地 Qwen 与 Agent]
    A --> T[工具参数与任务权限]
    T --> I[实验室巡检]
    T --> F[描述跟随]
    T --> O[找物与观察]
    I --> S[语义地图和观察点]
    S --> N[定位与路径规划]
    F --> N
    O --> N
    L[相机 · 雷达 · 里程计] --> N
    N --> G[轨迹复核与运动控制]
    G --> R[AS2 SDK]
    I --> J[巡检台账和证据]
```

| 目录 | 入口和职责 |
| --- | --- |
| [agent](src/as2_agent/agent/) | [运行循环](src/as2_agent/agent/runner.py)、[提示词](src/as2_agent/agent/prompts.py)、[通用工具校验](src/as2_agent/agent/tools.py)、本地模型 |
| [skills](src/as2_agent/skills/) | 主动找物、接近、巡查和按描述跟随 |
| [inspection](src/as2_agent/inspection/) | 巡检调度、站点访问、会议室穿门、计数、日报 |
| [following](src/as2_agent/following/) · [follow](follow/) | 跟随决策、目标选择、ReID 和丢失找回 |
| [mapping](src/as2_agent/mapping/) · [localization](src/as2_agent/localization/) | 数据采集、GLIM、导航栅格、语义图和重定位 |
| [navigation](src/as2_agent/navigation/) · [perception](src/as2_agent/perception/) | 局部规划、窄通道、回波处理与脱困 |
| [app](src/as2_agent/app/) · [core](core/) · [sdk](sdk/) | 实时循环、反馈与控制、点云处理、隔离设备进程 |
| [tests](tests/) · [examples](examples/) · [docs](docs/) | 回归测试、可运行示例和操作手册 |

## 结果与演示

实机巡检每天向 `reports/inspection/daily/YYYY-MM-DD.csv` 追加检查时间、检查人、检查项目和检查情况。单轮 HTML 及结构化证据保存在 `reports/inspection/`，Agent 会话记录在 `reports/agent/`，跟随实验和可选录像在 `runs/`。

[查看原跟随项目的四段公开实机演示](https://github.com/DLY-23221/as2-person-follow/tree/c08310a6ca6efd31907fd88b52e2de72cc4a755e#实机演示) · [查看示例日报与复现方法](examples/README.md) · [贡献指南](CONTRIBUTING.md) · [依赖与许可](NOTICE.md)
