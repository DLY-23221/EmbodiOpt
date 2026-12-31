<h1 align="center">EmbodiOpt</h1>

<p align="center">面向宇树 AS2 的具身智能体，用自然语言调度巡检与跟随，用实机轨迹改进绕行策略。</p>

<p align="center">
  <a href="#实机案例"><strong>实机案例</strong></a>　·　
  <a href="https://github.com/DLY-23221/EmbodiOpt/raw/refs/heads/main/docs/assets/patrol/as2-lab.mp4">视频合辑</a>　·　
  <a href="#语义地图">语义地图</a>　·　
  <a href="#系统架构">系统架构</a>　·　
  <a href="#快速开始">快速开始</a>　·　
  <a href="docs/agent.md">Agent</a>　·　
  <a href="docs/harness.md">Harness / MCP</a>　·　
  <a href="docs/harness.md#自动更新绕行技能">技能优化</a>　·　
  <a href="docs/inspection.md">巡检</a>　·　
  <a href="docs/following.md">跟随</a>　·　
  <a href="docs/mapping99.md">建图</a>
</p>

## 实机案例

<table>
  <tr>
    <th width="50%">多点巡检 · 输入：检查小车数量，以及三个灭火器是否还在原地</th>
    <th width="50%">设备清点 · 输入：检查机器人数量，并返回返回点</th>
  </tr>
  <tr>
    <td><a href="docs/assets/patrol/cart-ext-hud.gif"><img src="docs/assets/patrol/cart-ext-hud.gif" width="100%" alt="AS2 从小车区依次前往灭火器 A、B、C，界面同步显示第一视角、局部地图和运动指令"></a></td>
    <td><a href="docs/assets/patrol/robot-home-hud.gif"><img src="docs/assets/patrol/robot-home-hud.gif" width="100%" alt="AS2 到机器人区取景后切换至 HOME，沿通道返回并调整朝向"></a></td>
  </tr>
  <tr>
    <td valign="top"><strong>4/4 处完成</strong>　小车区实见 2 辆车，A、B、C 三个点位各确认 1 具灭火器。</td>
    <td valign="top"><strong>清点后成功返程</strong>　到站拍摄的三帧画面均检出 3 台机器人，随后返回指定区域并调整朝向。</td>
  </tr>
</table>

<a name="系统结构"></a>

## 系统架构

![EmbodiOpt 在线执行与离线优化。记忆为本地模型提供上下文，工具调用驱动规划与执行。Harness 汇总实机轨迹，云端提出候选绕行规则，经本地验证和发布后供后续任务使用。](docs/assets/architecture.svg)

**在线执行**　本地 Qwen3.5-4B 根据指令选择工具和目标。导航模块结合语义地图与实时雷达规划路线，持续受阻时可请模型参考近期尝试选择绕行方案。运动控制器独立复核机身扫掠与制动距离。

**离线优化**　启用云端复盘后，Qwen4-Max 根据轨迹摘要和当前绕行规则生成技能补丁。若训练题表现退化，Harness 可将新旧决策差异反馈给模型进行二次反思。候选规则通过本地对照评测和独立验证后才可发布，实机通行效果仍需现场验证。

[查看执行流程](docs/architecture.md) · [查看技能验证与回退](docs/harness.md#发布已评审的指定版本) · [放大架构图](docs/assets/architecture.svg)

## 语义地图

[![实验室语义地图，标注会议室、机器人区、小车区、三个灭火器点位及固定返回点](docs/assets/semantic-map.svg)](docs/assets/semantic-map.svg)

颜色标出巡检区域，箭头标出观察位置和朝向。例如，检查会议室时，机器人先在门外核实通道，满足通行条件后再进入室内向右取景。两处照片共同用于判断人员和照明情况。

图由当前巡检底图 `patrol_low10_meeting_right38` 导出，已旋转并缩小以便阅读。白色表示建图时的空闲区域，实际通行还需结合当前雷达观测。原始点云、照片和可执行地图保留在本机。

## 实机巡检

<details>
<summary>展开第一视角实拍 · 机器人区、小车区、灭火器、会议室与返程</summary>

![机器人区实拍，AS2 从展台侧面靠近，直到两台站立和一台坐着的机器人同时入镜。左侧曲线同步显示到观察点的估计距离。](docs/assets/patrol/robot.webp)

<p align="center"><sub>第一视角 · 机器人区　｜　左侧曲线来自同一段导航日志，显示 AS2 到预设观察点的估计距离。</sub></p>

<table>
  <tr>
    <td width="50%"><img src="docs/assets/patrol/cart.webp" alt="AS2 经过坡道，转向并排停放的两辆小车" width="100%"><br><sub>绕过坡道后调整朝向，两辆小车同时入镜。</sub></td>
    <td width="50%"><img src="docs/assets/patrol/ext-a.webp" alt="墙边转向，路锥和灭火器 A 进入画面" width="100%"><br><sub>沿墙转向，在路锥旁拍到灭火器。</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/patrol/ext-b.webp" alt="AS2 调整机身朝向，露出立柱旁红箱边的灭火器 B" width="100%"><br><sub>红箱旁的瓶身清晰可见。</sub></td>
    <td width="50%"><img src="docs/assets/patrol/ext-c.webp" alt="沿白墙接近白门旁的灭火器 C" width="100%"><br><sub>沿白墙靠近第三处点位，在白门旁停稳取景。</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/patrol/meeting.webp" alt="AS2 通过打开的玻璃门，会议桌椅进入视野" width="100%"><br><sub>穿过玻璃门后，检查会议室是否有人，是否开灯。</sub></td>
    <td width="50%"><img src="docs/assets/patrol/return.webp" alt="从小车区转身，开始向返回点移动" width="100%"><br><sub>从小车区转身，沿通道返程。</sub></td>
  </tr>
</table>

</details>

[查看人员跟随实拍](https://github.com/DLY-23221/as2-person-follow/tree/c08310a6ca6efd31907fd88b52e2de72cc4a755e#实机演示)　·　[查看巡检日报示例](examples/README.md#日报示例)

## 支持的任务

EmbodiOpt 在 Linux 控制电脑上运行，实机平台为宇树 AS2。本地 Qwen3.5-4B 解析指令并选择工具，YOLO11s-seg 与 ReID 负责目标检测和跟踪。巡检和返程共用语义地图与站点导航，运动控制器结合实时雷达、里程计和全机身轨迹检查决定下一步动作。

| 任务 | 一句话示例 | 可查看的结果 |
| --- | --- | --- |
| 设备清点 | 检查小车和机器人数量 | 到站照片、可见数量、与登记数量的差异 |
| 灭火器巡检 | 看看三处灭火器还在不在原位 | A、B、C 各点的观测和待复核项 |
| 会议室检查 | 去会议室看看有没有人，灯开着吗 | 入口通行情况、可见范围内的人员、基于亮度的照明估计 |
| 找物并拍照检查 | 找到柱子前的绿植，走到它面前拍照 | 搜索记录、目标位置和居中照片 |
| 跟随可疑人员 | 跟随穿绿色上衣的那个人 | 按描述选人，经操作者确认后跟随，留存轨迹和任务状态 |
| 返回固定点 | 检查小车数量，完成后返回 | 返回区域、最终朝向或未到达原因 |

可以单独安排一个点位，也可以组合任务。需要返程时请在指令里说“返回”。

## 快速开始

### 1 · 先运行离线示例

在项目根目录执行以下命令。它们不连接设备，也不下载模型。

```bash
bash follow.sh --help
python3.10 examples/agent_tools.py
python3.10 examples/inspection_report.py
```

巡检示例用合成数据生成 HTML、JSON 和 CSV。打开终端输出的报告地址，就能看到“登记 3 台、实见 2 台”怎样写入台账。示例保存在 `reports/examples/`。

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

用 `bash follow.sh --harness list` 查看近期任务。[MCP 客户端](docs/harness.md#先做离线验证)可提交任务，由本机领取执行。按需启用 Qwen4-Max 复盘，可[回放受阻场景](docs/harness.md#历史场景回放与二次反思)或[验证和发布绕行技能](docs/harness.md#自动更新绕行技能)。

### 4 · 单独验证巡检和跟随

| 命令 | 用途 | 设备 |
| --- | --- | --- |
| `bash follow.sh --lab status` | 查看本机已配置的底图和站位 | 无需连接 |
| `.venv/bin/python examples/follow_sim.py corner` | 输出拐角跟随状态变化 | 无需连接 |
| `.venv/bin/python examples/return_recovery.py` | 对比三种返程位置下的候选退距和转身空间 | 无需连接 |
| `bash follow.sh --lab here CART` | 人工到达小车区后，按空格取景并计数 | 只读采集，保存图像 |
| `bash follow.sh --preview --local-qwen` | 本地模型选人和跟随规划 | 只读预演 |
| `bash follow.sh --agent --motion-preview` | 在已配置的巡检图上预演站点任务 | 只读预演 |

实机操作前请阅读[设备与数据边界](SECURITY.md)。巡检需要先配置本地底图和观察点。首次联调可用 `--motion-preview` 查看起点定位与候选路线。

<details>
<summary>查看跟随规划器的三组离线轨迹</summary>

![跟随规划器在直角转弯、绕过窄缝、后退重规划三个合成场景的轨迹](docs/assets/trajectories.svg)

绿色为机身中心轨迹，黄色为目标，箭头表示停止时的朝向。三组场景均为合成仿真。

</details>

## 项目结构

<details>
<summary>代码目录</summary>

| 目录 | 入口和职责 |
| --- | --- |
| [agent](src/as2_agent/agent/) | [运行循环](src/as2_agent/agent/runner.py)、[工具校验](src/as2_agent/agent/tools.py)、[Harness](src/as2_agent/agent/harness.py)、[MCP 服务](src/as2_agent/agent/mcp_server.py) |
| [skills](src/as2_agent/skills/) | 主动找物、接近、巡查、按描述跟随和[绕行规则](src/as2_agent/skills/station_recovery/SKILL.md) |
| [inspection](src/as2_agent/inspection/) | 巡检调度、站点访问、会议室穿门、计数、日报 |
| [following](src/as2_agent/following/) · [follow](follow/) | 跟随决策、目标选择、ReID 和丢失找回 |
| [mapping](src/as2_agent/mapping/) · [localization](src/as2_agent/localization/) | 数据采集、GLIM、导航栅格、语义图和重定位 |
| [navigation](src/as2_agent/navigation/) · [perception](src/as2_agent/perception/) | 局部规划、窄通道、回波处理与脱困 |
| [app](src/as2_agent/app/) · [core](core/) · [sdk](sdk/) | 实时循环、反馈与控制、点云处理、隔离设备进程 |
| [tests](tests/) · [examples](examples/) · [docs](docs/) | 回归测试、可运行示例和操作手册 |

</details>

## 任务记录

| 本地路径 | 保存内容 |
| --- | --- |
| `reports/inspection/daily/YYYY-MM-DD.csv` | 每日追加检查时间、检查人、检查项目和检查情况 |
| `reports/inspection/` | 单次巡检的 HTML 明细、取景和结构化证据 |
| `reports/agent/` | Agent 对话与工具调用记录 |
| `reports/harness/tasks.sqlite3` | 任务队列、历史访问和[已发布的技能版本](docs/harness.md#发布已评审的指定版本) |
| `reports/harness/skills/` | [绕行技能更新](docs/harness.md#自动更新绕行技能)、候选文档与离线评分 |
| `runs/` | 运动日志、路线回放及可选录像 |

[文档索引](docs/README.md)　·　[离线示例](examples/README.md)　·　[执行链路](docs/architecture.md)　·　[参与开发](CONTRIBUTING.md)　·　[依赖与许可](NOTICE.md)
