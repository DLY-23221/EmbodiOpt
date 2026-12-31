# EmbodiOpt · 从指令到运动

![EmbodiOpt 的五个核心模块与反馈路径](assets/architecture.svg)

## 五个模块怎样协作

| 模块 | 职责 |
| --- | --- |
| 大模型 | 本地 Qwen3.5-4B 理解中文指令，提出工具调用。 |
| 记忆系统 | 会话历史供追问参考，近期绕行记录帮助判断哪些方向已经尝试过。 |
| 规划系统 | 调度巡检点位。导航时全局路线提供参考，局部规划器根据实时雷达调整走法。 |
| 工具与技能 | 提供观察、找物、跟随、巡检和返程能力。调用前由 Agent 核对参数与权限。 |
| 执行与反馈系统 | 原地观察直接返回结果。运动指令经复核后交给 AS2 执行，传感器反馈用于下一帧规划。 |

## 一次巡检如何执行

以“检查小车数量，并返回固定点”为例。

1. [启动器](../follow.sh) 选择对应的 Python 环境。控制台参数定义本轮可用的传感器、照片和运动权限。
2. [Agent](../src/as2_agent/agent/runner.py) 处理一轮对话。通用工具格式见 [tools.py](../src/as2_agent/agent/tools.py)，找物与接近提示见 [prompts.py](../src/as2_agent/agent/prompts.py)。实验室工具另由 [lab85.agent_task](../src/as2_agent/inspection/lab85.py) 核对区域和返程意图。
3. [巡检调度](../src/as2_agent/inspection/lab85.py) 将小车区解析为 `CART`，申请访问 `CART-C`。本轮需要返程时才调用 `return_home`。到站检查与返回共用站点执行器。
4. [巡检底图](../src/as2_agent/inspection/patrol99.py) 提供场地区域和观察位姿。[站点执行](../src/as2_agent/inspection/station85.py) 处理起点定位、途中校正、路径更新、停稳和取景。会议室另有[穿门逻辑](../src/as2_agent/inspection/meeting85.py)。
5. [本地识别](../src/as2_agent/inspection/inspect85.py) 处理到站图像。设备数量和登记值分开记录。[报告模块](../src/as2_agent/inspection/report85.py) 维护每次任务明细和每日 CSV。

## 三种目标，共用执行链路

| 任务 | 目标如何产生 | 关键模块 |
| --- | --- | --- |
| 跟随 | 用户确认的目标人物，随观测更新 | [描述跟随](../src/as2_agent/skills/follow_skill85.py) · [人物跟踪](../src/as2_agent/following/person53.py) · [跟随决策](../src/as2_agent/following/follow56.py) |
| 主动找物 | 类别、颜色、参照物与实时检测候选 | [任务状态](../src/as2_agent/skills/mission78.py) · [目标解释](../src/as2_agent/skills/target82.py) · [物体测距](../src/as2_agent/skills/object79.py) |
| 巡检和返回 | 语义地图中的固定目标与现场占用 | [站点访问](../src/as2_agent/inspection/station85.py) · [返程点](../src/as2_agent/inspection/home99.py) |

执行时，[主循环](../src/as2_agent/app/preview50.py) 组织传感器数据、状态和控制复核。[局部规划器](../src/as2_agent/navigation/nav50.py) 与[机身轨迹检查](../src/as2_agent/navigation/lattice50.py) 处理候选运动。[运控监督](../src/as2_agent/app/drive56.py) 与[独立 SDK 进程](../src/as2_agent/app/sport56.py) 管理实际运动接口。模型没有任意速度或 shell 工具。

## 途中校正和受阻恢复

| 阶段 | 输入与输出 | 实现 |
| --- | --- | --- |
| 位置复核 | 配对图像、点云和里程计产生候选校正，交给站点执行器复核 | [定位证据](../src/as2_agent/inspection/route_evidence85.py) · [站点执行器](../src/as2_agent/inspection/station85.py) |
| 普通路段绕行 | 本地规划持续受阻时，Qwen 可以结合全局图、局部图、第一视角和近期尝试记录，选择已通过预检的绕行、短步，或指定方向请求新一帧复核 | [绕行建议](../src/as2_agent/inspection/recovery_advice85.py) |
| 到站转向 | 根据扫掠结果选择侧移或后退。返程还要保持在返回区内 | [转向恢复](../src/as2_agent/inspection/turn_recovery85.py) · [后方地面](../src/as2_agent/following/trail58.py) |

模型建议仍需通过当前帧运动复核。返回区内的转身和短退由本地控制器处理。详见[返程排查与离线复现](recovery.md)。

## 记录如何复用

| 记录 | 使用范围 | 实现 |
| --- | --- | --- |
| 最近三轮问答 | 在同一会话中帮助理解追问。历史指令不能授权新一轮运动 | [Agent.save](../src/as2_agent/agent/runner.py) |
| 最近四次绕行反馈 | 当前站点任务中记录已选方向、净位移、转角、耗时和结束原因，供下一次绕行参考 | [绕行反馈](../src/as2_agent/inspection/recovery_advice85.py) |
| 到站观测和任务结果 | 巡检记录写入单次 HTML 明细与每日 CSV，便于人工核对 | [巡检记录](../src/as2_agent/inspection/report85.py) |

## 任务管理与技能复核

[MCP 服务](../src/as2_agent/agent/mcp_server.py)与本地 Agent 共用 [Harness](../src/as2_agent/agent/harness.py) 的任务记录。本机领取任务时确定执行权限。[跨任务记忆](../src/as2_agent/agent/memory.py)按地图和站点汇总历史访问，供[任务复盘](../src/as2_agent/agent/review.py)使用。

- [选路对照](../src/as2_agent/agent/evolution.py)在历史场景中比较参数，保留离线报告。
- [绕行技能优化](../src/as2_agent/agent/skill_evolution.py)在显式启用云端后提交筛选过的训练摘要。本机模型对比新旧规则，独立验证集留在本地。[指定版本发布](harness.md#发布已评审的指定版本)会重新核验候选，下一次本站任务才会读取新版本。每次绕行仍须通过实时运动复核。

## 地图与数据

- [建图](../src/as2_agent/mapping/) 包括连续采集、GLIM 配准、三维和二维占据、地图清理及语义区域标注。
- [重定位](../src/as2_agent/localization/) 包括雷达匹配、视觉参考、方向退化分析和位姿校正。站点执行器消费结果。
- [近场感知](../src/as2_agent/perception/) 和 [core](../core/) 处理点云、地面、历史边界与反馈。离线地图和实时测量的用途见[地图说明](map70.md)。
- [follow](../follow/) 保存共用视觉、选人和控制基础模块。[sdk](../sdk/) 与 [core](../core/) 保留隔离子进程依赖的文件布局。部分模块名保留数字后缀，便于对应旧轨迹字段和诊断日志。

## 目录设计参考

[OpenAI Agents SDK](https://github.com/openai/openai-agents-python) 将库源码、示例和测试分区。[LangGraph](https://github.com/langchain-ai/langgraph) 按职责分开工作流实现和示例。[LeRobot](https://github.com/huggingface/lerobot) 为机器人源码、脚本、文档和实验提供独立目录。本项目沿用这些组织方式，运行依赖仍由 AS2 设备接口和本地模型决定。
