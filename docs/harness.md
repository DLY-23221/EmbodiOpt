# EmbodiOpt · 本地任务管理与 MCP

`bash follow.sh --agent` 为每轮对话记录任务号。Harness 负责任务领取、状态更新和结果核对。MCP 客户端可复用同一批巡检、返程、找物、拍照和跟随技能。本机操作员选择运行方式。

## 先做离线验证

Python 3.10 及以上可用。安装脚本会在独立的 `.venv-mcp` 中安装 [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)，并用临时数据库运行客户端与服务端测试。读取未配置地图时的区域目录、查看任务历史均无需 GPU 或设备。

```bash
bash scripts/setup_mcp.sh
.venv-mcp/bin/python examples/mcp_patrol.py
bash follow.sh --harness list
```

有[基础环境](setup.md)和已复核的[巡检图](inspection.md)后，在仓库根目录设置本机路径。使用其他基础环境时，将 `AS2_PYTHON` 设为该 Python 的绝对路径。

```bash
atlas=/path/to/verified/patrol
bash follow.sh --harness map --lab-atlas "$atlas"
bash follow.sh --harness plan --lab-atlas "$atlas" --start HOME CART ROBOT --home
.venv-mcp/bin/python examples/mcp_patrol.py --lab-atlas "$atlas" --start HOME CART ROBOT --home
```

以上两种预演调用同一规划器。省略 `--start` 时里程从第一站算起，单站可能显示 0 米。实机使用现场定位。会议室门内观察点在 `conditional` 中，实际通行条件由执行器复核。

## 从 MCP 提交到本机领取

```bash
.venv-mcp/bin/python examples/mcp_patrol.py --lab-atlas "$atlas" --start HOME CART ROBOT --home --submit demo-001
bash follow.sh --harness list
```

`demo-001` 是客户端的请求编号，重复提交相同请求会取回原任务。新一轮实验换一个请求编号。复制输出的 32 位 `task_id`，核对地点、目标和是否返程。以下命令使用[本机 Agent 环境](agent.md)完成一次离线规划并写入本地报告。

```bash
id=替换成返回的任务编号
bash follow.sh --harness status "$id"
bash follow.sh --agent --lab-atlas "$atlas" --task-id "$id"
bash follow.sh --harness status "$id"
```

每个任务只能领取一次。离线规划完成显示 `PLANNED`。若要验证现场起点，重新提交任务并在领取时加 `--motion-preview`。可用 `bash follow.sh --harness cancel "$id"` 撤销未领取的任务。地图或返回点文件发生变化时请核对版本并重新提交。服务端未指定地图且无本机默认图时，任务没有绑定地图，领取前需核对本机所选巡检图。

实机运动仍需在本机交互终端使用 `--allow-motion`，独立拍照可用 `--allow-photo`。单独返程需要现场预演或实机模式。跟随保留本人同意、终端确认和窗口选人流程。设备操作前阅读[设备与数据边界](../SECURITY.md)。运行中请在本机按 S 或空格请求停止，Q 退出。MCP 无法急停。进程异常退出时请遥控接管并确认停稳。若强制终止导致状态停留在 `RUNNING`，请核对本机日志，系统不会自动重发该任务。

## 接入 MCP 客户端

客户端以 stdio 启动服务。使用本地绝对路径。可省略 `--lab-atlas` 和对应目录以使用项目的默认巡检图。

```json
{
  "mcpServers": {
    "as2": {
      "command": "bash",
      "args": ["/path/to/EmbodiOpt/follow.sh", "--mcp", "--lab-atlas", "/path/to/verified/patrol"]
    }
  }
}
```

| 工具 | 参数和行为 |
| --- | --- |
| `get_semantic_map` | 返回版本、六处区域是否已标注、是否设置返程点 |
| `get_experience` | 按 `zone` 查询同版站位的实机访问统计。可选六个巡检区或 `HOME`，无云端调用 |
| `preview_patrol` | `zones` 按顺序规划，可传 `start` 和 `home` |
| `inspect_lab` | `zones`，可选 `room_check` 为 `both`、`people` 或 `light`。仅在明确要求返程时设 `home=true`。可传离线假设起点 `start` |
| `return_home` | 请求返回已标注的返回区 |
| `find_object` | `target` 填物品描述，`approach` 默认关闭 |
| `follow_person` | `target` 填一位同意被跟随的目标的衣着描述 |
| `take_photo` | 请求原地拍照，图片留在本机 |
| `get_task_status` | `task_id` 查询执行模式、当前区域和简要结果 |
| `cancel_task` | `task_id` 仅撤销 `PENDING` 请求 |

区域编号为 `CART`、`ROBOT`、`EXT-A`、`EXT-B`、`EXT-C` 和 `MEETING`。五个提交工具支持可选的 `request_id`。客户端重试请沿用同一编号，避免生成重复请求。服务不接收速度、坐标、文件名或执行权限。客户端能看到任务参数和结果摘要，接入外部模型前请确认数据授权。

## 结果与历史实验

- `PENDING` 等待领取，`RUNNING` 表示程序正在处理，`current` 记录巡检当前站。不能据此推断机身是否在动。
- 离线规划、现场预演、历史回放分别标记为 `PLANNED`、`PREVIEWED`、`REPLAYED`。跟随进程正常结束记为 `SESSION_ENDED`。
- 核实到数量异常仍保留实际计数和 `MISMATCH`。未核实的项目进入 `REVIEW`，中途未到达或未按要求返回可显示 `PARTIAL`。检查结果以各站明细为准。
- 数据保存在 `reports/harness/tasks.sqlite3`。若要隔离测试，可给本机 Agent 和 MCP 服务设置相同的 `AS2_HARNESS_DB` 绝对路径。原始对话、报告和每日 CSV 仍在原目录。

```bash
bash follow.sh --harness audit /path/to/runs
```

该命令只统计原始运行目录下的实机站点访问摘要，排除预演和二次归档。会议室 `OBSERVED` 记录另按门口受阻、雷达不足、室内采样等分类。当前协议中 `INDOOR_SAMPLES` 要求开门、最后视角为 MEETING-R 且至少九帧。这个指标只反映采集证据，人员和照明判断仍需查阅巡检明细。

## 跨任务经验与复盘

本机 Agent 在实机巡检和返程结束后索引站点访问，巡检明细生成后补上核对结果。旧实验可从另一个项目目录导入。原文件只读，重复导入按运行编号去重。

```bash
project=/path/to/previous/project
atlas=/path/to/verified/patrol
bash follow.sh --harness learn "$project/runs"
bash follow.sh --harness memory MEETING --lab-atlas "$atlas"
bash follow.sh --harness review HOME --lab-atlas "$atlas"
```

- `learn` 读取 `runs/AS2_R6*_mission_*/report/summary.json`，自动查找同一项目的 `reports/inspection/visit_*/result.json`。其他目录用 `--reports` 指定。只有实机站点访问参与统计。没有可核对站位版本的摘要计入 `unmatched`，补齐明细后可以再次导入。
- `memory` 按几何地图版本、语义站位快照和目标区域匹配，返程还核对返回点位姿。`outcomes` 记录任务结束状态，`checks` 记录检查结果，`counts` 汇总已核实数量。移动设备的历史数量无法回答当前是否在场。没有同版证据时访问数为零。
- `issues` 统计出现过某项规划状态的访问次数，`frames` 统计相应帧数。一趟可以出现多种状态，不能由此推断停车次数或唯一原因。操作员取消单独记录。每次复盘先按涉及的访问次数选择排查重点。
- `detours` 只统计有候选、实际选择与后续反馈的绕行。绕行终点到达只代表该段完成。先前的局部选择仅在本次也提供该方向、位置相距不超过 30 厘米、朝向差不超过 15° 时提供给本机 Qwen。两项范围是初始经验检索参数，尚待实机验证。当前扫描和本地执行复核仍需通过。

### 可选的云端复盘

云端复盘默认使用阿里云百炼 [Qwen4-Max](https://help.aliyun.com/zh/model-studio/qwen4-max)（`qwen4-max`）。普通 Agent、MCP 和本地复盘不会触发云端复盘。先运行不带 `--cloud` 的 `review` 命令，核对将发送的 `visits` 和 `evidence`。确认允许发送后再加 `--cloud`，调用可能产生费用。

使用北京地域的 `DASHSCOPE_API_KEY`。如果终端还没配置密钥，可用 Bash 隐式读取。不要把密钥写进仓库、MCP 客户端配置或命令参数。

```bash
read -rsp '百炼 API Key ' DASHSCOPE_API_KEY
echo
export DASHSCOPE_API_KEY
bash follow.sh --harness review MEETING --lab-atlas "$atlas" --cloud
```

配置 `DASHSCOPE_WORKSPACE_ID` 后使用[北京业务空间专属域名](https://help.aliyun.com/zh/model-studio/regions/)，只填业务空间 ID。未配置时沿用 `dashscope.aliyuncs.com`。复盘不读取自定义 `DASHSCOPE_BASE_URL`。请求采用[百炼 Responses API](https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-responses) 的严格 JSON Schema，设置 `store=false` 和 `reasoning.effort=none`，将 1400 个输出 token 的预算留给复盘结果。仅发送固定提示词、问题类型和聚合次数。不会附带区域名、地图、坐标、相机图像、原始日志、用户指令或任务编号。

返回 `source=qwen`、`model=qwen4-max` 表示已采用百炼结果。`source=local` 表示使用本地分析。缺少百炼密钥时显示 `MISSING_KEY`，不会自动切换到其他服务商。原有 OpenAI 入口需显式使用 `--cloud --provider openai` 和 `OPENAI_API_KEY`。如曾设置 `AS2_REVIEW_MODEL`，运行 `unset AS2_REVIEW_MODEL` 可恢复所选服务的默认模型。

云端只能从有记录的问题中挑选复核重点，文字分析和对照实验建议只在本机终端显示。模型无工具权限，输出不会自动写入技能或控制器。连接失败、拒答或格式错误时保留本地结果并显示原因。无历史或无可分析的问题时不发起请求。

#### 判断云端复盘是否完成

看 `cloud.response_status` 判断服务端是否完成生成，看 `source` 判断最终采用了哪份结果。HTTP 200 只说明请求获得成功响应。若服务端报告用量，`cloud.output_tokens` 会显示输出 token 数。一次命令最多请求一次，不自动重试。

| 看到的字段 | 含义与处理 |
|---|---|
| `source=qwen`，`status=OK` | 已采用百炼的复盘结果 |
| `source=local`，`cloud.response_status=completed` | 服务端报告已完成，本地未采用。查看 `cloud.reason`，例如 `REFUSAL` 表示拒答，`OUTPUT_JSON` 表示正文无法解析，`UNKNOWN_PRIORITY` 表示问题类别不在证据列表中 |
| `cloud.reason=MAX_OUTPUT_TOKENS` | 服务端报告输出达到上限，复盘未完成 |
| `cloud.reason=RESPONSE_JSON` | 无法解析接口返回的外层 JSON，无法确认生成状态 |
| `cloud.reason=ASSESSMENT_TOO_LONG` 或 `EXPERIMENT_TOO_LONG` | 单项原文超过 2048 个字符。对应的 `chars` 记录字符数，和整次请求的 token 数分开计算 |
| `cloud.reason` 以 `_EMPTY`、`_TYPE` 或 `_CONTROL` 结尾 | 分别表示字段为空、类型不符或含无法安全显示的字符。普通换行、排版空格和部分零宽字符会自动整理，`normalized` 记录处理的字符数 |
| `cloud.reason=HTTP_ERROR` | 查看 `cloud.http_status`。若为 401，可核对北京地域的密钥和业务空间 |
| `cloud.reason=TIMEOUT` 或 `CONNECTION_ERROR` | 客户端未获得完整响应，无法据此判断服务端是否已运行 |
| `status=INVALID_KEY_FORMAT` | 密钥中含非 ASCII 字符、内部空白或控制字符，未发送请求 |

排查时只分享 `source`、`status` 和 `cloud`。程序不会在诊断中输出密钥、原始响应正文或服务端错误消息。

## 离线选路技能优化

`evolve` 用同一版本巡检图和历史首次定位姿态做选路对照。它只评估到站前的全局路径。会议室终点在门外，能否穿门仍由现场判断。支持 `CART`、`ROBOT`、`EXT-A`、`EXT-B`、`EXT-C`、`MEETING` 和 `HOME`。运行需要项目基础环境。

```bash
project=/path/to/previous/project
atlas="$project/reports/mapping99/your_patrol_atlas"
bash follow.sh --harness learn "$project/runs"
bash follow.sh --harness evolve MEETING --lab-atlas "$atlas"
```

若原始数据放在别处，追加 `--runs /path/to/runs`。每批结果单独保存在本机 `reports/harness/evolution/`。打开命令返回的 `html` 查看路线叠加与指标，`report.json` 保存地图文件摘要、候选、选择依据和逐例结果。报告包含实验室布局和起点，请勿公开上传。

### 如何选择候选

1. 从经验库按地图、语义标注、站点和返回点版本检索历史任务。逐个核对原始摘要，跳过预演、记录不一致和缺失起点的样本。
2. 将相距不超过 30 厘米、朝向相差不超过 15° 的起点连成组。同组不拆分。按运行编号固定排序，预留约三分之一的组做独立验证，至少一组。少于两组时返回 `INSUFFICIENT_DATA`。这里的训练只做候选比较，不更新模型权重。
3. 用原巡检规划器计算基准路线。分别尝试把靠近障碍的软代价加倍（`MORE_SPACE`）、把平滑时首轮高斯滤波的标准差从 11 格改为 16 格（`WIDER_BENDS`）以及同时使用两项（`SPACE_AND_BENDS`）。原地图、终点、通行条件和运动控制不变。
4. `ADAPTIVE` 为每个起点重新计算上述路线。只在静态扫掠通过且几何指标有改善时换路线。多个候选合格时依次优先累计转向更少、距离更短、最小中心距更大。
5. 训练中至少改善一次，且没有退化、未验证或指标取舍的策略才可入选。本地按改善次数选取。加 `--cloud` 时，Qwen4-Max 可选择其中一项或 `KEEP`，并给出复核假设。验证集只在选定策略后评估。模型无法写入控制参数。

```bash
bash follow.sh --harness evolve MEETING --lab-atlas "$atlas" --cloud
```

云端至多请求一次，可能产生调用费用。除固定指令和候选编号外，只发送训练集问题统计和合格策略的比较次数。验证集、地图、坐标、路线和原始记录留在本机。没有候选时跳过请求。缺少密钥、网络错误或返回未授权的编号时回到本地选择。查看 `source` 和 `cloud` 确认来源。模型建议保存在本机报告中。

### 如何读结果

静态检查在 2 厘米地图上使用 42 厘米包络，按每段先转向再平移的假设检查全机身扫掠，包括起步和到达朝向。未知区域不能通过。累计转向是折线方向变化的总和。最小中心距是沿线采样格中心到最近非空闲格中心的距离，不等于机身侧面净空。比较精度为 0.001 米和 0.1°。原路线未通过而新路线通过也记为改善。两条均通过时，须里程和转向不增加、最小中心距不减且至少一项改善。

| 状态 | 解释 |
|---|---|
| `KEEP` | 本轮保留原策略，没有验证新路线 |
| `NO_GAIN` | 验证没有改善 |
| `REGRESSION` / `TRADEOFF` / `UNVERIFIED` | 出现退化、指标取舍或两条路线都未通过 |
| `FOR_REVIEW` | 留出样本中至少一次改善、其余无变化，值得人工复核 |

所有结果均为 `applied=false`。这项回放无法还原临时障碍、实际速度、定位漂移和控制延迟，不能证明巡检成功率已经提高。更改数据集后会重新分组，反复针对同一批验证结果调参后应另采新起点复核。

## 历史场景回放与二次反思

```bash
atlas=/path/to/verified/patrol
bash follow.sh --harness evolve MEETING --lab-atlas "$atlas" --dynamic
bash follow.sh --harness evolve MEETING --lab-atlas "$atlas" --dynamic --cloud --reflect
```

第一条试验命令在本地使用净空软代价 125% 和初始平滑标准差 13 格。第二条允许云端提出参数，并在训练退化时额外反思一次，最多两次计费请求。去掉 `--reflect` 最多请求一次。需要有效的实机任务记忆和对应的 `report/trace.jsonl`。切换目标时替换 `MEETING`。

### 复核每次受阻

- Harness 按帧号、时间、站点、配准状态和位姿对齐雷达记录。帧数、连续受阻段和运控日志的 STOP 事件分别统计。连续段要求同原因、帧号相邻、间隔不超过 350 ms。STOP 事件数也不能直接当成物理停稳次数。
- `TURN_BLOCKED` 使用记录的目标转角。轨迹受阻按当时的速度、过渡速度和探测距离重建，倒车制动单独使用记录的实测速度。保留原记录中的 42 或 38 厘米执行宽度。旧日志的局部栅格轴从边界点间距估算，无法拟合的帧不作为空闲证据。当前帧占用、滚动地图新旧边界和底图占用分别复核。原始逐点雷达与全部内部状态无法从这些日志恢复。
- 每帧按最先接触的层次计一次。`BODY_CENTER` 和 `BODY_CELL` 对应建模机身覆盖格中心或触及格边缘，`BUFFER` 对应加上保护余量才触格，`SAMPLING` 对应原采样余量触格而约 1 mm 间距的参考采样未复现。`CLEAR` 仅代表没复现，`UNVERIFIED` 代表缺少依据。对 `BUFFER` 另算保留 70% 附加余量时的接触情况。此对照不缩小机身或栅格，结果不参与选路放行。

### 比较候选与保留原版

1. 每次访问从有路线和雷达边界的进场帧中按位移抽取至多四个快照。每个快照从记录的实际位姿重新规划至同一目标。会议室进场目标在门外。两条路径同时使用静态图和该帧的局部占用，保留 42 厘米扫掠，检查整条路径的转向和平移。每个快照中障碍位置固定，无法推断走上另一条路线后会看到什么。
2. 云端只收到训练汇总，可以选择 `KEEP` 或提出 `CUSTOM`。仅允许 `clearance_pct` 为 50 至 200 的整数，`sigma_cells` 为 6 至 18 的整数。基准分别为 100 和 11。首轮请求失败时标明原因并做本地对照。仅对云端有效提案启用可选的额外请求。
3. 训练中出现 `REGRESSION` 就暂停该候选。若两项都改了，在退化快照分别恢复净空偏好和初始平滑参数，报告中可切换 `RESET_COST` 与 `RESET_SMOOTH`。原路线扫掠通过、候选未通过单列为 `LOST_SWEEP`。消融结果用于定位原因，不自动替换参数。
4. `--reflect` 反馈上一轮的参数和汇总，至多选 12 个样本，退化优先。仅含对照分类、单项撤销结果和候选减基准的里程毫米、转向十分之一度、最小中心距毫米差值。轨迹、帧号和地图留在本机。修正最多一次，须重跑所有训练快照。重复提案、无效回复和 `KEEP` 均停止重试。
5. 只有训练至少改善一次，其余均不变，且记录完整时才对留出的场景试验选路。训练未通过时 `validation_gate=NOT_RUN`，报告仍统计全体历史受阻事件。验证数据不进入反思。验证也须有改善且无其他损失才标记 `FOR_REVIEW`。所有结果都保留原实机版本。

本机 `report.json` 中的 `proposal`、`reflection`、`rounds`、`audits` 分别保存首轮建议、二次反思、每轮比较和逐帧复核。云端参数仅由 Python 离线规划器消费。不会改写 `SKILL.md`，不会将复盘文字注入本地 Qwen 的决策提示。

## 自动更新绕行技能

`skill` 参考 [SkillOpt 附录 C](https://arxiv.org/pdf/2605.23904#page=21) 实现了针对巡检和返程的文本优化流程。原有的 `review`、`evolve` 命令仍分别负责复盘和规划参数实验。它们的英文或中文诊断不会写入技能。

### 先看输入

```bash
atlas=/path/to/verified/patrol
bash follow.sh --harness skill MEETING --lab-atlas "$atlas" --status
bash follow.sh --harness skill MEETING --lab-atlas "$atlas"
```

可将 `MEETING` 替换为 `CART`、`ROBOT`、`EXT-A`、`EXT-B`、`EXT-C` 或 `HOME`。本机 Agent 自动记录巡检。旧记录可按上文用 `learn` 导入。技能复盘默认同时查找 Agent 项目和地图所属项目的 `runs`，同一编号有多份摘要时跳过。加 `--runs /path/to/runs` 可限定到一个目录。无可用训练记录时会返回 `INSUFFICIENT_DATA`。

默认只在本地生成预览。终端给出的 `context` 指向便于阅读的上下文，`prompt` 对应完整请求体。预览不连接设备、不调用模型。运行云端模式时，先用当前技能执行本机训练题，再将选择及得分补入实际请求。两种模式都不保存请求头或密钥。

| 输入 | 来源与用途 |
| --- | --- |
| `instructions`、`target`、`task` | 告诉优化模型这次要改进的决策、可选动作和任务目标。不会发送原始对话 |
| `current_skill` | 当前站点生效的完整 Markdown。首次使用[内置技能](../src/as2_agent/skills/station_recovery/SKILL.md) |
| `trajectories` | 按原有起点分组留出验证访问。只取训练集，优先选择有当前技能执行反馈的访问。至多取 8 次访问，每次按时间顺序均匀抽取至多 8 段受阻记录 |
| `steps` | 前一规划状态、首帧任务阶段、距回放目标的粗分段、受阻原因、连续帧数、首帧扫掠接触来源和下一规划状态。会议室以门外回放目标为准。状态变化不能证明机身移动 |
| `detours` | 有记录时附上实际候选的宽度、相对剩余距离和转角、模型选择、雷达复核和执行反馈。只记录已选择方向的实际结果。旧日志没有版本时标为 UNKNOWN |
| `evidence`、`check`、`room` | 训练集统计、每次核对结果与会议室观测证据。看见受阻帧仍可能最终完成任务 |
| `policy_probes` | 人工标注的文字选择题。真实请求中包含本地模型当前选择和 0/1 得分。与实机记录分开 |
| `step_buffer` | 二次反思附上前一轮候选全文、编辑、新旧选择和训练评分，避免优化模型猜测退化原因 |
| `meta_skill` | 同一站点和版本下最近 3 组编辑与训练结果，以及最近 24 轮的操作统计。它是简化的优化经验摘要，未实现论文完整的跨轮指导生成 |
| `budget` | 每轮最多改 2 条，最多保留 6 条，每条 4 至 68 个字符，限中文短句。支持追加、在条目后插入、替换和删除。标题和代码侧约束不可修改 |

### 离线对照和发布

离线对照需要本机 Qwen3.5-4B 和 CUDA。仅生成新建议时需要百炼密钥。可用 `AS2_AGENT_PYTHON` 指定 Agent Python，用 `AS2_QWEN_DIR` 指定本机模型目录，默认为仓库的 `weights/Qwen3.5-4B`。基础 Python 环境用 `AS2_PYTHON` 指定。

```bash
bash follow.sh --harness skill MEETING --lab-atlas "$atlas" --cloud --reflect
```

首轮请求由百炼模型生成结构化编辑，默认使用 Qwen4-Max。请求中的 JSON Schema 限制正文字符、长度和修改条数，本地收到建议后再次检查。显式开启 `--reflect` 后，格式错误或训练退化时共可再请求一次。修复格式时只附上本机生成的错误代码、字段、序号、计数及适用的字符类别、位置和改写提示，不回传被拒绝的正文或字符编码。受保护内容直接拒绝。新一轮仍从原正式版应用编辑。空建议、重复候选、格式错误、模型异常或证据不足时保留当前版本。`--cloud --promote` 生成一份新候选并允许本轮通过对照后自动发布。

本地 Qwen 使用与巡检相同的选择和输出校验函数。训练和独立验证各有 6 道人工标注的文字题，涵盖净空、剩余距离、失败经历、可选方向和等待。候选必须在两组分别至少多答对一题，没有任何原来正确的选择退化，且没有非法输出。验证题、验证分数和留出实机访问均不交给优化模型。该测试衡量的是文本决策，不包含实机三图、真实运动结果或通行安全验证。训练或验证没有改善时保留旧版。现场表现需另行核对。

| 状态 | 含义 |
| --- | --- |
| `PREVIEW` | 查看将使用的上下文，未发请求 |
| `KEEP`、`NO_GAIN`、`REGRESSION`、`INVALID_CHOICE` | 保留当前版本。检查每轮的训练结果和 `validation_gate` |
| `FOR_REVIEW` | 两组通过，本次未授权自动发布 |
| `PROMOTED` | 已发布。下一次本站巡检开始时读取，运行中的任务不切换 |
| `INVALID_RESPONSE` | 查看 `cloud.reason`。若为 `INVALID_SKILL_PATCH`，`cloud.patch_error` 给出失败字段、错误代码和适用时从 1 开始的条目序号。修复前的诊断保存在 `first_cloud`。只有已经执行对照的版本才会出现在 `rounds` |
| `LOCAL_MODEL_ERROR`、`MISSING_AGENT_ENV` | 核对本地 GPU、模型文件和 Python 环境。基线推理异常时不发云端请求 |

`CHARSET` 表示正文含有不允许的字符，或整条缺少汉字。查看 `kind` 和 `hint` 了解类型及改写方法。遇到非法字符时，`position` 从 1 开始计算，指向空格和已知字段名等规范化后的正文。仅本机报告保留首个非法字符的 Unicode 编码 `codepoint`。例如“净空大于0.1米”会在第 5 个字符报告 `NUMBER` 和 `U+0030`。程序不会自行删去数值来改变建议的意思。

### 发布已评审的指定版本

将 `report` 设为本次 `FOR_REVIEW` 的报告路径。也可以传入所在目录的 `step_…` 编号。此操作仅调用本机模型，不请求云端，也不启动机器人。

```bash
report=/path/to/step_example/report.json
bash follow.sh --harness skill MEETING --lab-atlas "$atlas" --promote-from "$report"
bash follow.sh --harness skill MEETING --lab-atlas "$atlas" --status

# 如需撤回最近一次发布
bash follow.sh --harness skill MEETING --lab-atlas "$atlas" --rollback
```

发布时会核对站点、当前基线、经验库中通过训练的补丁、候选全文和逐题记录。再用本机模型对原文和候选重跑两组对照。两组均有改善且没有退化，才将这份候选原文和发布来源一起写入本机数据库。原报告记录生成时的状态，保持 `applied: false`。用 `--status` 查看当前版本摘要和来源 `published_from`。

巡检启动时终端显示本次加载版本的前十二位。巡检完成后，`--status` 中的 `usage` 按当前地图、站点和技能正文统计。旧记录缺少版本标记时不追认。每次访问保留最近十六个绕行事件，只有能配对的记录才计入相应结果。

| 字段 | 含义 |
|---|---|
| `loaded_visits` | 已加载该版本并记录摘要的实机访问数。正常通行可能没有绕行请求 |
| `requests` | 请求本机模型选择方案或指定复核方向的次数 |
| `selected`、`held`、`rejected_by_scan` | 对应模型选中并通过雷达复核、选择等待、雷达否决的次数 |
| `feedback` | 选中方向的实际反馈。条目中的 `REACHED` 仅表示抵达临时绕行点 |
| `audit.visits` | 有分阶段统计的同版访问数。旧日志缺少该字段时，无法还原每一帧未请求的原因 |
| `audit.blocked_frames` | 每个受阻帧记录一个阶段或原因，例如门区保护、地面定位、等待停稳或等待回包 |
| `audit.events` | 全程累计缺配对图像、无可用方向、发起请求、收到模型回复、等待、采纳及复核否决等事件 |

本机绕行请求把本站生效的 Skill 放入系统消息。用户消息包含三张同步图、预检结果、地面摘要、候选方案、可申请复核的方向、当前受阻原因计数、试过的方向，以及本站最近至多四次恢复反馈。新扫描否决的方向会附带未执行原因，不计作已执行的绕行。符合位置与朝向要求的历史绕行另列在 `prior_detours`。跨站保留本轮已出结果、待识别项、剩余目标和返程要求，本站候选与局部恢复反馈单独管理。

没有可用绕行方向时，持续受阻可触发[任务级复核](agent.md#定点巡检中的任务决策)。`mission78.task_decisions85` 记录请求与校验状态。SQLite 分开统计控制器恢复帧、已接受的任务级选择、定位恢复次数和具有位姿与执行结果的绕行反馈。任务级选择不计入绕行 Skill 的成功次数。

可查 `trace.jsonl` 中的 `seek57.advice_gate85` 和 `advice_input85`。只有实际收到匹配请求的推理回包才计入 `MODEL_RETURNED`。其中非空的本站反馈和邻近历史分别计入 `WITH_FEEDBACK` 和 `WITH_PRIOR`。这些计数可以重叠。超过有效时间才返回的结果可能未被导航器收到。逐条事件仅保留最近 16 条，`summary.json` 中的 `mission78.advice_usage85` 保留全站计数。云端技能优化仅附加训练访问的白名单计数，字段名为 `recovery_audit`。

下一次运行 `skill` 可先在本地查看训练访问的 `detours`。只有显式加 `--cloud` 才会发送筛选后的训练摘要，独立留出的访问不会发送。

候选文档、原版、两轮输入和评分留在数据库旁的 `skills/<区域>/<版本>/step_*/`。正式版本以 SQLite 中已发布的文档快照为准，按站点、语义地图、内置技能和返程点（仅 HOME）隔离。仅当巡检控制器已停稳、反复受阻且有已检查选项时，才会调用本地模型比较方向。没有选项时导航器不会向模型申请绕行。选项仍需通过最新雷达复核。技能无法设置速度、占用规则、机身包络或获取运动权限。

## 会议室座位复核技能

`skill MEETING --vision` 管理 [meeting_inspection](../src/as2_agent/skills/meeting_inspection/SKILL.md)。省略 `--vision` 仍管理原来的绕行技能。两个版本记录、训练历史和回滚位置互相独立。可先查看本机版本。

```bash
atlas=../as2-person-follow/reports/mapping99/patrol_low10_meeting_right38
bash follow.sh --harness skill MEETING --vision --lab-atlas "$atlas" --status
```

### 准备样本

在本机的 `reports/harness/seats/` 下准备 `cases.json` 和人工核实的裁剪图。每组取同一次停稳、同一座位的一至三帧，保留衣物、椅背和桌下环境。图片使用相对路径，支持 PNG 和 JPEG。以下只展示一条，完整评测至少需要六组。

```json
[
  {"visit":"round01","split":"train","images":["round01/R1.png","round01/R2.png"],"expected":"EMPTY_SEAT"}
]
```

同一次巡检的全部样本使用同一 `visit`。训练组 `train` 和留出组 `validation` 各自需要真人 `PERSON`、空椅或搭放衣物 `EMPTY_SEAT`、证据不足 `UNSURE` 三类。程序拒绝跨组复用同一访问或重复图片。请勿用模型自己的预测充当人工标签。建议留出不同日期和不同光照下的实拍访问。

### 比较和发布

```bash
skill=(bash follow.sh --harness skill MEETING --vision --lab-atlas "$atlas")
cases=reports/harness/seats/cases.json
"${skill[@]}" --cases "$cases"
"${skill[@]}" --cases "$cases" --cloud --reflect
```

第一条评测命令校验清单并预览优化输入。第二条需要本地 Qwen 环境、CUDA 和百炼密钥，会产生云端调用费用。照片和留出样本全程保留在本机。云端接收当前规则、训练组帧数和人工标签、本机预测、编辑约束与训练反馈。训练退化或返回格式错误时，`--reflect` 最多增加一次请求。每一组只评价座位裁剪图分类，无法据此计算整次巡检成功率。

训练和留出组均须有改善且已有正确题都保持正确。把真人或看不清的样本判为空椅会阻止发布。出现 `FOR_REVIEW` 时，候选尚未生效。人工查看报告后，可使用同一份清单和报告中的实际 step 编号进行本地复验并发布。复验检查图片、分组、标签、当前技能及地图版本。回滚不需照片或云端。

```bash
"${skill[@]}" --cases "$cases" --promote-from step_实际编号
"${skill[@]}" --rollback
```

也可以在明确请求云端优化时同时指定 `--promote`，两组评测通过后立即发布。新版本只修改本机模型的座位复核提示，不能改动雷达、运动控制、照明或开门判断。
