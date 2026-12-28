# EmbodiOpt 可复现示例

从仓库根目录运行。所有示例均不发运动指令，前两个只用 Python 3.10 标准库。

MCP 示例用 `bash scripts/setup_mcp.sh` 安装独立环境，详见[任务管理与 MCP](../docs/harness.md)。跟随与返程示例需要[基础安装](../docs/setup.md)。若已自行安装 Python 依赖，请先运行 `python3 scripts/fetch_assets.py` 下载并校验项目的固定参考文件，之后可离线运行。

| 示例 | 命令 | 观察什么 |
| --- | --- | --- |
| [工具参数校验](agent_tools.py) | `python3.10 examples/agent_tools.py` | 读取找物参数，并验证默认模式拒绝接近动作。这里直接测试工具解析，不加载 Qwen。 |
| [巡检报告](inspection_report.py) | `python3.10 examples/inspection_report.py` | 生成一轮合成的 HTML、JSON、CSV，终端打印可打开的本地地址。 |
| [MCP 巡检客户端](mcp_patrol.py) | `.venv-mcp/bin/python examples/mcp_patrol.py` | 启动本地服务，读取巡检区域目录。默认不提交任务。 |
| [拐角跟随](follow_sim.py) | `.venv/bin/python examples/follow_sim.py corner` | 跟随控制器何时从行走切换到转向、何时达到目标间距。 |
| 后退重规划 | `.venv/bin/python examples/follow_sim.py back` | 模拟有已知后方地面的绕障恢复。 |
| [返程转身](return_recovery.py) | `.venv/bin/python examples/return_recovery.py` | 对比退 10 厘米、退 5 厘米和无可用退距的[几何预检结果](../docs/recovery.md)。 |
| 受阻停车 | `.venv/bin/python examples/follow_sim.py closed` | 无可连通路径时返回 `DISCONNECTED`。 |

## 日报示例

| 检查时间 | 检查人 | 检查项目 | 检查情况 |
| --- | --- | --- | --- |
| 09:30:00 | 笨笨（宇树 AS2） | 小车数量 | 实见 2 辆，登记 2 辆 |
| 09:30:10 | 笨笨（宇树 AS2） | 机器人数量 | 实见 2 台，登记 3 台，少 1 台 |
| 09:30:20 | 笨笨（宇树 AS2） | 会议室人员和照明 | 未见人，开灯，门开 |

上表数据为示意。脚本使用实际运行时间，输出到单独的 `reports/examples/demo_*/`。重复运行会新建示例目录。查看完整仿真请运行 `bash follow.sh --simulate`，打开终端给出的 `routes.html`。
