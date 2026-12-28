# EmbodiOpt 文档索引

| 想做的事 | 阅读顺序 |
| --- | --- |
| 第一次使用 | [系统依赖与安装](setup.md) → [运行示例](../examples/README.md) → [设备边界](../SECURITY.md) |
| 理解 Agent 调用 | [代码调用关系](architecture.md) → [自然语言指令与权限](agent.md) |
| 接入 MCP 客户端、查询任务和复核历史实验 | [Harness 与 MCP](harness.md) |
| 回放受阻场景、验证绕行技能、发布与回退 | [场景回放](harness.md#历史场景回放与二次反思) · [技能更新](harness.md#自动更新绕行技能) · [版本管理](harness.md#发布已评审的指定版本) |
| 跟随指定人员 | [跟随指南](following.md) → [控制参数与实验记录](operation.md) |
| 实验室巡检 | [建图与回环](mapping99.md) → [区域配置、站点访问和报告](inspection.md) |
| 返程时无法转身 | [检查候选退距和中断原因](recovery.md) → [离线示例](../examples/return_recovery.py) |
| 排查障碍与地图 | [场地地图及墙角诊断](map70.md) → [控制与回放](operation.md) |
| 参与维护 | [贡献说明](../CONTRIBUTING.md) → [第三方来源](sources.md) |

旧实验笔记中保留的目录名和采集编号用于解释当时的实验。请将命令里的输入路径换成本地真实路径。直接调用 Python 内部模块时，应在根目录设置 `PYTHONPATH=src:core:.`。通过 `follow.sh` 执行会自动处理。
