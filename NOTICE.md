# 来源与授权范围

仓库由 AS2 人体跟随、实验室巡检和本地 Agent 项目整理而来。项目自身的公开授权方式由维护者决定，此处未替维护者指定开源许可证。

| 组件 | 对应资料 |
| --- | --- |
| Unitree SDK2 Python 和机身几何 | [SDK 许可](sdk/vendor/LICENSE-Unitree.txt) · [几何参数许可](core/UNITREE_LICENSE.txt) |
| CycloneDDS | [随附许可](sdk/vendor/LICENSE-CycloneDDS.txt) |
| YOLO 和 ReID | [模型来源](docs/sources.md) · [Ultralytics](docs/Ultralytics-AGPL-3.0.txt) · [Apache 2.0](docs/Apache-2.0.txt) |
| Qwen3.5-4B | [模型来源与下载脚本](scripts/qwen35.py) · [文件摘要](scripts/qwen35.sha256) |
| MCP Python SDK | [上游仓库](https://github.com/modelcontextprotocol/python-sdk) · [依赖版本](scripts/requirements-mcp.txt) |
| LightGlue | [安装脚本与摘要](scripts/setup_lightglue96.sh) |
| GLIM 及配套库 | [锁定的依赖清单](scripts/glim99.lock.json) · [构建脚本](scripts/setup_glim99.py) |

仓库保留 SDK 许可。[安装脚本](scripts/fetch_assets.py)从[原项目的固定版本](https://github.com/DLY-23221/as2-person-follow/tree/312a634da393eb4aaadcec222da5f6b13ecd645e/sdk/vendor)获取两个通信依赖和数值回归参考文件，并逐一校验 SHA-256。模型权重、GLIM 安装缓存、实验室地图及现场拍摄内容另行管理。发布前请核对第三方组件的使用与分发条件。
