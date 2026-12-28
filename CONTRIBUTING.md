# 参与开发

先读[项目结构](docs/architecture.md)。与实机有关的改动请说明对默认权限、位姿、单位、运动限制和失败处理的影响。

## 本地验证

```bash
bash follow.sh --check
bash follow.sh --sdk-check
bash follow.sh --simulate
```

只改某一处时可先运行相关套件。

```bash
export PYTHONPATH=src:core:.
.venv/bin/python tests/tests_agent77.py
.venv/bin/python tests/tests_meeting85.py
.venv/bin/python tests/tests_follow_skill85.py
.venv/bin/python tests/test_patrol99.py
```

- 新增 Agent 工具时，明确参数和只读行为，覆盖授权、取消、失败和无数据情况。通用工具在 `agent/tools.py` 中注册，实验室与描述跟随检查分别位于 `inspection/lab85.py` 和 `skills/follow_skill85.py`。
- 修改导航时，补充可通行和受阻两种场景。在 [examples](examples/README.md) 中用合成输入复现，避免在公共测试里引用私有扫描。
- 保持传感器数据、SDK 和报告进程之间的协议兼容。底层模块名保留历史编号，新增代码可按职责取名。
- 本地可选的原始椅子点云与 OctoMap 库缺失时，对应测试会显示跳过。请在变更说明中区分离线测试、实机验证及未验证范围。

## 发布前

检查 [SECURITY.md](SECURITY.md) 和 [NOTICE.md](NOTICE.md)，只提交源代码、说明文档、依赖清单与必要的测试数据。以新克隆的目录复跑离线验证。不要把个人环境、原仓库历史、默认实验室底图或拍摄素材加入提交。
