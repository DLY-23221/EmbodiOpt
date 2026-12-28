# EmbodiOpt · 人员跟随

普通跟随使用 YOLO11s-seg、BoT-SORT 和 ReID。需要按衣服描述跟随时，还可从 Agent 发起独立跟随任务。两条入口都由现有控制程序下发运动请求，授权方式和默认上限各自独立。

## 从 Agent 调用

在已配置本机 Qwen 的环境运行只读预演。

```bash
bash follow.sh --agent --motion-preview '跟随穿蓝色上衣的人'
```

需要运动时请先阅读下方实机准备和[现场注意事项](../SECURITY.md)。按描述跟随需明确授权，并在终端和窗口中核对所选人员。该入口使用本机选人，当前上限 0.30 m/s，单次最多 120 秒。巡检时发现有人不会自动开始跟随。

## 离线回放

```bash
bash follow.sh --simulate
bash follow.sh --replay "/path/to/mission_report.zip"
```

## 连接设备前

- 核对有线网卡、DDS 域和相机标定。默认网卡为 `enp129s0`，域为 `0`，可用 `--interface`、`--domain` 指定。配置中的 `calibration.verified` 仍为 `false`，换设备或改变安装位置后需重新核对。
- 文字选人使用 Qwen。程序从环境变量 `DASHSCOPE_API_KEY` 读取密钥，也可在终端按提示隐式输入。不要把密钥写进代码、配置或提交记录。
- 初次文字选人会向云端发送目标描述和编号图像。开启 `--auto-search` 后，本地未确认时还可能提交参考截图和候选人截图。请确认相关人员允许上传，注意 API 费用。`--no-qwen-recover` 只关闭丢失后的云端复核。
- 默认持续更新 `maps/as2_shared/lab/current.npz`。换场地时使用 `--map-name 场地名`。新安装没有底图时，首次取得足够地标后建立底图。定位不可靠时单独保存。操作和诊断见 [场地地图与侧墙复核](map70.md)。
- 当前项目的 `maps/` 和 `runs/` 独立保存。请先退出其他版本的控制程序。

### 先做只读预演

需要已开机并接通网络的机器人。此模式接收设备数据并展示规划结果，不创建运动控制客户端。

```bash
bash follow.sh --preview --corner-review --auto-search --search-step \
  --allow-reverse --rear-trail --leg-filter \
  --front-gap 0.50 --width 720 --imgsz 640 --seconds 45
```

### 实机自动跟随

**下面的命令会使机器人自动起步、转向、移动搜索和倒车，远距直行上限为 0.90 m/s。** 要用上次实验的上限，请显式传入 `--max-forward 0.60`。 设备后方没有雷达，历史地图无法反映刚进入后方的人或物。仅在封闭、平坦、无人穿行的空地验证，由专人监护后方并准备遥控接管。机头间距按目标躯干估计，无法保证脚部净距。不要用人、玻璃、细杆或台阶做急停测试。

```bash
bash follow.sh --live --auto-follow --auto-low \
  --auto-search --search-step --allow-reverse --rear-trail \
  --leg-filter --corner-review --front-gap 0.50 --width 720 --imgsz 640 --max-forward 0.90
```

开始前保持静止约 2 秒。窗口中按 **S** 或 **空格** 停止，**R** 重选，**Q** 退出。实验报告在 `runs/` 中生成，并会尝试另存到 `~/下载/`。

需要录像时，在预演或实机指令末尾追加 `--record-media --shot-every 3`。按 Q 结束后，在本次实验的 `media/` 目录查看第一视角视频、跟随窗口与回放网页的定时截图及 GIF。录像默认保存在本机。公开分享前请确认画面中人员同意。详见[本机录像与定时截图](operation.md#本机录像与定时截图)。

历史参数和调试方法见[跟随操作记录](operation.md)。
