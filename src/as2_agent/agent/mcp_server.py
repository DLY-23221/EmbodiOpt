"""Local stdio MCP bridge. No motion mode, shell, camera access or model imports."""
import argparse
import asyncio
import json
from pathlib import Path

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from as2_agent import ROOT
from as2_agent.agent.harness import REQUESTS, Harness, catalog
from as2_agent.agent.memory import ZONES as MEMORY_ZONES, Memory
from as2_agent.inspection.assets85 import ZONE_NAMES, patrol_atlas

ZONES = dict(type="array", items={"type": "string", "enum": list(ZONE_NAMES)}, minItems=1,
             maxItems=len(ZONE_NAMES), uniqueItems=True)
TARGET = dict(type="string", minLength=1, maxLength=100)
HOME = dict(type="boolean", default=False, description="用户明确要求检查后返程时才设为 true。")
TASK_ID = dict(type="string", pattern="^[a-f0-9]{32}$")
START = {"type": "string", "enum": [*ZONE_NAMES, "HOME"], "description": "仅用于离线规划的假设起点。"}


def tool(name, description, required=(), **properties):
    if name in REQUESTS:
        properties["request_id"] = dict(type="string", pattern="^[a-zA-Z0-9._-]{1,80}$",
                                        description="同一请求重试必须沿用同一编号。")
        description += " 只提交给本机操作员，PENDING 表示未执行。"
    schema = dict(type="object", properties=properties, required=list(required), additionalProperties=False)
    return types.Tool(name=name, description=description, inputSchema=schema)


TOOLS = [
    tool("get_experience", "同版站位的历史实机访问统计，不表示当前路况或现场状态。",
         ["zone"], zone={"type": "string", "enum": list(MEMORY_ZONES)}),
    tool("get_semantic_map", "查看巡检图版本、已标注区域与返程点配置。无地图时仅返回区域目录。"),
    tool("preview_patrol", "按指定顺序离线规划。省略起点时只计算首站以后的路线。不会定位或执行。",
         ["zones"], zones=ZONES, home=HOME, start=START),
    tool("inspect_lab", "按顺序检查设备或会议室。三具灭火器分别为 EXT-A、EXT-B、EXT-C。",
         ["zones"], zones=ZONES, home=HOME, start=START,
         room_check={"type": "string", "enum": ["both", "people", "light"], "default": "both"}),
    tool("return_home", "请求返回已标注的固定返回区。"),
    tool("find_object", "请求主动找物，用户要求接近时才指定 approach。", ["target"],
         target=TARGET, approach=dict(type="boolean", default=False)),
    tool("follow_person", "请求跟随一位同意被跟随、以衣着描述的目标，本机另需确认。", ["target"], target=TARGET),
    tool("take_photo", "请求原地拍照，照片只保存在本机。"),
    tool("get_task_status", "按任务号获取状态和简要检查结果，不返回照片、地图坐标或路径。",
         ["task_id"], task_id=TASK_ID),
    tool("cancel_task", "仅撤销待领取任务。运行中请在本机停止，此工具不能急停。",
         ["task_id"], task_id=TASK_ID),
]


async def map_query(atlas, name, arguments):
    """Reuse the navigation environment. Keep its logs off the protocol channel."""
    if atlas is None:
        if name == "get_semantic_map":
            return catalog(None)
        raise ValueError("本机未指定巡检图，无法规划。")
    args = ["map"] if name == "get_semantic_map" else ["plan", *arguments["zones"]]
    if arguments.get("home"):
        args.append("--home")
    if "start" in arguments:
        args.extend(["--start", arguments["start"]])
    proc = await asyncio.create_subprocess_exec(
        "bash", "follow.sh", "--harness", *args, "--lab-atlas", str(atlas.resolve()),
        cwd=ROOT, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=60)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode:
        raise ValueError("地图复核或规划失败，请在本机使用 --harness map 或 plan 检查底图和环境。")
    return json.loads(stdout)


async def serve(atlas):
    store = Harness()
    server = Server("as2-agent")

    @server.list_tools()
    async def tools():
        return TOOLS

    @server.call_tool()
    async def call(name: str, arguments: dict):
        if name in REQUESTS:
            request_id = arguments.pop("request_id", None)
            return store.submit(dict(tool=name, **arguments), request_id, atlas=atlas)
        if name in ("get_semantic_map", "preview_patrol"):
            return await map_query(atlas, name, arguments)
        if name == "get_experience":
            try:
                return Memory(store.path).recall(atlas, arguments["zone"])
            except (OSError, KeyError, ValueError):
                raise ValueError("请核对本机巡检图、站位或返回点配置。") from None
        if name == "get_task_status":
            return store.get(arguments["task_id"])
        if name == "cancel_task":
            return store.cancel(arguments["task_id"])
        raise ValueError("未知工具")

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="本机 AS2 MCP 服务，仅 stdio，任务由本机执行")
    parser.add_argument("--lab-atlas", type=Path, help="仅用于只读地图查询和路线预演")
    opts = parser.parse_args()
    asyncio.run(serve(patrol_atlas(ROOT, opts.lab_atlas)))
