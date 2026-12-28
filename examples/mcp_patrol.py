"""Offline MCP client example. Optionally enqueue a request, never start a robot."""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


async def demo(args):
    env = {k: os.environ[k] for k in ("AS2_PYTHON", "AS2_HARNESS_DB") if k in os.environ}
    env["AS2_MCP_PYTHON"] = sys.executable
    command = [str(ROOT / "follow.sh"), "--mcp"]
    if args.lab_atlas:
        command.extend(["--lab-atlas", str(args.lab_atlas.resolve())])
    server = StdioServerParameters(command="bash", args=command, env=env)
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        await client.initialize()
        calls = [("get_semantic_map", {})]
        order = dict(zones=args.zones, home=args.home)
        if args.start:
            order["start"] = args.start
        if args.zones:
            calls.append(("preview_patrol", order))
        if args.submit:
            calls.append(("inspect_lab", dict(order, request_id=args.submit)))
        for name, parameters in calls:
            result = await client.call_tool(name, parameters)
            if result.isError:
                print(name, result.content[0].text, file=sys.stderr)
                return 1
            print(name, json.dumps(result.structuredContent, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="通过本机 MCP 读取区域目录或预演巡检")
    parser.add_argument("--lab-atlas", type=Path)
    parser.add_argument("--start", help="假设的起点，例如 HOME")
    parser.add_argument("--home", action="store_true", help="末站后返回固定点")
    parser.add_argument("--submit", metavar="REQUEST_ID", help="预演成功后提交待领取任务，不授权运动")
    parser.add_argument("zones", nargs="*")
    options = parser.parse_args()
    if (options.submit or options.start or options.home) and not options.zones:
        parser.error("请指定巡检区域")
    sys.exit(asyncio.run(demo(options)))
