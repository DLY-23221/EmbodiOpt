"""Real MCP client/server protocol tests. Run with .venv-mcp/bin/python."""
import json
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def session(db, atlas=None):
    args = [str(ROOT / "follow.sh"), "--mcp"]
    if atlas:
        args += ["--lab-atlas", str(atlas)]
    params = StdioServerParameters(
        command="bash", args=args,
        env={"AS2_MCP_PYTHON": sys.executable, "AS2_HARNESS_DB": str(db)},
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        yield client


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_station_history_is_scoped_and_never_starts_a_review(self):
        sys.path.insert(0, str(ROOT / "src"))
        from as2_agent.agent.memory import Memory, fingerprint
        import sqlite3
        from contextlib import closing
        with tempfile.TemporaryDirectory() as folder:
            atlas = Path(folder)
            db = atlas / "requests.sqlite3"
            data = dict(revision="a"*64, stations={"CART-C": [2., 1., 0.]})
            (atlas/"semantic.json").write_text(json.dumps(data))
            memory = Memory(db)
            mission = dict(operation="visit", kind="station", outcome="LOCALIZATION_LOST",
                           station="CART-C", revision=data["revision"])
            with closing(sqlite3.connect(db)) as conn, conn:
                memory.save(conn, "b"*32, dict(preview=False, mission78=mission), fingerprint(data))
            async with session(db, atlas) as client:
                result = await client.call_tool("get_experience", {"zone": "CART"})
                self.assertEqual(result.structuredContent["outcomes"], {"LOCALIZATION_LOST": 1})
                self.assertNotIn(str(atlas), str(result))
                self.assertNotIn("review", {t.name for t in (await client.list_tools()).tools})
                self.assertTrue((await client.call_tool("get_experience", {"zone":"CART","cloud":True})).isError)

    async def test_validated_requests_survive_restart_and_cancel_without_device(self):
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "requests.sqlite3"
            async with session(db) as client:
                names = {t.name for t in (await client.list_tools()).tools}
                self.assertFalse({"move", "shell", "execute_task", "allow_motion"} & names)
                req = dict(zones=["EXT-C", "EXT-A"], start="HOME", request_id="abc")
                created = await client.call_tool("inspect_lab", req)
                self.assertFalse(created.isError, created.content)
                task = created.structuredContent
                self.assertEqual(task["state"], "PENDING")
                self.assertIs(task["request"]["home"], False)
                self.assertEqual(task["request"]["zones"], ["EXT-C", "EXT-A"])
                self.assertEqual(task["request"]["start"], "HOME")
                self.assertTrue(db.is_file())
            async with session(db) as client:
                same = await client.call_tool("inspect_lab", req)
                self.assertEqual(same.structuredContent["task_id"], task["task_id"])
                other = await client.call_tool("inspect_lab", dict(req, home=True))
                self.assertTrue(other.isError)
                args = dict(task_id=task["task_id"])
                self.assertFalse((await client.call_tool("cancel_task", args)).isError)
                current = await client.call_tool("get_task_status", args)
                self.assertEqual(current.structuredContent["state"], "CANCELLED")

    async def test_no_implicit_permissions_no_arbitrary_files(self):
        with tempfile.TemporaryDirectory() as folder:
            async with session(Path(folder) / "requests.sqlite3") as client:
                info = await client.call_tool("get_semantic_map", {})
                self.assertEqual(len(info.structuredContent["zones"]), 6)
                self.assertNotIn(str(ROOT), str(info))
                for name, args in [
                    ("return_home", {"allow_motion": True}), ("take_photo", {"path": "/tmp/p.jpg"}),
                    ("inspect_lab", {"zones": ["CART", "CART"]}), ("inspect_lab", {"zones": ["HOME"]}),
                    ("inspect_lab", {"zones": ["ROBOT"], "home": "false"}),
                    ("find_object", {"target": "--live"}), ("follow_person", {"target": "任意人"}),
                    ("get_semantic_map", {"atlas": "/tmp"}), ("move", {"x": 0.1}),
                    ("get_experience", {"zone": "HOME", "cloud": True}),
                ]:
                    with self.subTest(name=name):
                        self.assertTrue((await client.call_tool(name, args)).isError)
                for name, args in [
                    ("return_home", {}), ("take_photo", {}),
                    ("find_object", {"target": "椅子", "approach": True}),
                    ("follow_person", {"target": "穿蓝色上衣的人"}),
                ]:
                    task = await client.call_tool(name, args)
                    self.assertEqual(task.structuredContent["state"], "PENDING")


if __name__ == "__main__":
    unittest.main()
