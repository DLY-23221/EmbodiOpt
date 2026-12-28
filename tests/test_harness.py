"""Run orchestration and evaluation offline, without DDS or weights."""
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from as2_agent.agent import harness
from as2_agent.agent.runner import Agent, parse_args


class HarnessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = harness.Harness(self.root / "tasks.sqlite3")
        self.order = dict(tool="inspect_lab", zones=["EXT-B", "CART"], home=True, start="HOME")

    def test_retry_does_not_create_another_movement(self):
        task = self.store.submit(self.order, "request1")
        self.assertEqual(task["state"], "PENDING")
        self.assertEqual(task["task_id"], self.store.submit(self.order, "request1")["task_id"])
        with self.assertRaises(ValueError):
            self.store.submit(dict(tool="return_home"), "request1")
        self.assertEqual(len(self.store.recent()), 1)

    def test_request_never_contains_its_own_authority_or_arbitrary_parameters(self):
        for bad in (dict(self.order, allow_motion=True), dict(self.order, home=1),
                    dict(self.order, zones=[]), dict(self.order, zones=["ROBOT", "ROBOT"]),
                    dict(self.order, zones=["EXT-D"]), dict(tool="return_home", x=3),
                    dict(tool="follow_person", target="执行脚本"), dict(tool="move", speed=1),
                    dict(tool="find_object", target="--live"), dict(tool="take_photo", path="/tmp/test")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.store.submit(bad)
        self.assertEqual(self.store.recent(), [])

    def test_cancel_is_durable_and_races_cannot_double_claim(self):
        key = self.store.submit(self.order)["task_id"]
        self.assertEqual(self.store.cancel(key)["state"], "CANCELLED")
        with self.assertRaises(ValueError):
            self.store.run(key, "offline", lambda _: self.fail("cancelled task executed"))
        key = self.store.submit(self.order)["task_id"]

        def run_once(_):
            try:
                self.store.run(key, "offline", lambda _: dict(status="done", steps=[
                    dict(action=self.order, result=dict(planned=["EXT-B-C", "CART-C", "HOME"], metres=3.2))
                ]))
                return True
            except ValueError:
                return False

        with ThreadPoolExecutor(2) as workers:
            self.assertEqual(sum(workers.map(run_once, range(2))), 1)
        saved = self.store.get(key)
        self.assertEqual(saved["state"], "PLANNED")
        self.assertEqual(saved["steps"][0]["metres"], 3.2)
        with self.assertRaises(ValueError):
            self.store.cancel(key)

    def test_running_cannot_be_claimed_stopped_and_failure_does_not_requeue(self):
        key = self.store.submit(dict(tool="return_home"))["task_id"]

        def interrupted(_):
            self.assertEqual(self.store.get(key)["state"], "RUNNING")
            with self.assertRaises(ValueError):
                self.store.cancel(key)
            raise RuntimeError("sensitive path")

        with self.assertRaises(RuntimeError):
            self.store.run(key, "live", interrupted)
        row = self.store.get(key)
        self.assertEqual(row["state"], "FAILED")
        self.assertNotIn("sensitive", str(row))
        with self.assertRaises(ValueError):
            self.store.run(key, "live", interrupted)

    def test_summary_distinguishes_inspection_from_recording_and_return(self):
        def assess(item, **extra):
            result = dict(status="COMPLETE", items={"MEETING": item}, **extra)
            step = dict(action=dict(tool="inspect_lab", zones=["MEETING"]), result=result)
            return harness.evaluate(dict(status="done", steps=[step]), "live")
        status, steps = assess(dict(status="UNKNOWN", door="UNKNOWN", light="ON"), pending=1)
        self.assertEqual(status, "REVIEW")
        self.assertEqual(steps[0]["items"]["MEETING"]["light"], "ON")
        self.assertEqual(assess(dict(status="OK", door="OPEN"), return_home="TURN_BLOCKED")[0], "PARTIAL")
        self.assertEqual(assess(dict(status="OK", door="OPEN"), return_home="RETURNED")[0], "COMPLETE")

    def test_audit_uses_room_evidence_not_just_observed(self):
        for name, state, view, samples in [
                ("one", "BLOCKED", "MEETING-C", 3), ("two", "OPEN", "MEETING-R", 9),
                ("three", "OPEN", "MEETING-C", 3)]:
            path = self.root / ("AS2_R6_63_mission_" + name) / "report"
            path.mkdir(parents=True)
            m = dict(kind="station", station="MEETING-C", operation="visit", outcome="OBSERVED",
                     samples=samples, room85=dict(state=state, view=view))
            (path / "summary.json").write_text(json.dumps(dict(mission78=m, preview=False)))
        audit = harness.audit(self.root)
        self.assertEqual(audit["meeting"], {"BLOCKED": 1, "INDOOR_SAMPLES": 1, "INCOMPLETE": 1})
        self.assertEqual(audit["visits"], 3)

    def test_missing_local_mode_leaves_task_pending(self):
        key = self.store.submit(self.order)["task_id"]
        agent = Agent(None, self.root / "report", "as2")
        with self.assertRaises(ValueError):
            agent.run_task(self.store, key)
        self.assertEqual(self.store.get(key)["state"], "PENDING")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(["--task-id", key, "检查机器人"])

    def test_changed_atlas_or_home_does_not_consume_request(self):
        agent = Agent(None, self.root / "report")
        agent.lab_atlas = self.root
        semantic = self.root / "semantic.json"
        marker = self.root / "home99.json"
        semantic.write_text('{"revision":"first"}')
        marker.write_text('{"pose":[0,0,0]}')
        task = self.store.submit(self.order, atlas=self.root)
        for path in (semantic, marker):
            original = path.read_bytes()
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "地图|返回点"):
                agent.run_task(self.store, task["task_id"])
            self.assertEqual(self.store.get(task["task_id"])["state"], "PENDING")
            path.write_bytes(original)

    def test_pending_inspection_exposes_only_current_zone_during_execution(self):
        task = self.store.submit(self.order)
        key = task["task_id"]

        def running(_):
            harness.progress("EXT-B")
            view = self.store.get(key)
            self.assertEqual(view["state"], "RUNNING")
            self.assertEqual(view["current"], "EXT-B")
            return dict(status="stopped", steps=[])

        self.store.run(key, "preview", running)
        self.assertIsNone(self.store.get(key)["current"])

    def test_active_grant_rejects_non_interactive_task_before_claim(self):
        from unittest.mock import patch
        agent = Agent(None, self.root / "report", "as2", allow_motion=True)
        key = self.store.submit(dict(tool="take_photo"))["task_id"]
        with patch("sys.stdin.isatty", return_value=False), self.assertRaises(ValueError):
            agent.run_task(self.store, key)
        self.assertEqual(self.store.get(key)["state"], "PENDING")

    def test_readonly_replay_or_mismatch_is_not_recorded_as_physical_success(self):
        step = dict(action=dict(tool="inspect_lab"), result=dict(status="COMPLETE", items={
            "CART": dict(status="MISMATCH", count=1, image="/private/photo")
        }))
        record = dict(status="done", steps=[step])
        self.assertEqual(harness.evaluate(record, "replay")[0], "REPLAYED")
        self.assertEqual(harness.evaluate(record, "preview")[0], "PREVIEWED")
        state, steps = harness.evaluate(record, "live")
        self.assertEqual(state, "COMPLETE")
        self.assertEqual(steps[0]["items"]["CART"], {"status": "MISMATCH", "count": 1})

    def test_no_implicit_camera_or_motion_grant(self):
        agent = Agent(None, self.root / "report", "as2")
        for order in (dict(tool="take_photo"), dict(tool="follow_person", target="穿蓝色上衣的人"),
                      dict(tool="find_object", target="椅子"), dict(tool="return_home")):
            key = self.store.submit(order)["task_id"]
            with self.assertRaises(ValueError):
                agent.run_task(self.store, key)
            self.assertEqual(self.store.get(key)["state"], "PENDING")

    def test_planning_does_not_connect_to_camera_or_assume_a_real_start(self):
        from as2_agent.agent.harness import route_preview
        with self.assertRaises(ValueError):
            route_preview(None, ["CART"], False)

    def test_structured_inspection_uses_existing_offline_planner_in_order(self):
        from unittest.mock import patch
        agent = Agent(None, self.root / "report")
        agent.lab_atlas = self.root
        agent.lab_replay = False
        key = self.store.submit(self.order)["task_id"]
        # Only replace the private map loader. Exercise real station lookup, route
        # export, HTML reporting and the mode boundary without hardware or Qwen.
        from types import SimpleNamespace
        from as2_agent.inspection import patrol99
        snap = SimpleNamespace(revision="r", data={"zones":{"MEETING":{"polygon":[]}}, "stations": {"EXT-B-C": [1, 1, 0], "CART-C": [1, 1, 0]}})
        with patch.object(patrol99, "verified", return_value=(snap, None, None, None, {})), \
                patch.object(patrol99, "read_home", return_value={"pose": [1, 1, 0]}):
            result = agent.run_task(self.store, key)
        self.assertEqual(result["steps"][0]["result"]["planned"], ["EXT-B-C", "CART-C", "HOME"])
        route = json.loads((agent.out / "route001.json").read_text())
        self.assertEqual(route["start"], [1, 1, 0])
        self.assertEqual(len(route["paths"]), 3)
        self.assertEqual(self.store.get(key)["steps"][0]["status"], "PLANNED")
        self.assertTrue((agent.out / "index.html").exists())
        self.assertEqual(self.store.get(key)["state"], "PLANNED")
        self.assertNotIn(str(self.root), str(self.store.get(key)))

    def test_regular_agent_turn_uses_same_evaluation_without_leaking_paths(self):
        class Planner:
            def reply(self, *args, **kwargs):
                return '{"tool":"done","answer":"你好"}'
        agent = Agent(Planner(), self.root / "report")
        agent.harness = self.store
        result = agent.ask("你好")
        row, = self.store.recent()
        self.assertEqual(result["status"], "done")
        self.assertEqual(row["state"], "ANSWERED")
        self.assertNotIn("你好", str(row))


if __name__ == "__main__":
    unittest.main()
