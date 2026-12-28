"""Offline checks for explicit, supervised AS2 follow requests."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "core"), str(ROOT)]

from as2_agent.skills.follow_skill85 import PersonConfirmation, run_follow, validate_follow


TARGET = "穿蓝色上衣的人"
COMMAND = "笨笨，请跟随" + TARGET + "。"


class Invocation(unittest.TestCase):
    def setUp(self):
        self.agent = SimpleNamespace(video=Mock(source="as2", capture=object()), model=Mock(),
                                     allow_motion=False, allow_preview=False, motion_preview=False,
                                     interface="eth1", domain=7)
        self.start_patch(patch("builtins.print"))
        self.run = self.start_patch(patch("subprocess.run", return_value=SimpleNamespace(returncode=0)))
        self.prompt = self.start_patch(patch("builtins.input", return_value="确认跟随" + TARGET))
        self.tty = self.start_patch(patch.object(sys.stdin, "isatty", return_value=True))
        self.start_patch(patch.dict(os.environ, DISPLAY=":0", DASHSCOPE_API_KEY="unused",
                                          AS2_PYTHON="/unexpected"))

    def start_patch(self, context):
        self.addCleanup(context.stop)
        return context.start()

    def test_exact_single_tool_and_description(self):
        for target in (TARGET, "戴眼镜的人", "穿白衣服背黑色双肩包的人", "穿红色短袖上衣的人", "穿黑色T恤、灰色长裤的人"):
            action = dict(tool="follow_described_person", target=target)
            self.assertEqual(validate_follow("请跟着那位" + target, action), target)
        valid = dict(tool="follow_described_person", target=TARGET)
        for bad in (None, {}, dict(valid, tool="active_patrol"), dict(valid, tool="follow_preview"),
                    dict(valid, confirmed=True), dict(valid, target=4), dict(valid, target="穿红色上衣的人"),
                    dict(valid, target="--live"), dict(valid, target="蓝色上衣")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_follow(COMMAND, bad)

    def test_described_person_routes_to_existing_follow_without_suspicion_label(self):
        command="跟随穿蓝色上衣的可疑人员"
        for description in ("穿蓝色上衣的可疑人员",TARGET):
            selected=validate_follow(command,dict(tool="follow_described_person",target=description))
            self.assertEqual(selected,TARGET)
        self.agent.allow_preview=True
        run_follow(self.agent,command,selected)
        self.assertEqual(self.run.call_args.args[0][-1],TARGET)
        with self.assertRaises(ValueError):
            validate_follow("跟随可疑人员",dict(tool="follow_described_person",target=TARGET))

    def test_unsupported_requests_cannot_launch_even_with_motion_grant(self):
        self.agent.allow_motion = True
        for command in ("巡检发现有人就跟随", "检查实验室再跟随", "如果看到就跟随", "刚才跟随", "不 要 跟 随",
                        "取消跟随", "能否跟随", "帮我找", "解释如何跟随", "预演后跟随", "检查会议室"):
            with self.subTest(command=command), self.assertRaises(ValueError):
                run_follow(self.agent, command + TARGET, TARGET)
        for target in ("", "人", "所有人", "张三", "红色背包", "蓝色上衣", "可疑的人", "穿蓝色上衣的可疑人员", "穿蓝色上衣的张三",
                       "穿蓝色上衣的人并拍照", TARGET + "吗", TARGET + "然后巡检", TARGET + "去室外",
                       TARGET + " --auto-search", TARGET + "\n", TARGET + "<|", TARGET + "或戴帽子的人"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                run_follow(self.agent, "跟随" + target, target)
        self.prompt.assert_not_called()
        self.run.assert_not_called()

    def test_grants_source_and_terminal(self):
        for changes in ({}, dict(motion_preview=True, allow_motion=True),
                        dict(allow_motion=True, inspection_active=True),
                        dict(allow_motion=True, video=Mock(capture=None, source="latest")),
                        dict(allow_motion=True, interface="--live"), dict(allow_motion=True, domain=233)):
            agent = SimpleNamespace(**(vars(self.agent) | changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                run_follow(agent, COMMAND, TARGET)
        self.agent.allow_motion = True
        with self.assertRaises(ValueError):
            run_follow(self.agent, "只读预演跟随" + TARGET, TARGET)
        self.tty.return_value = False
        with self.assertRaises(ValueError):
            run_follow(self.agent, COMMAND, TARGET)
        self.prompt.assert_not_called()
        self.run.assert_not_called()

    def test_preview_is_read_only_including_mixed_grants(self):
        for flags, command in ((dict(allow_preview=True), COMMAND), (dict(motion_preview=True), COMMAND),
                               (dict(allow_preview=True, allow_motion=True), "只读预演跟随" + TARGET),
                               (dict(allow_preview=True, allow_motion=True), "跟随" + TARGET + "，只预演")):
            agent = SimpleNamespace(**(vars(self.agent) | flags))
            record = run_follow(agent, command, TARGET)
            self.assertEqual(record["status"], "done")
            self.assertTrue(record["steps"][0]["result"]["preview"])
            argv = self.run.call_args.args[0]
            self.assertEqual(argv[:4], ["bash", "follow.sh", "--preview", "--local-qwen"])
            self.assertNotIn("--live", argv)
            self.assertNotIn("--auto-follow", argv)
        self.prompt.assert_not_called()

    def test_cancel_before_launch(self):
        self.agent.allow_motion = True
        self.prompt.side_effect = ["", "是", "确认跟随穿红衣的人", EOFError(), KeyboardInterrupt()]
        for _ in range(5):
            record = run_follow(self.agent, COMMAND, TARGET)
            self.assertEqual(record["status"], "stopped")
            self.assertEqual(record["steps"], [])
        self.run.assert_not_called()

    def test_live_one_local_child_and_no_extra_movement(self):
        self.agent.allow_motion = True
        record = run_follow(self.agent, COMMAND, TARGET)
        self.assertEqual(record["command"], COMMAND)
        self.assertEqual(record["source"], "as2")
        self.assertFalse(record["steps"][0]["result"]["preview"])
        self.assertEqual(record["steps"][0]["action"], dict(tool="follow_described_person", target=TARGET))
        self.assertIn("监护", self.prompt.call_args.args[0])
        self.assertIn(TARGET, self.prompt.call_args.args[0])
        self.agent.video.close.assert_called_once()
        self.assertIsNone(self.agent.video.model)
        self.agent.model.unload.assert_called_once()
        self.run.assert_called_once()
        argv = self.run.call_args.args[0]
        self.assertEqual(argv[:4], ["bash", "follow.sh", "--live", "--auto-follow"])
        for flag in ("--local-qwen", "--confirm-person", "--no-qwen-recover"):
            self.assertIn(flag, argv)
        for flag in ("--auto-search", "--allow-reverse", "--search-step", "--mission", "--record-media"):
            self.assertNotIn(flag, argv)
        for flag, value in (("--command", TARGET), ("--interface", "eth1"), ("--domain", "7"),
                            ("--max-forward", "0.30"), ("--map-name", "lab"), ("--seconds", "120")):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        options = self.run.call_args.kwargs
        self.assertEqual(options["cwd"], ROOT)
        self.assertFalse(options.get("shell"))
        self.assertNotIn("stdin", options)
        self.assertNotIn("timeout", options)
        self.assertNotIn("DASHSCOPE_API_KEY", options["env"])
        self.assertEqual(options["env"]["AS2_PYTHON"], str(ROOT / ".venv-agent/bin/python"))

    def test_failure_does_not_retry_or_claim_stop(self):
        self.agent.allow_motion = True
        self.run.return_value.returncode = 2
        record = run_follow(self.agent, COMMAND, TARGET)
        self.run.assert_called_once()
        self.assertEqual(record["status"], "stopped")
        self.assertIn("确认停稳", record["answer"])
        self.assertIn("error", record["steps"][0]["result"])


class Confirmation(unittest.TestCase):
    def setUp(self):
        self.gate = PersonConfirmation()
        self.row = dict(state="TRACK", identity_check="DISTINCT", target_id=4, task=1, seq=8)
        self.plan = dict(track=4, task=1, seq=8)
        self.seen = dict(self.plan, t=10.)

    def test_window_f_supplies_the_operator_frame_without_opening_a_display(self):
        from ui6 import Window

        window = Window.__new__(Window)
        window.mode = "follow"
        window.handle = lambda op, seen: self.gate.confirm(seen, self.seen, 10.1) if op == "start" else None
        window.seen, window.last_key = self.seen, {}
        window.allowed = {"stop", "quit"}
        self.assertFalse(self.gate.allow(self.row, self.plan))
        self.assertTrue(self.gate.waiting)
        window.allowed.add("start")
        with patch("ui6.time.monotonic", return_value=10.1):
            window.key(ord("F"))
        self.assertFalse(self.gate.waiting)
        self.assertTrue(self.gate.allow(dict(self.row, seq=9), dict(self.plan, seq=9)))

    def test_reselection_cannot_reuse_consent(self):
        self.assertFalse(self.gate.allow(self.row, self.plan))
        self.assertTrue(self.gate.confirm(self.seen, self.seen, 10.1))
        other = dict(self.row, target_id=7, seq=9)
        self.assertFalse(self.gate.allow(other, dict(self.plan, track=7, seq=9)))
        self.assertTrue(self.gate.cancelled)
        self.assertFalse(self.gate.waiting)

    def test_confirm_only_the_current_visible_candidate(self):
        self.assertFalse(self.gate.allow(self.row, self.plan))
        for seen in (None, dict(self.seen, seq=7), dict(self.seen, track=2), dict(self.seen, task=2)):
            self.assertFalse(self.gate.confirm(seen, self.seen, 10.1))
        self.assertFalse(self.gate.confirm(self.seen, self.seen, 11.))
        self.assertFalse(self.gate.allow(self.row, self.plan))
        self.assertTrue(self.gate.confirm(self.seen, self.seen, 10.1))
        self.assertTrue(self.gate.allow(dict(self.row, seq=9), dict(self.plan, seq=9)))

    def test_lost_uncertain_or_changed_target_requires_a_new_session(self):
        for change in (dict(state="LOST"), dict(identity_check="REVIEW"), dict(target_id=5), dict(task=2)):
            gate = PersonConfirmation()
            self.assertFalse(gate.allow(self.row, self.plan))
            self.assertTrue(gate.confirm(self.seen, self.seen, 10.1))
            self.assertFalse(gate.allow(dict(self.row, **change), self.plan))
            self.assertTrue(gate.cancelled)
            self.assertFalse(gate.allow(self.row, self.plan))
            self.assertFalse(gate.confirm(self.seen, self.seen, 10.1))


if __name__ == "__main__":
    unittest.main()
