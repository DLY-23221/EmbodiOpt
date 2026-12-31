"""Raw interactive turns and structured station dispatch. No SDK or camera."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from as2_agent.agent import runner
from as2_agent.inspection import lab85 as lab


class DirectInput(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.model = Mock()
        self.agent = runner.Agent(self.model, self.folder, "as2", allow_motion=True)
        self.agent.lab_atlas = self.folder

    def test_terminal_preserves_whitespace(self):
        raw = "  检查  小车和三个灭是否还在原地？！  "
        with patch("sys.argv", ["runner"]), patch("builtins.input", side_effect=[raw, "退出"]), \
             patch.object(runner, "ROOT", self.folder), patch.object(runner.Agent,"ask",
                   return_value={"answer":"test"}) as ask, patch("as2_agent.agent.harness.Harness"), \
             patch.object(runner.local43,"configure"), patch("as2_agent.agent.local_qwen.LocalModel"):
            runner.main()
        ask.assert_called_once_with(raw)

    def test_chinese_terminal_editing_reaches_model_verbatim(self):
        """Exercise a real tty and the CLI. Stop at the first model call."""
        import os
        import pty
        import select
        import subprocess
        import sys
        import time

        script = """
import json, sys
from pathlib import Path
from unittest.mock import patch
from as2_agent.agent import runner
from as2_agent.agent.harness import Harness
from as2_agent.agent.local_qwen import LocalModel

runner.ROOT = Path.cwd()
def capture(self, messages, **kw):
    print('CAPTURED', json.dumps(messages[-1]), flush=True)
    raise SystemExit(0)

with patch.object(runner.local43, 'configure'), patch.object(LocalModel, 'reply', capture), \\
     patch('as2_agent.agent.harness.Harness', lambda: Harness(Path('tasks.db'))):
    runner.main()
"""
        root = Path(runner.__file__).resolve().parents[3]
        env = dict(os.environ, TERM="xterm-256color", INPUTRC=os.devnull, LC_ALL="C.UTF-8",
                   PYTHONPATH=os.pathsep.join(str(root / d) for d in ("src", "core", ".")))
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        with subprocess.Popen([sys.executable, "-c", script], cwd=self.folder, env=env,
                              stdin=slave, stdout=slave, stderr=slave) as child:
            try:
                raw = bytearray()
                end = time.monotonic() + 10
                while b" > " not in raw:
                    self.assertTrue(select.select([master], [], [], max(0., end-time.monotonic()))[0], raw)
                    raw.extend(os.read(master, 4096))
                # Insert the room check before the comma, removing one extra Chinese character.
                keys = "  帮 帮我看看，灯是否还开着，然后返回返回点  "
                keys += "\x01" + "\x1b[C" * keys.index("，") + "会议室里\x7f现在是否有人\r"
                os.write(master, keys.encode())
                child.wait(timeout=10)
                while select.select([master], [], [], 0)[0]:
                    raw.extend(os.read(master, 4096))
            finally:
                if child.poll() is None:
                    child.kill()
        self.assertEqual(child.returncode, 0, raw)
        self.assertIn(b"CAPTURED ", raw)
        message = json.loads(raw.split(b"CAPTURED ")[1].splitlines()[0])
        self.assertEqual(message, dict(role="user",
            content="  帮 帮我看看会议室现在是否有人，灯是否还开着，然后返回返回点  "))

    def test_qwen_template_preserves_outer_whitespace_only_in_user_text(self):
        from as2_agent.agent import local_qwen
        raw = "  帮我看看会议室  现在是否有人，灯是否还开着？！  "
        messages = self.agent._turn_messages(raw, True, True)
        processor = Mock()
        prefix = "<|im_start|>system\n规则<|im_end|>\n<|im_start|>user\n"
        suffix = "<|im_end|>\n<|im_start|>assistant\n"
        for rendered in (raw.strip(), raw):
            processor.apply_chat_template.return_value = prefix + rendered + suffix
            self.assertEqual(local_qwen.chat_prompt(processor, messages), prefix + raw + suffix)
        vision = [dict(role="user",content=[dict(type="image")])]
        processor.apply_chat_template.return_value = "image prompt"
        self.assertEqual(local_qwen.chat_prompt(processor, vision), "image prompt")

    def test_original_reaches_model_and_dispatch_without_local_reparse(self):
        zones=["CART","EXT-A","EXT-B","EXT-C"]
        plan=json.dumps(dict(tool="inspect_lab",zones=zones))
        for raw in ("检查小车数量和三个灭是否还在原地","  盘一下  车区跟那仨红罐，照旧！  "):
            self.model.reply.reset_mock()
            self.model.reply.side_effect=[plan]
            with patch.object(lab,'selected_map',return_value=(self.folder,{})),patch.object(lab,"authorize"), \
                 patch.object(lab,"inspection",return_value=(self.folder,dict(status="COMPLETE",completed=zones,
                    zones={},pending=0,mismatches=0))) as visit:
                r=self.agent.ask(raw)
            self.assertEqual(r["status"],"done",r)
            self.assertEqual(r["command"],raw)
            self.assertEqual(visit.call_args.args[0],zones)
            self.assertTrue(visit.call_args.kwargs['move'])
            self.assertFalse(visit.call_args.kwargs['require_home'])
            self.model.reply.assert_called_once()
            for call in self.model.reply.call_args_list:
                self.assertEqual(call.args[0][-1],dict(role="user",content=raw))
            saved=json.loads((self.folder/f"turn{self.agent.turn:03d}.json").read_text())
            self.assertEqual(saved["command"],raw)

    def test_malformed_or_unsupported_calls_never_reach_motion(self):
        with patch.object(lab,"agent_inspect") as visit,patch.object(lab,"agent_return_home") as home:
            for action in [dict(tool="inspect_lab",zones=z) for z in
                           ([],["HOME"],["CART","CART"],["EXT-D"],[[]])] + [
                    dict(tool="inspect_lab",zones=["CART"],speed=1),
                    dict(tool="inspect_lab",zones=["CART"],ordered="yes"),
                    dict(tool="inspect_lab",zones=["CART"],then="CART"),
                    dict(tool="return_home",pose=[0,0,0])]:
                self.model.reply.side_effect=[json.dumps(action)]
                record=self.agent.ask("检查小车")
                self.assertEqual(record["status"],"stopped")
            visit.assert_not_called()
            home.assert_not_called()

    def test_combined_meeting_checks_use_both(self):
        action=dict(tool="inspect_lab",zones=["MEETING"],room_check=["people","light"],then="return_home")
        self.assertEqual(lab._check_plan(action),(["MEETING"],True,False,False,"both"))

    def test_early_done_replans_exact_turn_and_only_reports_actual_outcome(self):
        raw="  检查机器人区域，并返回返回点  "
        false='{"tool":"done","answer":"已执行机器人区域检查并返回。"}'
        plan='{"tool":"inspect_lab","zones":["ROBOT"],"then":"return_home"}'
        self.agent.history.append("上次检查小车和灭火器")
        for outcome in ("RETURNED","TIMEOUT"):
            self.model.reply.reset_mock()
            self.model.reply.side_effect=[false,plan]
            result=dict(status="COMPLETE",completed=["ROBOT"],pending=0,mismatches=0,
                        report="mock",return_home=outcome)
            with patch.object(lab,"agent_inspect",return_value=result) as visit:
                record=self.agent.ask(raw)
            visit.assert_called_once_with(self.agent,raw,["ROBOT"],require_home=True)
            for call in self.model.reply.call_args_list:
                self.assertEqual(call.args[0][-1],dict(role="user",content=raw))
                self.assertNotIn("上次检查小车",str(call))
                self.assertNotIn("已执行机器人区域检查并返回",str(call))
            self.assertEqual([s["action"]["tool"] for s in record["steps"]],["inspect_lab","return_home"])
            self.assertEqual(record["status"],"done" if outcome=="RETURNED" else "stopped")
            self.assertEqual("已进入返回区并停稳" in record["answer"],outcome=="RETURNED")

    def test_no_evidence_cannot_become_a_success_or_a_standalone_return(self):
        from as2_agent.agent.harness import Harness
        self.agent.harness=Harness(self.folder/"tasks.db")
        false='{"tool":"done","answer":"已执行机器人区域检查并返回。"}'
        for reply in (false,"invalid",'{"tool":"return_home"}','{"tool":"active_find","target":"人"}'):
            self.model.reply.reset_mock()
            self.model.reply.side_effect=[false,reply]
            with patch.object(lab,"agent_inspect") as visit, patch.object(lab,"agent_return_home") as home:
                record=self.agent.ask("检查机器人区域，并返回返回点")
            visit.assert_not_called()
            home.assert_not_called()
            self.assertEqual(self.model.reply.call_count,2)
            self.assertEqual(record["status"],"stopped")
            self.assertEqual(record["steps"],[])
            self.assertEqual(self.agent.harness.recent()[0]["state"],"STOPPED")
            self.assertNotIn("已执行机器人",(self.folder/"index.html").read_text())
            self.assertNotIn("已执行机器人",str(self.agent.history))

    def test_recovery_cannot_override_motion_limits_or_reuse_a_readonly_result(self):
        false='{"tool":"done","answer":"巡检已完成，已回到固定点。"}'
        with patch.object(lab,"agent_inspect") as visit, patch.object(lab,"agent_return_home") as home:
            self.model.reply.side_effect=[false,'{"tool":"inspect_lab","zones":["ROBOT"]}']
            self.assertEqual(self.agent.ask("不要检查机器人区域")["status"],"stopped")
            self.model.reply.side_effect=['{"tool":"maps"}',false]
            with patch.object(self.agent,"call",return_value={"maps":3}):
                self.assertEqual(self.agent.ask("查询地图")["status"],"stopped")
            visit.assert_not_called()
            home.assert_not_called()

    def test_plain_dialogue_needs_no_repair(self):
        self.model.reply.side_effect=['{"tool":"done","answer":"你好"}']
        self.assertEqual(self.agent.ask("你好")["answer"],"你好")
        self.model.reply.assert_called_once()

    def test_motion_console_distinguishes_dialogue_even_for_unrecognized_wording(self):
        from io import StringIO
        record = dict(answer="一切就绪。", status="done", steps=[])
        with patch("sys.argv", ["runner", "--allow-motion", "你好"]), \
             patch.object(runner, "ROOT", self.folder), patch.object(runner, "patrol_atlas", return_value=self.folder), \
             patch.object(runner.Agent, "ask", return_value=record), patch("as2_agent.agent.harness.Harness"), \
             patch.object(runner.local43, "configure"), patch("as2_agent.agent.local_qwen.LocalModel"), \
             patch("sys.stdout", new_callable=StringIO) as output:
            self.assertEqual(runner.main(), 0)
        self.assertIn("【仅对话，本轮未调用工具】一切就绪。", output.getvalue())

    def test_map_query_can_report_its_own_completion(self):
        self.model.reply.side_effect=['{"tool":"maps"}','{"tool":"done","answer":"已完成地图查询。"}']
        with patch.object(self.agent,"call",return_value={"maps":3}):
            self.assertEqual(self.agent.ask("查询地图")["answer"],"已完成地图查询。")

    def test_history_and_readonly_modes_cannot_trigger_new_dispatch(self):
        self.agent.history.append("之前检查过机器人")
        with patch.object(lab,"agent_inspect") as visit:
            for command,live in [("刚才检查了吗？",True),("检查机器人区",False)]:
                self.model.reply.reset_mock()
                self.agent.allow_motion=live
                self.model.reply.side_effect=['{"tool":"done","answer":"已完成检查并返回。"}']
                self.agent.ask(command)
                self.model.reply.assert_called_once()
            visit.assert_not_called()

    def test_unapproved_motion_never_starts(self):
        for raw,check in (("原地检查小车数量","HERE"),("别走","STOP"),("取消巡检","STOP")):
            self.model.reply.side_effect=['{"tool":"inspect_lab","zones":["CART"]}']
            with patch.object(lab,"inspection",return_value=(self.folder,dict(status="COMPLETE",completed=["CART"],
                    zones={},pending=0,mismatches=0))) as visit,patch.object(lab,"station_session") as live:
                result=self.agent.ask(raw)
                if check=="HERE":
                    self.assertTrue(visit.call_args.kwargs["manual"])
                    self.assertFalse(visit.call_args.kwargs["move"])
                else:
                    visit.assert_not_called()
                    self.assertEqual(result["status"],"stopped")
                live.assert_not_called()


if __name__=="__main__":
    unittest.main()
