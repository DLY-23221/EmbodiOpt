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
