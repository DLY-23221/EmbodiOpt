"""Historical station replay and proposal validation. No device or network."""
import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np

from as2_agent.agent.memory import Memory, fingerprint


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        from as2_agent.agent import evolution
        self.ev = evolution
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.atlas = self.root / "reports/mapping99/patrol"
        self.atlas.mkdir(parents=True)
        self.runs = self.root / "runs"
        self.memory = Memory(self.root / "db")
        self.data = dict(revision="a" * 64, stations={"MEETING-C": [3, 2, 0]})
        (self.atlas / "semantic.json").write_text(json.dumps(self.data))

    def visit(self, i, pose=(0., 0., 0.), snapshot=None, preview=False):
        token = "%032x" % i
        path = self.runs / ("AS2_R6_63_mission_" + token) / "report/summary.json"
        path.parent.mkdir(parents=True)
        m = dict(kind="station", operation="visit", station="MEETING-C", revision="a"*64,
                 first_fix_s=3.2 if pose else None, route=[[3.2, *pose]] if pose else [],
                 outcome="OBSERVED" if pose else "LOCALIZATION_LOST", room85=dict(state="BLOCKED"))
        summary = dict(preview=preview, mission78=m, plans=dict(TRAJECTORY_BLOCKED=i))
        path.write_text(json.dumps(summary))
        import sqlite3
        with sqlite3.connect(self.memory.path) as db:
            self.memory.save(db, token, summary, snapshot or fingerprint(self.data))
        db.close()
        return path

    def test_binding_and_missing_history(self):
        self.visit(1)
        self.visit(2, None)
        self.visit(3, snapshot="d"*64)
        self.visit(4, preview=True)
        self.visit(5).unlink()
        self.visit(6).write_text("invalid")
        self.visit(7, (1., 0., 0.)).write_text(self.visit(8).read_text())
        rows, skipped = self.ev.dataset(self.memory, self.atlas, "MEETING", self.runs)
        self.assertEqual([r["token"] for r in rows], ["%032x"%i for i in (1, 8)])
        self.assertEqual(skipped, {"NO_FIX": 1, "NO_SUMMARY": 1, "INVALID_SUMMARY": 2})

    def test_similar_starts_stay_together_including_wrap_and_transitive_neighbours(self):
        for i, pose in enumerate([(0.,0.,3.13), (.22,0.,-3.13), (.44,0.,-3.13), (1.4,1.,0.)], 1):
            self.visit(i, pose)
        rows, _ = self.ev.dataset(self.memory, self.atlas, "MEETING", self.runs)
        train, test = self.ev.split(rows)
        self.assertEqual(sorted([len(train),len(test)]), [1, 3])
        self.assertEqual(self.ev.split(rows[::-1]), (train, test))
        self.assertFalse(self.ev.split(rows[:3])[1])

    def test_combines_agent_and_atlas_runs_without_ambiguous_duplicates(self):
        import shutil
        first = self.visit(1)
        second = self.visit(2)
        other = self.root/"agent"/"runs"
        other.mkdir(parents=True)
        shutil.move(str(second.parents[1]),str(other))
        roots = (other,self.runs)
        rows,skipped = self.ev.dataset(self.memory,self.atlas,"MEETING",roots)
        self.assertEqual(len(rows),2)
        self.assertFalse(skipped)
        shutil.copytree(first.parents[1],other/first.parents[1].name)
        rows,skipped = self.ev.dataset(self.memory,self.atlas,"MEETING",roots)
        self.assertEqual(len(rows),1)
        self.assertEqual(skipped,{"INVALID_SUMMARY":1})

    def test_sweep_covers_initial_and_final_orientation_and_unknown(self):
        grid = np.zeros((201,201), np.int8)
        lo = np.array([-100,-100])
        path = [[0., 0.], [1., 0.]]
        self.assertTrue(self.ev.measure(grid, lo, path, 0., 0.)["sweep42"])
        for x, start, end in [(0, math.pi/2, 0.), (1, 0., math.pi/2)]:
            grid.fill(0)
            grid[100 + int(x*50), 115] = -1
            result = self.ev.measure(grid, lo, path, start, end)
            self.assertFalse(result["sweep42"])
            self.assertAlmostEqual(result["turn_deg"],90)
        grid.fill(0)
        grid[125,100] = 100
        self.assertFalse(self.ev.measure(grid, lo, path, 0., 0.)["sweep42"])

    def test_better_aggregate_cannot_cancel_a_lost_route_or_tighter_clearance(self):
        baseline = dict(sweep42=True, length_m=5., turn_deg=150., min_center_m=.51)
        better = dict(baseline, length_m=4., turn_deg=120.)
        self.assertEqual(self.ev.compare(baseline, better), "IMPROVED")
        self.assertEqual(self.ev.compare(baseline, baseline), "UNCHANGED")
        for worse in (dict(better, sweep42=False), dict(better, min_center_m=.47), dict(sweep42=False)):
            self.assertEqual(self.ev.compare(baseline, worse), "REGRESSION")
        self.assertEqual(self.ev.compare(dict(sweep42=False), dict(sweep42=False)), "UNVERIFIED")
        self.assertEqual(self.ev.verdict(["IMPROVED","REGRESSION"]), "REGRESSION")
        self.assertNotEqual(self.ev.verdict(["IMPROVED","UNVERIFIED"]), "FOR_REVIEW")
        self.assertEqual(self.ev.verdict(["IMPROVED","UNCHANGED"]), "FOR_REVIEW")

    def test_proposal_is_closed_and_receives_only_allowed_aggregates(self):
        from as2_agent.agent.review import review
        stats = dict(visits=2, zone="MEETING", issues={"TRAJECTORY_BLOCKED":2}, frames={}, outcomes={},
                     room={}, checks={}, detours={}, path="/private", pose=[12.3456,0.,0.])
        def transport(payload, key):
            schema = payload["text"]["format"]["schema"]
            self.assertIn("profile", schema["required"])
            self.assertEqual(set(schema["properties"]["profile"]["enum"]), {"KEEP","WIDER_BENDS"})
            raw = json.dumps(payload)
            for value in ("MEETING", "12.3456", "private", "secret"):
                self.assertNotIn(value, raw)
            result=dict(priority="TRAJECTORY_BLOCKED", assessment="仅比较规划", experiment="离线对照", profile=choice)
            return dict(status="completed", output=[dict(type="message",role="assistant",
                        content=[dict(type="output_text",text=json.dumps(result))])])
        trials = {"WIDER_BENDS": {"IMPROVED": 1, "UNCHANGED": 1, "private": "secret"}}
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY":"secret"}, clear=True):
            for choice in ("WIDER_BENDS","KEEP","SET_SPEED","MORE_SPACE", ["KEEP"]):
                out=review(stats, cloud=True, transport=transport, trials=trials)
                if choice in ("WIDER_BENDS","KEEP"):
                    self.assertEqual(out["profile"], choice)
                else:
                    self.assertEqual(out["source"], "local")
                    self.assertNotIn("profile", out)
                    self.assertEqual(out["cloud"]["reason"], "INVALID_PROFILE")

    def test_cloud_may_propose_from_trial_counts_without_inventing_a_past_failure(self):
        from as2_agent.agent.review import review
        stats = dict(visits=3, issues={}, frames={}, outcomes={"OBSERVED":3}, room={}, checks={}, detours={})
        def transport(payload, key):
            self.assertEqual(json.loads(payload["input"].splitlines()[-1]),
                             dict(visits=3,evidence={},training={"ADAPTIVE":{"UNCHANGED":2,"IMPROVED":1}}))
            result = dict(priority="ROUTE_GEOMETRY",assessment="只看到几何改善",experiment="复核独立路线",profile="ADAPTIVE")
            return dict(status="completed", output=[dict(type="message",role="assistant",
                        content=[dict(type="output_text",text=json.dumps(result))])])
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY":"dummy"},clear=True):
            result=review(stats,cloud=True,transport=transport,trials={"ADAPTIVE":{"UNCHANGED":2,"IMPROVED":1}})
        self.assertEqual(result["source"], "qwen")
        self.assertFalse(result["evidence"])

    def test_no_cloud_or_candidate_when_validation_set_is_empty(self):
        self.visit(1)
        with patch("http.client.HTTPSConnection") as http:
            result = self.ev.evolve(self.memory, self.atlas, "MEETING", self.runs, self.root/"out", cloud=True)
            self.assertEqual(result["status"], "INSUFFICIENT_DATA")
            self.assertFalse(result["applied"])
            http.assert_not_called()

    def test_adaptive_policy_discards_regressions_even_when_other_routes_improve(self):
        baseline = dict(sweep42=True, length_m=5., turn_deg=150., min_center_m=.51)
        shorter = dict(baseline, length_m=4.9)
        unsafe = dict(baseline, length_m=1., sweep42=False)
        with patch.object(self.ev, "Replay") as planner:
            replay = planner.return_value
            row = {"start":[0.,0.,0.], "token":"a"*32}
            replay.route.side_effect = [baseline,unsafe,shorter,dict(shorter,min_center_m=.50)]
            trial = self.ev._trial(replay,row,["ADAPTIVE"])
            result = trial["candidates"]["ADAPTIVE"]
            self.assertEqual(result["selected"],"WIDER_BENDS")
            self.assertEqual(result["length_m"],4.9)
            replay.route.side_effect = [baseline,unsafe,unsafe,unsafe]
            result = self.ev._trial(replay,row,["ADAPTIVE"])["candidates"]["ADAPTIVE"]
            self.assertEqual(result["selected"],"KEEP")
            self.assertEqual(result["comparison"],"UNCHANGED")

    def test_cloud_selection_precedes_holdout_and_never_installs_a_profile(self):
        for i in (1,2,3):
            self.visit(i, (float(i),0.,0.))
        base = dict(sweep42=True, length_m=5., turn_deg=150., min_center_m=.51,
                    xy=[[0.,0.],[1.,0.]])
        order = []
        def route(pose, profile):
            order.append(pose[0])
            if not profile:
                return base
            return dict(base, length_m=4., sweep42=pose[0]!=3)
        def choose(stats, **kw):
            self.assertEqual(stats["visits"], 2)
            self.assertEqual(stats["frames"]["TRAJECTORY_BLOCKED"],3)
            self.assertNotIn(3,order)
            self.assertIn("WIDER_BENDS",kw["trials"])
            return dict(source="qwen", status="OK", profile="WIDER_BENDS", assessment="<script>test</script>")
        binding = {"semantic.json":self.ev.patrol99.digest(self.atlas/"semantic.json")}
        with patch.object(self.ev,"Replay") as cls, patch.object(self.ev,"_binding",return_value=binding), \
             patch.object(self.ev,"review",side_effect=choose):
            cls.return_value.route.side_effect = route
            cls.return_value.goal = [1.,0.,0.]
            cls.return_value.snap.revision="a"*64
            cls.return_value.grid = np.zeros((50,50),np.int8)
            cls.return_value.lo = np.zeros(2,int)
            result = self.ev.evolve(self.memory,self.atlas,"MEETING",self.runs,self.root/"out",cloud=True)
        self.assertEqual(order[-2:],[3,3])
        self.assertFalse(result["applied"])
        self.assertEqual(result["status"],"REGRESSION")
        report=json.loads(Path(result["report"]).read_text())
        self.assertEqual(report["source"],"qwen")
        self.assertEqual(len(report["validation_cases"]),1)
        self.assertNotIn("<script>test</script>",Path(result["html"]).read_text())
        self.assertEqual(list(self.atlas.iterdir()), [self.atlas/"semantic.json"])

    def test_cli_never_enables_cloud_by_abbreviation(self):
        from as2_agent.agent.harness import main
        with patch("sys.argv", ["harness","evolve","HOME","--cl"]), \
                patch("http.client.HTTPSConnection") as http, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            main()
        http.assert_not_called()


if __name__ == "__main__":
    unittest.main()
