"""Station memory, navigation feedback and offline analysis without hardware."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from as2_agent.agent.harness import Harness
from as2_agent.inspection import lab85


class MemoryTests(unittest.TestCase):
    def setUp(self):
        from as2_agent.agent.memory import Memory
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.runs = self.root / "runs"
        self.reports = self.root / "inspection"
        self.reports.mkdir()
        self.atlas = self.root / "atlas"
        self.atlas.mkdir()
        self.data = dict(revision="a" * 64, stations={"MEETING-C": [1., 2., 0.]})
        (self.atlas / "semantic.json").write_text(json.dumps(self.data))
        self.store = Harness(self.root / "db.sqlite3")
        self.memory = Memory(self.store.path)
        self.rev = lab85.dataset_id(self.data)
        self.visit = dict(kind="station", operation="visit", station="MEETING-C", phase="STATION_SETTLE",
                          outcome="OBSERVED", samples=3, revision=self.data["revision"],
                          room85=dict(state="BLOCKED", view="MEETING-C"), advice85=[])

    def write(self, n, *, preview=False, report=True, revision=None, row=None, visit=None, plans=None):
        token = "%032x" % n
        mission = self.visit if visit is None else visit
        directory = self.runs / ("AS2_R6_63_mission_" + token) / "report"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.json").write_text(json.dumps(
            dict(mission78=mission, preview=preview, plans=plans or {}, image="/private/secret.jpg")))
        if report:
            folder = self.reports / ("visit_%02d" % n)
            folder.mkdir(exist_ok=True)
            item = dict(mission, run_id=token)
            data = dict(revision=f'{mission["revision"]} / {revision or self.rev} / 定点巡检', zones={})
            if mission["station"] == "HOME":
                data["return_home"] = item
            else:
                data["zones"][mission["station"][:-2]] = dict(
                    row or dict(status="UNKNOWN"), visit=dict(visits=[item]), reason="private")
            (folder / "result.json").write_text(json.dumps(data))
        return token

    def test_live_only_idempotent_and_bound_to_exact_station_snapshot(self):
        self.write(1)
        self.write(2, preview=True)
        self.write(3, revision="b"*64)
        self.write(4, report=False)
        self.write(5, visit=dict(self.visit, operation="survey"))
        self.write(6, visit=dict(self.visit, revision="d"*64))
        (self.reports/"visit_bad").mkdir()
        (self.reports/"visit_bad/result.json").write_text("{")
        first = self.memory.learn(self.runs, self.reports)
        self.assertEqual(first["new"], 4)
        self.assertEqual(first["unmatched"], 1)
        self.assertEqual(first["unreadable"], 1)
        self.assertEqual(self.memory.learn(self.runs, self.reports)["new"], 0)
        from as2_agent.agent.memory import Memory
        stats = Memory(self.store.path).recall(self.atlas, "MEETING")
        self.assertEqual(stats["visits"], 1)
        self.assertEqual(stats["room"], {"BLOCKED": 1})
        self.assertNotIn("private", str(stats))
        self.assertNotIn(b"secret.jpg", self.store.path.read_bytes())
        self.assertNotIn(b"private", self.store.path.read_bytes())

    def test_late_join_and_no_downgrade_on_summary_only_import(self):
        self.write(1, report=False)
        self.memory.learn(self.runs)
        self.assertEqual(self.memory.recall(self.atlas, "MEETING")["visits"], 0)
        self.write(1, row=dict(status="UNKNOWN"))
        self.memory.learn(self.runs, self.reports)
        self.memory.learn(self.runs)
        stats = self.memory.recall(self.atlas, "MEETING")
        self.assertEqual(stats["visits"], 1)
        self.assertEqual(stats["checks"], {"UNKNOWN": 1})

    def test_observed_does_not_mean_verified_or_indoor(self):
        self.write(1)
        self.write(2, visit=dict(self.visit, samples=9, room85=dict(state="OPEN", view="MEETING-R")),
                   row=dict(status="OK", people="NOT_SEEN", light="ON"))
        self.write(3, visit=dict(self.visit, phase="TURN_BLOCKED", outcome="CANCELLED", samples=0, room85=None),
                   plans=dict(TURN_BLOCKED=284), row=dict(status="UNREACHED"))
        self.memory.learn(self.runs, self.reports)
        s = self.memory.recall(self.atlas, "MEETING")
        self.assertEqual(s["room"], {"BLOCKED": 1, "INDOOR_SAMPLES": 1})
        self.assertEqual(s["checks"], {"OK": 1, "UNKNOWN": 1, "UNREACHED": 1})
        self.assertEqual(s["outcomes"]["CANCELLED"], 1)
        self.assertEqual(s["issues"]["TURN_BLOCKED"], 1)
        self.assertEqual(s["frames"]["TURN_BLOCKED"], 284)
        self.assertEqual(s["detours"], {})

    def test_return_marker_change_and_no_cross_station_transfer(self):
        home = dict(self.visit, station="HOME", outcome="RETURNED", goal=[1, 1, 0])
        self.write(1, visit=home)
        self.write(2, visit=dict(self.visit, station="CART-C"), row=dict(status="MISMATCH", count=1))
        self.memory.learn(self.runs, self.reports)
        marker = self.atlas/"home99.json"
        marker.write_text('{"pose":[1,1,0]}')
        self.assertEqual(self.memory.recall(self.atlas, "HOME")["visits"], 1)
        self.assertEqual(self.memory.recall(self.atlas, "CART")["counts"], {"1": 1})
        self.assertEqual(self.memory.recall(self.atlas, "ROBOT")["visits"], 0)
        marker.write_text('{"pose":[1,2,0]}')
        self.assertEqual(self.memory.recall(self.atlas, "HOME")["visits"], 0)

    def test_direction_review_is_distinct_from_a_verified_and_measured_step(self):
        from as2_agent.agent.memory import detour_events, _feedback
        req=dict(status="REQUESTED",pose_m_rad=[1.,2.,0.],options={},recheck=["SHIFT_RIGHT"])
        veto=dict(status="REJECTED_BY_SCAN",choice="SHIFT_RIGHT",reason="SIDE_GROUND")
        done=dict(status="FEEDBACK",choice="SHIFT_RIGHT",reason="REACHED")
        self.assertEqual(list(_feedback([req,veto,done])),[])
        self.assertEqual(detour_events([req,veto],"abc")[0]["review"],"REJECTED_BY_SCAN")
        yes=dict(status="SELECTED",choice="SHIFT_RIGHT",verified=dict(leg_m=.08))
        self.assertEqual(list(_feedback([req,yes,done])),[[[1.,2.,0.],"SHIFT_RIGHT","REACHED"]])
        self.assertEqual(detour_events([req,yes,done],"abc")[0]["feedback"],"REACHED")

    def test_only_linked_feedback_in_same_pose_and_heading_reaches_local_model(self):
        from as2_agent.agent.memory import nearby
        advice = [dict(status="FEEDBACK", choice="RIGHT", reason="REACHED"),
                  dict(status="REQUESTED", pose_m_rad=[1., 2., 3.13], options={"LEFT": {}, "RIGHT": {}}),
                  dict(status="SELECTED", choice="LEFT"),
                  dict(status="FEEDBACK", choice="LEFT", reason="SCAN_BLOCKED"),
                  dict(status="FEEDBACK", choice="LEFT", reason="REACHED")]
        self.write(1, visit=dict(self.visit, advice85=advice))
        self.memory.learn(self.runs, self.reports)
        history = self.memory.history(self.atlas, "MEETING")
        self.assertEqual(nearby(history, [1., 2., -3.13], {"LEFT": {}}), {"LEFT": {"SCAN_BLOCKED": 1}})
        for pose, options in [([1., 2., 2.], {"LEFT": {}}), ([1., 4., 3.13], {"LEFT": {}}),
                              ([1., 2., 3.13], {"RIGHT": {}})]:
            self.assertFalse(nearby(history, pose, options))

    def test_harness_records_checked_visit_and_later_inventory_without_duplicates(self):
        from as2_agent.agent.memory import record_visit, record_results
        token = "f"*32
        mission = dict(self.visit, station="CART-C", run_id=token)
        def execute():
            record_visit(dict(preview=False, mission78=mission), self.data)
            record_results(dict(revision=f'{self.data["revision"]} / {self.rev} / 定点巡检',
                                zones={"CART": dict(status="OK", count=2, visit={"visits": [mission]})}))
            return dict(status="done", steps=[])
        self.store.turn("live", execute)
        self.store.turn("preview", execute)
        s = self.memory.recall(self.atlas, "CART")
        self.assertEqual(s["visits"], 1)
        self.assertEqual(s["counts"], {"2": 1})


if __name__ == "__main__":
    unittest.main()
