"""Recorded-scene experiments must never turn missing evidence into free space."""
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


def frame(seq, why="TURN_BLOCKED"):
    edges = [[.4, .1], [.4, .15], [.4, .20], [.4, .25]]
    return dict(seq=seq, stamp_ns=10**8 * seq, t_s=seq/10,
                mission78=dict(target="MEETING-C", pose85=[1.,2.,math.pi/2], stage="APPROACH"),
                path=dict(registered=True, scan_ns=10**8 * seq, status="OK"),
                follow6=dict(why=why,seq=seq), seek57=dict(heading85=.7),
                map17=dict(occ=[],drops=[]), sweep17=dict(tests=[]),
                nav50=dict(seq=seq,t=seq/10, edges=edges, history_edges70=edges,
                           station_route85=[[0,0],[1.,0.]], goal=[1.,0.]))


class DesignTests(unittest.TestCase):
    def test_feedback_payload_limits_fields_and_rejects_second_call_without_opt_in(self):
        from as2_agent.agent.review import review
        from as2_agent.agent.evolution import evolve
        stats = dict(visits=1, outcomes={},room={},checks={},issues={},frames={},detours={})
        data = dict(previous=dict(clearance_pct=132,sigma_cells=14),counts={"REGRESSION":1},
                    cases=[dict(change="REGRESSION",delta=[19,7,0],RESET_COST="UNCHANGED")])
        def send(payload,key):
            facts=json.loads(payload["input"].splitlines()[-1])
            self.assertEqual(facts["regression_reflection"],data)
            self.assertNotIn("private",str(facts))
            answer=dict(priority="ROUTE_GEOMETRY",assessment="复查",experiment="对比",
                        profile="CUSTOM",clearance_pct=102,sigma_cells=14)
            return dict(status="completed",output=[dict(type="message",role="assistant",
                        content=[dict(type="output_text",text=json.dumps(answer))])])
        with patch.dict(os.environ,{"DASHSCOPE_API_KEY":"dummy"},clear=True):
            dirty=json.loads(json.dumps(data))
            dirty["cases"][0]["xy"]="private"
            dirty["counts"]["private"]=5
            result=review(stats,cloud=True,transport=send,feedback=dirty,trials={},motion={})
            self.assertEqual(result["clearance_pct"],102)
        for cloud,dynamic in ((False,True),(True,False)):
            with self.assertRaisesRegex(ValueError,"--dynamic"):
                evolve(None,None,"MEETING",None,None,reflect=True,cloud=cloud,dynamic=dynamic)

    def test_regression_is_a_training_veto_before_validation(self):
        from as2_agent.agent.evolution import motion_verdict
        self.assertEqual(motion_verdict(["IMPROVED","REGRESSION"], [], True),"REGRESSION")
        self.assertEqual(motion_verdict(["IMPROVED","UNVERIFIED"], [], True),"UNVERIFIED")
        self.assertEqual(motion_verdict(["UNCHANGED"], ["IMPROVED"], True),"NO_GAIN")

    def test_ablation_and_feedback_never_include_trajectories_or_station_identifiers(self):
        from as2_agent.agent.evolution import regression_feedback
        from as2_agent.inspection.semantic85 import ShadowTuning
        base=dict(sweep42=True,length_m=1.078,turn_deg=180.9,min_center_m=.356,xy=[[7.,8.]])
        bad=dict(base,length_m=1.097,turn_deg=181.6,comparison="REGRESSION")
        fail=dict(sweep42=False,comparison="REGRESSION",reason="LOCAL_SWEEP_UNVERIFIED")
        rows=[dict(run="private",seq=123,baseline=base,candidates={"CUSTOM":p,
              "RESET_COST":dict(base,comparison="UNCHANGED"),"RESET_SMOOTH":bad}) for p in (bad,fail)]
        feedback=regression_feedback(ShadowTuning(125,13),rows)
        self.assertEqual(feedback["counts"],{"REGRESSION":2})
        self.assertEqual(feedback["cases"][0]["delta"],[19,7,0])
        self.assertEqual(feedback["cases"][1]["change"],"LOST_SWEEP")
        self.assertEqual(feedback["cases"][0]["RESET_COST"],"UNCHANGED")
        self.assertNotIn("private",str(feedback))
        self.assertNotIn("xy",str(feedback))
        self.assertNotIn("seq",str(feedback))

    def test_failing_training_never_executes_validation_and_only_reflects_once(self):
        from as2_agent.agent.evolution import run_rounds
        from as2_agent.inspection.semantic85 import ShadowTuning
        base=dict(sweep42=True,length_m=1.,turn_deg=70.,min_center_m=.5)
        calls=[]
        def simulate(token,sample,tuning):
            self.assertEqual(token,"training")
            calls.append(tuning.weights())
            candidate=dict(base,length_m=1.1,comparison="REGRESSION")
            return dict(run=token,baseline=base,candidates={"CUSTOM":candidate})
        def retry(payload):
            self.assertEqual(payload["counts"],{"REGRESSION":1})
            return dict(profile="CUSTOM",source="qwen",clearance_pct=110,sigma_cells=12)
        rounds,reflection=run_rounds([("training",{})],ShadowTuning(125,13),simulate,retry)
        self.assertEqual(calls,[(1.25,13),(1.,13),(1.25,11),(1.1,12),(1.,12),(1.1,11)])
        self.assertEqual(len(rounds),2)
        self.assertEqual(rounds[-1]["gate"],"REGRESSION")
        self.assertEqual(reflection["source"],"qwen")
        for reply in (dict(source="qwen",profile="CUSTOM",clearance_pct=125,sigma_cells=13),
                      dict(source="qwen",profile="KEEP"),dict(source="local",status="UNAVAILABLE")):
            attempts,_=run_rounds([("training",{})],ShadowTuning(125,13),simulate,lambda _:reply)
            self.assertEqual(len(attempts),1)

    def test_report_displays_escaped_cloud_experiment_even_when_model_selects_keep(self):
        from as2_agent.agent.evolution_report import render
        report=dict(zone="MEETING",status="KEEP",profile="KEEP",source="qwen",validation_cases=[],
                    training_cases=[],parameters=None,scope="RECORDED_SCENES",
                    motion={"levels":{"BUFFER":12},"sensitive70":3,"sensitive_wait":1,"sources":{},
                            "stages":{},"stops":{},"missing_stop_logs":0,"blocked":{},"episodes":{}},
                    proposal=dict(assessment="先复核",experiment="建议<script>wrong()</script>"))
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"index.html"
            render(file,report,np.zeros((2,2),int),np.array([0,0]))
            page=file.read_text()
            self.assertIn("建议&lt;script&gt;",page)
            self.assertNotIn("<script>wrong()",page)
            self.assertIn("BUFFER",page)

    def test_rejected_candidate_or_missing_record_never_promoted(self):
        from as2_agent.agent.evolution import motion_verdict
        self.assertEqual(motion_verdict(["IMPROVED"], ["IMPROVED"], True), "FOR_REVIEW")
        self.assertEqual(motion_verdict(["IMPROVED"], ["IMPROVED"], False), "UNVERIFIED")
        self.assertEqual(motion_verdict(["IMPROVED"], [], True), "INSUFFICIENT_DATA")
        self.assertEqual(motion_verdict(["REGRESSION"], ["IMPROVED"], True), "REGRESSION")
        self.assertEqual(motion_verdict(["IMPROVED"], ["UNCHANGED"], True), "NO_GAIN")

    def test_one_snapshot_passes_identical_evidence_to_both_plans_and_records_collision(self):
        from as2_agent.agent.evolution import motion_trial
        from as2_agent.inspection.semantic85 import ShadowTuning
        class TestPlanner:
            coarse_lo=np.zeros(2,int)
            coarse_hi=np.full(2,200)
            goal=[2.,1.,0.]
            avoid=[]
            def route(self, start, profile, avoid):
                self.avoid.append(avoid)
                xy=[[1.,1.],[2.,1.]] if profile else [[1.,1.],[1.,2.],[2.,2.],[2.,1.]]
                return dict(length_m=1. if profile else 3.,turn_deg=0.,min_center_m=1.,sweep42=True,xy=xy)
        planner=TestPlanner()
        s=dict(seq=1,t_s=.1,start=[1.,1.,0.],
               layers={"CURRENT": (np.array([[.5,0.]]),0.,.05)})
        trial=motion_trial(planner,"a"*32,s,ShadowTuning(120,13))
        self.assertEqual(planner.avoid,[[[1.5,1.]],[[1.5,1.]]])
        self.assertEqual(trial["candidates"]["CUSTOM"]["comparison"],"REGRESSION")
        self.assertTrue(trial["baseline"]["local_clear"])
        self.assertFalse(trial["candidates"]["CUSTOM"]["local_clear"])

    def test_dynamic_cli_is_local_unless_cloud_explicitly_enabled(self):
        from as2_agent.agent import harness
        import sys
        from contextlib import redirect_stdout
        from io import StringIO
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"semantic.json").write_text(json.dumps(dict(revision="0"*64)))
            argv=["harness","evolve","MEETING","--dynamic","--runs",tmp,"--lab-atlas",tmp]
            with patch.object(sys,"argv",argv),patch.object(harness,"DATABASE",root/"db"), \
                    patch("http.client.HTTPSConnection") as http,redirect_stdout(StringIO()) as output:
                harness.main()
            http.assert_not_called()
            self.assertEqual(json.loads(output.getvalue())["scope"],"RECORDED_SCENES")
            self.assertEqual(json.loads(output.getvalue())["status"],"INSUFFICIENT_DATA")

    def test_design_accepts_two_bounded_integers_and_never_sends_geometry(self):
        from as2_agent.agent.review import review
        stats = dict(visits=2, outcomes={},room={},checks={},issues={},detours={},frames={})
        motion = dict(BUFFER=5, HISTORY_ONLY=2, WAIT_BRAKE=3, BODY_CELL=-1, pose=[20., 0., 1.],file="private")
        def api(payload, key):
            data=json.loads(payload["input"].splitlines()[-1])
            self.assertEqual(data["motion"], {"BUFFER":5,"HISTORY_ONLY":2,"WAIT_BRAKE":3})
            self.assertEqual(data["training"], {"MORE_SPACE":{"TRADEOFF":1}})
            self.assertNotIn("private", str(payload))
            self.assertEqual(payload["model"],"qwen4-max")
            answer = dict(priority="ROUTE_GEOMETRY",assessment="检查余量",experiment="同帧对照",
                          profile="CUSTOM",clearance_pct=125,sigma_cells=14)
            answer.update(change)
            return dict(status="completed",output=[dict(type="message",role="assistant",
                content=[dict(type="output_text",text=json.dumps(answer))])])
        with patch.dict(os.environ,{"DASHSCOPE_API_KEY":"demo"},clear=True):
            for change in ({},{"profile":"KEEP"},{"speed":.75},{"clearance_pct":49},{"sigma_cells":19},
                           {"sigma_cells":True},{"clearance_pct":float("nan")},{"profile":"EXECUTE"}):
                result=review(stats,cloud=True,trials={"MORE_SPACE":{"TRADEOFF":1}},motion=motion,transport=api)
                if not change or change.get("profile")=="KEEP":
                    self.assertEqual(result["source"],"qwen")
                    self.assertEqual(result["sigma_cells"],14)
                    self.assertEqual(result["profile"],change.get("profile","CUSTOM"))
                else:
                    self.assertEqual(result["status"],"INVALID_RESPONSE")
                    self.assertNotIn("profile",result)

    def test_tuning_has_no_route_to_motion_controls(self):
        from as2_agent.inspection.semantic85 import ShadowTuning
        self.assertEqual(ShadowTuning(125,14).weights(),(1.25,14))
        for args in ((0,11),(90,4),(210,10),(100,20),(100,11.2),(True,9)):
            with self.assertRaises(ValueError):
                ShadowTuning(*args)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        from as2_agent.agent import motion_replay
        self.m = motion_replay

    def test_separates_body_cells_protection_and_sample_padding(self):
        # Half length .36, planned .40, half cell .025. .426 lies beyond
        # both endpoints, but inside the coarse turn interpolation bound.
        for x, expected in ((.35,"BODY_CENTER"), (.37,"BODY_CELL"), (.41,"BUFFER"),
                            (.427,"SAMPLING"), (.55,"CLEAR")):
            with self.subTest(x=x):
                path = np.array([[0.,0.,0.],[0.,0.,.02]])
                self.assertEqual(self.m.contact(path, np.array([[x,0.]]), .05, .42), expected)
        path = np.zeros((1,3))
        self.assertEqual(self.m.contact(path,np.array([[0., .225]]),.05,.38),"CLEAR")
        self.assertEqual(self.m.contact(path,np.array([[0., .225]]),.05,.42),"BUFFER")

    def test_contact_between_two_samples_is_not_mistaken_for_excess_margin(self):
        # The midpoint passes through the centre even though neither endpoint touches.
        path = np.array([[0.,0.,0.],[1.,0.,0.]])
        self.assertEqual(self.m.contact(path,np.array([[.50,0.]]),.05,.42),"BODY_CENTER")

    def test_sensitive_only_when_smaller_buffers_clear_every_occupied_square(self):
        path=np.zeros((1,3))
        # Full buffer reaches .425 m end / .235 m side including half a square.
        # At 70% these fall to .413 and .2287. Cell size always stays .05.
        for cells,expected in [([[.42,0.]], {"END"}), ([[0.,.232]], {"SIDE"}),
                               ([[.42,0.],[0.,.22]], {"END","SIDE","STILL_70"}),
                               ([[0.,.22]], {"SIDE","STILL_70"})]:
            checks=set()
            result=self.m.contact(path,np.array(cells),.05,.42,checks)
            self.assertEqual(result,"BUFFER")
            self.assertEqual(checks,expected)

    def test_soft_preference_does_not_override_an_obstacle_on_the_route(self):
        layers={"HISTORY": (np.array([[.82,.1]]),0.,.05)}
        # A 90 degree observation in world coordinates. The square is on the route.
        start=[1.,2.,math.pi/2]
        path=[[1.,2.],[1.,3.]]
        self.assertFalse(self.m.route_clear(path,start,math.pi/2,layers))
        self.assertTrue(self.m.route_clear([[1.,2.],[2.,2.]],start,0.,layers))

    def test_continuous_and_finite_for_one_point_routes(self):
        self.assertTrue(self.m.route_clear([[0.,0.]], [0.,0.,0.], 0., {}))
        self.assertFalse(self.m.route_clear([[0.,0.]], [0.,0.,0.],math.pi/2,
                                          {"CURRENT":(np.array([[0.,.32]]),0.,.05)}))

    def test_current_history_and_local_rotation_are_separate(self):
        t = frame(3)
        t["map17"]["occ"] = [[8, 0]]
        layers = self.m.observations(t)
        self.assertEqual(set(layers), {"HISTORY", "CURRENT", "FRESH"})
        self.assertEqual(len(layers["FRESH"][0]), 0)
        np.testing.assert_allclose(layers["CURRENT"][0], [[.4, 0.]])
        np.testing.assert_allclose(self.m.world_points(layers,t["mission78"]["pose85"])[-1], [1.,2.4])
        t["nav50"]["edges"] = [[0.,0.]]
        with self.assertRaises(ValueError):
            self.m.observations(t)

    def test_frozen_frame_keeps_only_valid_times_and_separates_stop_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = [frame(1),frame(2),frame(3,"APPROACH57"),frame(4)]
            frames[0]["seek57"]["turn_recovery85"] = {"waiting":"BRAKE"}
            frames[1]["nav50"]["seq"] = 1
            (root/"trace.jsonl").write_text("".join(json.dumps(x)+"\n" for x in frames))
            (root/"drive_events.jsonl").write_text(json.dumps(dict(event="STOP",why="TURN_BLOCKED",seq=1))+"\n")
            audit,samples = self.m.read_trace(root,"MEETING-C", [1.,5.,0.],None)
            self.assertEqual(audit["blocked"]["TURN_BLOCKED"], 3)
            self.assertEqual(audit["stops"]["TURN_BLOCKED"], 1)
            self.assertEqual(audit["stages"]["WAIT_BRAKE"], 1)
            self.assertEqual(audit["quality"]["INVALID_FRAME"],1)
            self.assertNotIn(2,[s["seq"] for s in samples])
            self.assertTrue(samples)
            self.assertTrue(audit["events"][0]["layers"]["HISTORY"]!="CLEAR")
            self.assertEqual(audit["events"][0]["layers"]["CURRENT"],"CLEAR")
            self.assertEqual(audit["episodes"]["TURN_BLOCKED"],2)

    def test_prevents_wrong_station_empty_and_unsynchronised_scans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            frames=[frame(i) for i in (1,2,3)]
            frames[0]["mission78"]["target"]="EXT-B-C"
            frames[1]["path"]["scan_ns"]=20
            frames[2]["path"]["registered"]=False
            (root/"trace.jsonl").write_text("".join(json.dumps(x)+"\n" for x in frames))
            audit,samples=self.m.read_trace(root,"MEETING-C",[1.,5.,0.],None)
            self.assertFalse(samples)
            self.assertFalse(audit["events"])
            self.assertIsNone(audit["stops"])

    def test_buffer_aggregate_counts_frames_once_even_with_multiple_sources(self):
        from as2_agent.agent.motion_replay import summarize
        r=dict(stages={"WAIT_BRAKE":1},quality={"SYNCED":10},stops=None,blocked={"TURN_BLOCKED":2},
               episodes={"TURN_BLOCKED":1},events=[
                   dict(level="BUFFER",stage="WAIT_BRAKE",layers={"HISTORY":"BUFFER","FRESH":"BUFFER"},
                        buffer_axes="END",clear_at_70=True),
                   dict(level="BODY_CELL",stage="TURN",layers={"HISTORY":"BODY_CELL","FRESH":"CLEAR"})])
        result=summarize([r])
        self.assertEqual(result["levels"],{"BUFFER":1,"BODY_CELL":1})
        self.assertEqual(result["sources"]["HISTORY_ONLY"],1)
        self.assertEqual(result["sensitive70"],1)
        self.assertEqual(result["sensitive_wait"],1)
        self.assertEqual(result["missing_stop_logs"],1)

    def test_reverse_braking_replays_measured_motion_not_rear_probe(self):
        t = frame(3,"TRAJECTORY_BLOCKED")
        t["sweep17"].update(envelope68=.42,blocked_stage="reverse_braking",
                            measured_twist=[.1,0.,0.],arc38=[[0.,0.,0.],[-.3,0.,0.]])
        paths, width, stage=self.m.arcs(t,"TRAJECTORY_BLOCKED")
        self.assertEqual(stage,"REVERSE_BRAKING")
        self.assertEqual(width,.42)
        self.assertTrue(all(p[-1,0]>0 for p in paths))


if __name__ == "__main__":
    unittest.main()
