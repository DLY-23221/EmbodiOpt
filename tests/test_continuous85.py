"""Offline checks for multi-stop visits. No hardware or model weights."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from concurrent.futures import ThreadPoolExecutor
from threading import Event

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"core"))
from as2_agent.inspection import lab85 as lab
from as2_agent.inspection.inspect85 import _visual_inventory
from as2_agent.inspection.report85 import Journal


def robot_frames():
    def box(x):
        return dict(box=[x,20,x+100,220],source="QWEN",whole=True,local_review="ROBOT")
    return [dict(station="ROBOT-C",visual_covered=True,sensor_time=i+1,captured_at="now",
                 boxes=[box(x) for x in (20,200,last)],pending=[],outside=[])
            for i,last in enumerate((450,400,405))]


class Inventory(unittest.TestCase):
    def test_count_without_tracking(self):
        rows=robot_frames()
        result=_visual_inventory("ROBOT",dict(frames=rows))
        self.assertEqual((result["count"],result["status"]),(3,"OK"))
        for row in rows:
            row["boxes"].pop()
        self.assertEqual(_visual_inventory("ROBOT",dict(frames=rows))["count"],2)

    def test_invalid_evidence(self):
        for mutate in (lambda r:r.update(duplicate=True),lambda r:r["boxes"].pop(),
                       lambda r:r["boxes"][0].update(local_review="UNSURE"),
                       lambda r:r["boxes"][1].update(box=r["boxes"][0]["box"])):
            rows=robot_frames()
            mutate(rows[-1])
            self.assertIsNone(_visual_inventory("ROBOT",dict(frames=rows))["count"])


class Continuous(unittest.TestCase):
    def test_reviews_do_not_delay_departure_and_commit_in_order(self):
        next_leg,home=Event(),Event()
        observed=[]
        def acquire(zone):
            if zone=="ROBOT":
                next_leg.set()
            return [dict(station=zone+"-C")], dict(outcome="OBSERVED")
        def judge(zone,frames):
            observed.append((zone,(next_leg if zone=="CART" else home).wait(1)))
            return dict(status="OK",count=2 if zone=="CART" else 3)
        def go_home():
            home.set()
            return dict(outcome="RETURNED")
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            journal=Journal(Path(tmp)/"visit",["CART","ROBOT"],"test")
            result=lab._run_round(journal,acquire,judge,go_home=go_home,reviews=pool)
        self.assertEqual(observed,[("CART",True),("ROBOT",True)])
        self.assertEqual(result["completed"],["CART","ROBOT"])
        self.assertEqual(result["status"],"COMPLETE")


class Handoff(unittest.TestCase):
    def test_stop_is_confirmed_before_transition(self):
        from as2_agent.inspection.continuous85 import stationary
        s=dict(active=False,auto_task=1,seq=12,cmd=[0,0,0],moving57=False,settling_for64=None,
               fault35=None,waiting35=False,quiet85=True,t=3.)
        self.assertTrue(stationary(s,1,12,3.05))
        self.assertTrue(stationary(dict(s,waiting35=True,wait_reason45="STATION_SETTLE"),1,12,3.05))
        for k,v in dict(active=True,auto_task=None,seq=11,cmd=[.2,0,0],moving57=True,
                        settling_for64='BRAKING',fault35='FAULT',waiting35=True,quiet85=False,t=2.).items():
            self.assertFalse(stationary(dict(s,**{k:v}),1,12,3.05),k)
        self.assertFalse(stationary({},1,12,3.05))

    def test_cancel_while_reviewing_never_starts_return(self):
        calls=[]
        def acquire(zone):
            calls.append(zone)
            if zone=="CART":
                return [dict(station="CART-C")],dict(outcome="OBSERVED")
            return [],dict(outcome="CANCELLED")
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            journal=Journal(Path(tmp)/"visit",["CART","ROBOT","MEETING"],"test")
            result=lab._run_round(journal,acquire,lambda *a:dict(status="OK",count=2),
                                  go_home=lambda:calls.append("HOME"),reviews=pool)
        self.assertEqual(calls,["CART","ROBOT"])
        self.assertEqual(result["zones"]["CART"]["count"],2)
        self.assertEqual(result["status"],"CANCELLED")


class Trace(unittest.TestCase):
    def test_replay_only_uses_own_leg(self):
        from as2_agent.agent.motion_replay import read_trace
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            token="a"*32
            src=root/("AS2_R6_63_mission_"+token)/"report"
            leg=root/"other"/"report"
            for folder in (src,leg):
                folder.mkdir(parents=True)
            (leg/"summary.json").write_text(json.dumps(dict(capture_run85=token,seq_range85=[2,2])))
            (src/"summary.json").write_text(json.dumps(dict(seq_range85=[3,3])))
            (src/"trace.jsonl").write_text("".join(json.dumps(dict(seq=n,t_s=n,follow6=dict(why="TURN_BLOCKED")))+"\n" for n in (1,2,3)))
            (src/"drive_events.jsonl").write_text("".join(json.dumps(dict(seq=n,event="STOP",why="TURN_BLOCKED"))+"\n" for n in (1,2)))
            for path,expected in ((leg,{"TURN_BLOCKED":1}),(src,{})):
                audit,_=read_trace(path,"ROBOT-C",[0,0,0],None)
                self.assertEqual(audit["blocked"],{"TURN_BLOCKED":1})
                self.assertEqual(audit["stops"],expected)


class VisitProtocol(unittest.TestCase):
    def setUp(self):
        from as2_agent.inspection import continuous85
        from types import SimpleNamespace
        import os
        self.c=continuous85
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.args=SimpleNamespace(lab_scratch=self.root,leg_seconds85=300,
            itinerary85=dict(owner=os.getppid(),stations=["CART-C","ROBOT-C","HOME"]))
        self.handoff=self.c.Handoff(self.args,{})
        self.tap=Mock(task=1,counts={"plans":{"STATION_SETTLE":7}},done=False)
        self.tap.panel.seq=14
        self.tap.mission.outcome="OBSERVED"
        self.tap.mission.result.return_value=dict(station="CART-C",outcome="OBSERVED")
        self.tap.panel.screen=dict(auto_task=1,active=False,waiting35=True,wait_reason45="STATION_SETTLE",
                                   quiet85=True,seq=14,cmd=[0,0,0],moving57=False)
        self.assertTrue(self.handoff.arrived(self.tap.mission))

    def tick(self):
        import time
        now=time.monotonic()
        self.tap.panel.screen["t"]=now
        self.assertTrue(self.handoff.poll(self.tap,now))

    def test_paused_until_authorized_and_ready(self):
        import json
        from concurrent.futures import Future
        old=self.tap.mission
        self.tap.panel.screen.update(settling_for64="VERIFY")
        self.tick()
        old.save_samples.assert_not_called()
        self.tap.panel.screen.update(settling_for64=None)
        self.tick()
        self.tick()
        old.save_samples.assert_called_once()
        path=self.root/"arrived0.json"
        self.assertEqual(json.loads(path.read_text())["seq_range85"],[1,14])
        self.tap.pool.submit.assert_not_called()
        future=Future()
        self.tap.pool.submit.return_value=future
        self.c.publish(self.root/"next1.json",{})
        self.tick()
        self.assertIs(self.tap.mission,old)
        new=Mock(label="ROBOT-C")
        future.set_result(new)
        self.tick()
        self.assertIs(self.tap.mission,new)
        self.assertIs(self.tap.search,new)
        self.tap.planner.reset.assert_called_once()
        self.tap.panel.send.assert_not_called()
        self.tap.panel.cancel.assert_not_called()

    def test_cancel_or_fault_does_not_resume(self):
        self.tick()
        self.tap.panel.screen.update(auto_task=None)
        self.tick()
        self.assertTrue(self.tap.done)
        self.assertEqual(self.tap.mission.outcome,"CANCELLED")
        self.tap.pool.submit.assert_not_called()

    def test_parent_abort(self):
        (self.root/"abort").touch()
        self.tick()
        self.tap.action.assert_called_once_with("stop",source="PATROL_ABORT")
        self.tap.mission.save_samples.assert_not_called()

    def test_home_cannot_replace_requested_station(self):
        token='a'*32
        path=self.root/"next1.json"
        self.c.publish(path,dict(token=token,station="HOME",grant=dict(AS2_HOME_VISIT=token)))
        with self.assertRaises(ValueError):
            self.handoff.load(path)

    def test_interrupted_burst_prevents_further_legs(self):
        patrol=Mock()
        home=Mock()
        acquire=Mock(return_value=([],dict(outcome="到站照片或位姿不完整")))
        with tempfile.TemporaryDirectory() as tmp:
            journal=Journal(Path(tmp)/"visit",["CART","ROBOT"],"test")
            result=lab._run_round(journal,acquire,Mock(),go_home=home,patrol=patrol)
        acquire.assert_called_once_with("CART")
        patrol.abort.assert_called_once()
        home.assert_not_called()
        self.assertEqual(result["status"],"PARTIAL")

    def test_cancel_before_first_plan(self):
        import json
        def exit_before_first(cmd,cwd,env):
            token=cmd[cmd.index("--mission-id")+1]
            folder=cwd/"runs"/("AS2_R6_63_mission_"+token)/"report"
            folder.mkdir(parents=True)
            m=dict(operation="visit",station="ROBOT-C",revision="r",
                   outcome="CANCELLED",cancel_source85="WINDOW_CLOSED/quit")
            s=dict(preview=False,mission78=m,processed=0,capture=dict(finished=True),
                   sport=dict(sessions=0,move_count=0,stop_count=0,low_requests=0,stop_wait_incomplete=False))
            (folder/"summary.json").write_text(json.dumps(s))
            return Mock(returncode=1)
        with patch.object(lab,'ROOT',self.root),patch.object(sys.stdin,'isatty',return_value=True), \
                patch.object(lab,"authorize",return_value="full"),patch.object(lab.subprocess,"run",side_effect=exit_before_first):
            frames,info=lab.station_session(dict(revision="r"),"ROBOT-C","visit","mock",0,live=True)
        self.assertEqual(frames,[])
        self.assertEqual(info["outcome"],"CANCELLED")
        self.assertIn("WINDOW_CLOSED",info["error"])


if __name__=="__main__":
    unittest.main()
