"""Offline safety and reachability tests. All coordinates are synthetic."""
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json
from types import SimpleNamespace
import numpy as np

from as2_agent.inspection import meeting85 as meeting
from as2_agent.inspection import door_arc85 as arcs
from as2_agent.inspection import recovery_advice85 as advice
from as2_agent.inspection import route_recovery85 as recovery


class DoorPlanning(unittest.TestCase):
    def test_trusted_outline_retains_pose_not_bad_translation(self):
        door=SimpleNamespace(width=.79,lock=dict(along_m=.023,depth_m=.214,width_m=.652,frames=4))
        evidence=dict(outside=49,before_ratio=.953,other_before=1.,after_ratio=.926)
        self.assertTrue(meeting.aligned_opening(door,evidence))
        for key,value in (("outside",8),("other_before",.63),("before_ratio",.70)):
            self.assertFalse(meeting.aligned_opening(door,dict(evidence,**{key:value})))
        for key,value in (("along_m",.18),("depth_m",.39),("frames",2),("width_m",.3)):
            bad=SimpleNamespace(width=door.width,lock=dict(door.lock,**{key:value}))
            self.assertFalse(meeting.aligned_opening(bad,evidence))

    def test_stationary_pose_uses_walls_outside_both_candidate_door_planes(self):
        door=SimpleNamespace(mid=np.zeros(2),out=np.array([1.,0.]),centre=np.array([.21,0.]))
        # Six echoes 37 cm from the surveyed plane are only 16 cm from
        # the live jamb. They cannot independently confirm either solution.
        world=np.array([[x,y] for x in (.37,.9,1.2) for y in np.arange(6)*.08])
        rec=meeting.registration(door,world,world,np.zeros(2),compare=door.centre)
        self.assertEqual(rec["outside"],12)
        self.assertTrue(rec["accepted"])
        rec=meeting.registration(door,world,world[:-1],np.zeros(2),compare=door.centre)
        self.assertFalse(rec["accepted"])

    def test_tangent_starts_on_actual_line_ends_at_camera(self):
        door=SimpleNamespace(mid=np.zeros(2),out=np.array([-1.,0.]))
        pose=np.array([-.72,.07,-.04])
        goal=np.array([1.21,-.65,-1.])
        path,k=arcs.inbound_path(door,pose,goal,.20)
        np.testing.assert_allclose(path[0],pose)
        np.testing.assert_allclose(path[-1],goal)
        self.assertAlmostEqual(path[1,0],.20)
        self.assertAlmostEqual(path[1,1],pose[1]+.92*np.tan(pose[2]))
        self.assertLess(k,0)
        self.assertLessEqual(abs(k),arcs.APPROACH_CURVATURE)
        self.assertIsNone(arcs.inbound_path(door,pose,goal,1.22))

    def test_curve_does_not_qualify_a_bearing_with_a_blocked_forward_probe(self):
        visit=SimpleNamespace(stations={"R":[1.5,-.42,-.45]},views=["C","R"],
                              grid=None,lo=None,beyond_m=.50)
        door=SimpleNamespace(mid=np.zeros(2),centre=np.zeros(2),out=np.array([-1.,0.]),
                             along=np.array([0.,1.]),width=.8,lock={"width_m":.8})
        live=SimpleNamespace(yaw=0.,relative=lambda xy:xy)
        pose=np.array([-.7,0.,0.])
        floor=np.array([[1.1,y] for y in np.linspace(-.15,.15,12)])
        with patch.object(arcs,"through_floor",return_value=floor), \
             patch.object(arcs,"sweep",return_value="CLEAR"), \
             patch.object(arcs,"corridor56",return_value=.48), \
             patch.object(arcs,"clear",side_effect=lambda grid,lo,path,w:len(path)>3):
            self.assertTrue(arcs.inbound_options(visit,door,pose,live,live))
            self.assertFalse(arcs.inbound_options(visit,door,pose,live,live,bearing=0.))

    def test_retry_checks_intermediate_bearing_before_collecting_new_scans(self):
        door=SimpleNamespace(mid=np.zeros(2),out=np.array([-1.,0.]),lock={"frames":3},
                             along=np.array([0.,1.]),heading=lambda pose: np.deg2rad(8.))
        visit=meeting.MeetingVisit.__new__(meeting.MeetingVisit)
        visit.reset()
        visit.views=meeting.MEETING_PATROL
        visit.anchor={"accepted":True}
        visit.state="BLOCKED"
        pose=np.array([-.85,.12,0.])
        for seq in range(3):
            visit.scans[seq]=dict(stamp_ns=seq,through_cells=50,through_span_m=.4,
                jambs_verified=True,entry85=dict(envelope_m=.42),forward_check="OFF_AXIS",
                state="BLOCKED",strip_hits=0)
        def check(*args,bearing):
            return {20:.46} if np.isclose(bearing,np.deg2rad(4.)) else {}
        with patch.object(arcs,"inbound_options",side_effect=check):
            self.assertFalse(visit.try_realign(door,pose))
            self.assertTrue(visit.retry_entry(door,None,pose,lambda:None))
        self.assertAlmostEqual(visit.aim_yaw,np.deg2rad(4.))
        self.assertFalse(visit.scans)
        self.assertEqual(visit.index,0)
        self.assertEqual(visit.state,"EXTERIOR")

    def test_no_curve_upgrade_without_three_matching_corridors(self):
        line=dict(envelope_m=.38,opening_m=.45,end=[.5,0.,0.],sill=[0.,0.])
        scans=[dict(forward85=line,bends85={20:.44,30:.43}) for _ in range(3)]
        self.assertEqual(meeting.crossing_line(scans)["bend_m"],.2)
        scans[1]["bends85"]={30:.44}
        self.assertEqual(meeting.crossing_line(scans)["bend_m"],.3)
        scans[-1]["bends85"]={}
        self.assertEqual(meeting.crossing_line(scans),line)

    def test_exit_forecast_keeps_all_reachable_goals_and_shortest_step(self):
        from as2_agent.inspection.route_recovery85 import forecast
        room=SimpleNamespace(exiting=True, index=0, grid=None,lo=None,door=None,
                             goals={"EXIT_LEFT":[0,0,0],"EXIT_RIGHT":[1,0,0]})
        arc=SimpleNamespace(path=np.array([[0.,0.,0.]]))
        with patch.object(arcs,'approach_arc',side_effect=lambda door,p,g: arc if p[0]<=-.05 else None), \
             patch('as2_agent.mapping.passage99.clear',return_value=True):
            result=forecast(np.zeros(3),np.ones(3),room,None,{})
        self.assertEqual(set(result),{"BACKUP"})
        self.assertEqual(result["BACKUP"]["leg_m"],.05)
        self.assertEqual(set(result["BACKUP"]["opened"]),set(room.goals))


    def test_normal_station_forecast_from_list_skips_spent_direction(self):
        def plan(start, goal, **options):
            if start[0] > -.1:
                raise ValueError("disconnected")
            return [start,goal]
        origins=[0.,0.,0.]
        steps=recovery.forecast(origins,[1.,0.,0.],None,plan,{})
        self.assertEqual(steps,{"BACKUP":dict(leg_m=.1,opened=["STATION"])})
        self.assertEqual(recovery.forecast(origins,[1.,0.,0.],None,plan,{"excluded":["BACKUP"]}),{})
        self.assertEqual(origins,[0.,0.,0.])

    def test_model_sees_current_ground_and_cannot_revive_a_revoked_step(self):
        with TemporaryDirectory() as root, patch.object(advice,"_views",return_value=[]):
            rank=advice.RecoveryAdvice(Path(root),"HOME",None)
            rank.since=0.
            point=SimpleNamespace(goal_xy=np.zeros(2),destination=np.zeros(2))
            checked={"BACKUP":dict(leg_m=.05,opened=["EXIT_LEFT"])}
            ground={"BACKUP":dict(recent_support=10)}
            def run(t):
                diag=dict(ground85=ground)
                rank.guide(point,None,np.zeros(3),t,1,diag,pose=np.zeros(3),
                           pair=(b'camera',None,None,t),stamp=t,route_only=True,
                           steps=lambda keys:checked,directions={"BACKUP":"CLEAR"})
                return diag
            run(3)
            req=json.loads((Path(root)/"recovery_request.json").read_text())
            self.assertEqual(req["ground"],ground)
            self.assertTrue(req["route_recovery"])
            (Path(root)/"recovery_reply.json").write_text(json.dumps(
                dict(id=req["id"],status="OK",choice="BACKUP")))
            checked.clear()
            self.assertNotIn("recovery_choice85",run(4))
            self.assertFalse(rank.stepping)

    def test_first_measured_step_finishes_without_a_second_departure(self):
        point=SimpleNamespace(epoch=8, destination=np.array([1.,0.]),remaining=[])
        retry=recovery.Retry(np.zeros(3),np.zeros(3),8,1.,None,mode="BACKUP",length=.05)
        def controller(r,*args,scene,travel):
            self.assertEqual(scene.departure85,"BACKUP")
            self.assertEqual(scene.reverse_limit85,.05)
            r["nav50"].update(mode="REPLAN_AFTER_BACKUP",completed_leg67=5)
            args[3]["phase"]="ROUTE_REPLAN_AFTER_BACKUP"
        station=SimpleNamespace(point_visit=point,meeting=SimpleNamespace(exiting=True),
            route_retry=retry,advice=None,obstacles=SimpleNamespace(complete=True),
            floor_fix85=lambda *a:True,hold=lambda d,p:d.update(phase=p),exit_unroutable={"EXIT_LEFT"},
            invalidate=lambda:setattr(station,"route_retry",None),exit_prompted=True,
            route80=SimpleNamespace(approach=controller,local=SimpleNamespace(back=True),side=SimpleNamespace(escaping=False)))
        diag={}
        with patch.object(recovery,"eligible",return_value=True), \
             patch.object(recovery,"project_fixed",return_value=SimpleNamespace()):
            station.turn_recovery=SimpleNamespace(fixed=None)
            result=recovery.step(station,dict(t_s=2.,mission78={},nav50={}),None,None,None,
                                 np.zeros(3),np.zeros(3),diag)
        self.assertIsNone(result)
        self.assertIsNone(station.route_retry)
        self.assertFalse(station.exit_unroutable)
        self.assertEqual(diag["phase"],"STATION_REPLAN")


if __name__ == "__main__":
    unittest.main()
