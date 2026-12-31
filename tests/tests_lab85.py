"""AS2 patrol integration. No physical SDK connection."""
import sys,unittest,tempfile,json,math
from pathlib import Path
from unittest.mock import Mock,patch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"core"),str(ROOT)]
import numpy as np
from tests57 import scanframe,settings
import tests50
from as2_agent.app.drive56 import verified
from as2_agent.inspection.station85 import Station, next_leg

class JointTeaching(unittest.TestCase):
    def setUp(self):
        import hashlib
        from types import SimpleNamespace
        from as2_agent.inspection.lab85 import make_station
        from place47 import atomic,rot
        self.a=np.array([[24,k] for k in range(-32,13) if k not in range(-21,-16)])
        self.b=np.array([[k,35] for k in range(-23,17) if k not in range(1,7)])
        self.fixed=np.unique(np.rint(np.vstack((self.a,self.b))@rot(.65).T+[30,42]),axis=0)
        rows=np.zeros((len(self.fixed),5),np.int32)
        rows[:,:2],rows[:,3]=self.fixed,10
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path=Path(tmp.name)/"as2_shared/lab/current.npz"
        path.parent.mkdir(parents=True)
        atomic(path,rows)
        self.args=SimpleNamespace(command="CART-C",station_mode="teach-turn",lab_scratch=Path(tmp.name),
            lab_data=dict(stations={},revision=hashlib.sha256(rows.tobytes()).hexdigest()))
        self.m=make_station(settings(),self.args)
        self.addCleanup(self.m.close)
        self.k=0

    def sample(self,angle,points,moving=False):
        self.k+=1
        r,g=scanframe(self.k,angle,"LOST")
        g.place_features=points
        if moving:g.twist=(0.,0.,.4)
        self.m.observe(r,[],b"jpeg",points=np.ones((5,3)))
        self.assertIsNone(self.m.inspect57(r,g,object()))
        # Drain the actual registration worker before the next simulated scan.
        self.m.pool.submit(lambda:None).result(timeout=5)
        return r["seek57"]

    def turn(self):
        for i in range(1,11):
            self.sample(i*np.pi/20,self.a,True)

    def test_two_linear_views_recover_original_heading(self):
        for _ in range(12):self.sample(0.,self.a)
        self.assertIsNone(self.m.outcome)
        self.turn()
        side=np.column_stack((self.b[:,1],-self.b[:,0]))
        for _ in range(35):
            self.sample(np.pi/2,side)
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"LOCATED")
        np.testing.assert_allclose(self.m.observed_pose,[1.5,2.1,.65],atol=.055)
        self.assertEqual(self.m.result()["multi_view85"]["reason"],"VERIFIED")

    def test_bad_initial_view_cannot_be_bypassed_by_single_fix(self):
        for _ in range(10):self.sample(0.,self.a+[13,0])
        self.turn()
        side=np.column_stack((self.b[:,1],-self.b[:,0]))
        with patch('as2_agent.inspection.station85.valid_pose',return_value=[1.5,2.1,.65+np.pi/2]):
            for _ in range(30):self.sample(np.pi/2,side)
        self.assertIsNone(self.m.outcome)
        self.assertIsNone(self.m.observed_pose)

    def test_teach_uses_only_requested_snapshot(self):
        from as2_agent.inspection.lab85 import make_station
        self.args.lab_data["revision"]="0"*64
        with self.assertRaises(ValueError):
            make_station(settings(),self.args)

    def test_no_repeated_wall_or_mirrored_room_fix(self):
        from as2_agent.localization.multiview85 import register_views
        for fixed,views in ((self.fixed,[self.a,self.a]),
                            (np.vstack((self.fixed,self.fixed+[150,0])),[self.a,self.b])):
            tf,info=register_views(fixed,views)
            self.assertIsNone(tf,info)
            self.assertIn(info["reason"],("LINEAR_GEOMETRY","AMBIGUOUS_POSE"))

    def test_latest_unmatched_batch_cancels_verified_pose(self):
        for _ in range(10):self.sample(0.,self.a)
        self.turn()
        side=np.column_stack((self.b[:,1],-self.b[:,0]))
        for _ in range(11):self.sample(np.pi/2,side)
        self.assertIsNotNone(self.m.last_pose)
        for _ in range(4):self.sample(np.pi/2,side+[-14,0])
        self.assertIsNone(self.m.last_pose)
        self.assertIsNone(self.m.outcome)

    def test_view_count_does_not_grow_while_steering_back_and_forth(self):
        for _ in range(10):self.sample(0.,self.a)
        for angle in [.1,.2,.1,.0]:
            for _ in range(6):self.sample(angle,self.a)
        self.assertEqual(len(self.m.multi.views),1)
        self.assertIsNone(self.m.observed_pose)

    def test_new_direction_keeps_the_earlier_wall_and_reports_locating(self):
        for _ in range(10):self.sample(0.,self.a)
        self.turn()
        side=np.column_stack((self.b[:,1],-self.b[:,0]))
        for _ in range(5):self.sample(np.pi/2,side)
        self.assertEqual(self.m.result()["phase"],"LOCATING")
        self.sample(np.pi/2+.1,side,True)
        for _ in range(5):self.sample(np.pi/2+.2,side)
        self.assertEqual(len(self.m.multi.views),2)
        np.testing.assert_array_equal(self.m.multi.views[1][1],self.b)

    def test_waiting_for_first_match_prompts_for_turn(self):
        import io
        from contextlib import redirect_stdout
        with redirect_stdout(io.StringIO()) as log:
            for _ in range(31):self.sample(0.,np.vstack((self.a,self.b)))
        self.assertIn("已保留 1 个方向",log.getvalue())
        self.assertIsNone(self.m.outcome)

    def test_contradictory_single_fix_does_not_write_joint_pose(self):
        for _ in range(10):self.sample(0.,self.a)
        self.turn()
        side=np.column_stack((self.b[:,1],-self.b[:,0]))
        with patch('as2_agent.inspection.station85.valid_pose',return_value=[-2,5,0]):
            for _ in range(15):self.sample(np.pi/2,side)
        self.assertEqual(self.m.outcome,"POSE_CONFLICT")
        self.assertIsNone(self.m.observed_pose)

    def test_sparse_view_is_not_outvoted_by_dense_one(self):
        from as2_agent.localization.multiview85 import register_views
        extra=np.array([[x,5] for x in range(-30,-16)])
        tf,info=register_views(self.fixed,[np.vstack((self.a,self.b)),extra])
        self.assertIsNone(tf)
        self.assertEqual(info["reason"],"VIEW_CONFLICT")


class PersonReviewTests(unittest.TestCase):
    def tick(self,k,tid=3,epoch=1,box=(0,323,117,590)):
        r=dict(seq=k,task=1,stamp_ns=k*100000000,path=dict(map47=dict(epoch=epoch)))
        row=dict(id=tid,confidence=.51,box=list(box),status="EDGE_CROP",review="SIDE_NEAR")
        self.check.update(r,[row],bytes([k]),np.array([k*.01,0.,k*.01]))
        return row

    def setUp(self):
        from concurrent.futures import Future
        from as2_agent.following.pedestrian_review import PersonReview
        self.future=Future()
        self.submit=Mock(return_value=self.future)
        self.check=PersonReview(self.submit)

    def test_five_consecutive_frames_one_job_and_no_reuse_after_gap(self):
        for k in range(1,5): self.tick(k)
        self.submit.assert_not_called()
        for k in range(5,10): row=self.tick(k)
        self.submit.assert_called_once()
        self.assertEqual([sample[1] for sample in self.submit.call_args.args[0]],
                         [bytes([i]) for i in range(1,6)])
        self.assertEqual(row["qwen_person"],"PENDING")
        self.future.set_result("STILL_PERSON")
        self.assertEqual(self.tick(10)["qwen_person"],"STILL_PERSON")
        self.assertNotIn("qwen_person",self.tick(12))
        self.assertNotIn("qwen_person",self.tick(13,tid=4))

    def test_station_retains_five_frames_without_reviewing_every_sparse_box(self):
        for k in range(1,11):
            r=dict(seq=k,task=1,stamp_ns=k*100000000,path=dict(map47=dict(epoch=1)),
                   mission78=dict(kind="station"))
            row=dict(id=3,confidence=.53,box=[415,389,546,510],
                     status="SPARSE" if k<10 else "MIXED_DEPTH")
            self.check.update(r,[row],bytes([k]),np.zeros(3))
            if k<10:
                self.submit.assert_not_called()
        self.submit.assert_called_once()
        self.assertEqual([s[1] for s in self.submit.call_args.args[0]],
                         [bytes([i]) for i in range(6,11)])
        self.assertEqual(row["qwen_person"],"PENDING")

    def test_station_measured_motion_is_updated_without_a_model_call(self):
        for k in range(1,7):
            r=dict(seq=k,task=1,stamp_ns=k*100000000,path=dict(map47=dict(epoch=1)),
                   mission78=dict(kind="station"))
            row=dict(id=4,status="OK",box=[200,220,460,700],x=1.+k*.07,y=0.,confidence=.85)
            self.check.update(r,[row],bytes([k]),np.zeros(3))
        self.submit.assert_not_called()
        self.assertEqual(row["motion_state"],"MOVING_PERSON")

    def test_never_relabel_a_replacement_or_use_an_old_answer(self):
        for k in range(1,6): self.tick(k)
        self.tick(6,box=(1220,300,1420,720))
        self.future.set_result("STATIC_OBJECT")
        self.assertNotIn("qwen_person",self.tick(7))
        self.assertNotIn("qwen_person",self.tick(8,epoch=2))

    def test_brief_confidence_dip_keeps_same_track_review_without_extra_jobs(self):
        for k in range(1,6):self.tick(k)
        r=dict(seq=6,task=1,stamp_ns=600000000,path=dict(map47=dict(epoch=1)))
        row=dict(id=3,confidence=.24,box=[0,323,117,590],status="EDGE_CROP")
        self.check.update(r,[row],b"jpeg",np.zeros(3))
        self.future.set_result("STATIC_OBJECT")
        self.assertEqual(self.tick(7).get("qwen_person"),"STATIC_OBJECT")
        self.submit.assert_called_once()

    def test_timeout_and_unavailable_do_not_block_new_samples(self):
        for k in range(1,27):self.tick(k)
        self.future.set_result("STATIC_OBJECT")
        self.assertNotEqual(self.tick(27).get("qwen_person"),"STATIC_OBJECT")
        self.assertEqual(self.check.requests,2)

    def test_temporal_prompt_has_ordered_images_and_motion(self):
        from as2_agent.following.pedestrian_review import review_clip
        import cv2
        model=Mock()
        model.reply.side_effect=["A","B","C","D","other"]
        clip=[(n*100000000,cv2.imencode(".jpg",np.full((1080,1920,3),n*30,np.uint8))[1].tobytes(),
               [0,323,117,590],np.array([n*.01,0.,n*.005])) for n in range(5)]
        for answer in ("MOVING_PERSON","STILL_PERSON","STATIC_OBJECT","UNSURE","UNSURE"):
            self.assertEqual(review_clip(model,clip),answer)
        images=model.reply.call_args.kwargs["images"]
        self.assertEqual([image.getpixel((10,10))[0] for image in images],[0,30,60,90,120])
        prompt=model.reply.call_args.args[0][0]["content"][-1]["text"]
        self.assertIn("0.40",prompt)
        self.assertIn("4.0",prompt)

    def test_metric_track_uses_only_the_measured_person_after_ego_motion(self):
        from as2_agent.following.pedestrian_review import track_motion
        from as2_agent.navigation.grid50 import rot
        for speed,expected in ((.70,"MOVING"),(0.,"STILL")):
            clip=[]
            for k in range(5):
                pose=np.array([k*.04,0.,k*.02])
                xy=(np.array([1.4+k*.1*speed,.1])-pose[:2])@rot(pose[2])
                clip.append((k*100000000,None,None,pose,xy))
            state,span=track_motion(clip)
            self.assertEqual(state,expected)
            self.assertAlmostEqual(span,.4*speed)
            clip[2]=(*clip[2][:4],None)
            self.assertEqual(track_motion(clip),(None,None))
            clip[2]=(*clip[2][:4],np.array([6.,1.]))
            self.assertEqual(track_motion(clip),(None,None))

    def test_measured_displacement_overrides_stationary_visual_answer(self):
        for k in range(1,7):
            row=dict(id=4,status="OK",box=[200,220,460,700],x=1.+k*.07,y=0.,confidence=.85)
            r=dict(seq=k,task=1,stamp_ns=k*100000000,path=dict(map47=dict(epoch=1)))
            if k==6:self.future.set_result("STILL_PERSON")
            self.check.update(r,[row],bytes([k]),np.zeros(3))
        self.assertEqual(row["qwen_person"],"STILL_PERSON")
        self.assertEqual(row["motion_state"],"MOVING_PERSON")
        self.assertAlmostEqual(row["person_displacement_m"],.28)

    def test_still_requires_ground_position_even_when_qwen_says_still(self):
        for k in range(1,6): self.tick(k)
        self.future.set_result("STILL_PERSON")
        row=self.tick(6)
        self.assertEqual(row["qwen_person"],"STILL_PERSON")
        self.assertEqual(row["motion_state"],"POSITION_UNKNOWN")
        self.assertNotIn("person_displacement_m",row)

    def test_turning_camera_and_visual_motion_cannot_move_a_fixed_torso(self):
        from as2_agent.navigation.grid50 import rot
        fixed=np.array([3.,.4])
        for k in range(1,8):
            pose=np.array([.03*k,.01*k,.02*k])
            x,y=(fixed-pose[:2])@rot(pose[2])
            row=dict(id=3,confidence=.85,box=[240+8*k,190+5*k,440+8*k,700],
                     status="OK",x=x,y=y)
            r=dict(seq=k,task=1,stamp_ns=k*100000000,path=dict(map47=dict(epoch=1)))
            if k==6:self.future.set_result("MOVING_PERSON")
            if k==7:row.update(status="TWO_LAYERS")
            self.check.update(r,[row],bytes([k]),pose)
            if k==6:
                self.assertEqual(row["qwen_person"],"MOVING_PERSON")
                self.assertEqual(row["motion_state"],"STILL_PERSON")
                self.assertEqual(row["person_displacement_m"],0.)
                self.assertEqual(row["person_odom_xy_m"],[3.,.4])
        self.assertEqual(row["motion_state"],"POSITION_UNKNOWN")

    def test_position_works_without_qwen_or_jpeg_and_resets_after_a_gap(self):
        from as2_agent.following.pedestrian_review import PersonReview
        review=PersonReview(None)
        for k in range(1,12):
            if k==6:continue
            row=dict(id=3,confidence=.85,box=[400,200,620,650],status="OK",x=3.,y=0.)
            r=dict(seq=k,task=1,stamp_ns=k*100000000,path=dict(map47=dict(epoch=1)))
            review.update(r,[row],None,np.zeros(3))
            if k in (5,11):
                self.assertEqual(row["motion_state"],"STILL_PERSON")
            else:
                self.assertNotEqual(row.get("motion_state"),"STILL_PERSON")
        self.assertEqual(review.requests,0)

    def test_slow_or_unstable_position_is_not_called_still_by_the_camera(self):
        for k in range(1,7):
            row=dict(id=3,confidence=.85,box=[400,200,620,650],status="OK",x=3.-.02*k,y=0.)
            r=dict(seq=k,task=1,stamp_ns=k*100000000,path=dict(map47=dict(epoch=1)))
            if k==6:self.future.set_result("STILL_PERSON")
            self.check.update(r,[row],bytes([k]),np.zeros(3))
        self.assertEqual(row["motion_state"],"POSITION_UNKNOWN")
        self.assertAlmostEqual(row["person_displacement_m"],.08)

class _VisitFixture:
    station_class=Station

    def point_mode(self,goal,*,max_forward=.30):
        from as2_agent.inspection.cart99 import CartFix
        fix=CartFix(self.m.pool,None)
        fix.index=object()
        fix.register=Mock(return_value=(np.zeros(3),"VERIFIED",dict(status="SUPPORT",votes=[0,1,2])))
        fix.correct=Mock(return_value=np.zeros(3))
        self.m.start_point_visit(fix,max_forward=max_forward)
        self.m.goal_pose=goal
        self.m.route=None
        self.m.planner=Mock(side_effect=lambda a,b:[a[:2],b[:2]])
        return fix

    def point_tick(self):
        p=self.tick(False)
        self.m.pool.submit(lambda:None).result(timeout=2)
        return p

    def point_actuator(self):
        from tests_mission78 import Missions
        harness=Missions()
        harness.setUp()
        harness.m=self.m
        harness.guard.reverse57=harness.guard.retrace58=harness.guard.side63=True
        def step(obstacle=None,configure=None):
            def with_ack(row,world):
                row["side_ack63"]=harness.guard.side_ack63
                (configure or harness.recovery_scan)(row,world)
            p=harness.feed(obstacle=obstacle,configure=with_ack,points=np.ones((5,3)))
            self.m.pool.submit(lambda:None).result(timeout=2)
            return p
        return harness,step

    def clipped_pillar(self,distance=1.027,side=1):
        from depth43 import TL
        row=dict(id=3,status="EDGE_CROP",confidence=.51,
                 box=[0,323,117,590] if side==1 else [1803,323,1920,590])
        a=np.deg2rad(side*40.)
        post=np.array([[distance*np.cos(a),distance*np.sin(a),h]
                       for h in np.linspace(-.10,.12,9)])+TL
        return row,np.vstack((self.station_people()[1],post))

    def setUp(self):
        self.h = tests50.Integration56()
        self.h.setUp()
        self.k = 0
        self.xy = [0.,0.,0.]
        self.m = self.station_class(settings(),"CART-C","visit",[.9,0.,0.],lambda a,b:[a[:2],b[:2]])
        self.addCleanup(self.m.close)
        self.m.route = [[0.,0.],[.9,0.]]

    def tick(self,located=True,reset=None,observations=None,raw=None,late=False):
        self.k += 1
        r,g=scanframe(self.k,0.,"LOST")
        g.points64=getattr(self,"scan",np.empty((0,5),np.int32))
        if reset:g.diag["map47"]["reset"]=reset
        r["detector_count"]=0
        r["strips57"]=dict(front=dict(clear=True))
        g.diag["odom30"]=r["path"]["odom30"]=self.xy[:]
        if late:r["station_query99"]="LATE"
        points=np.ones((5,3)) if raw is None else raw
        visual={}
        if getattr(self,"mock_box",False):
            r["detector_count"]=1
            visual=dict(pedestrians=[(1,None)],person_info=[dict(box=[500,100,1500,900],confidence=.98)])
        self.m.observe(r,[],b"jpeg",points=None if late else points,**visual)
        if observations:
            rows,cloud=observations
            self.m.people.rows=[row.copy() for row in rows]
            self.m.people.body=cloud
            r["detector_count"]=len(rows)
        with patch('as2_agent.inspection.station85.valid_pose',return_value=self.xy[:] if located else None):
            p=self.h.controller.step(r,g,search=self.m)
            self.m.constrain(r,p)
        if p["valid"]:
            p["t"]=self.h.t-.04
            self.assertTrue(verified(p,auto_search=True))
            self.assertFalse(verified(p))
        self.r=r
        return p

    def station_people(self,distance=2.,hole=False):
        from depth43 import TL
        rows=[dict(id=None,box=[673,385,710,492],confidence=.369,status="PROJECTION_DISAGREEMENT"),
              dict(id=None,box=[756,417,815,503],confidence=.321,status="SMALL"),
              dict(id=1,box=[1,42,360,753],confidence=.91,status="EDGE_CROP")]
        angles=np.deg2rad(np.arange(-90.,90.,.4))
        if hole: angles=angles[(angles<.25)|(angles>.4)]
        cloud=np.array([[distance*np.cos(a),distance*np.sin(a),h] for a in angles for h in (-.1,.1)])+TL
        return rows,cloud

    def turn_states(self):
        return [dict(t=1+i*.05,source_ns=1_000_000_000+i*50_000_000,mode=3,error=0,
                     position=[0.,0.,.31],heading=float(np.angle(np.exp(1j*(2.55+.075*i)))),
                     gyro=1.5,yaw=0.,speed=0.,vz=0.,roll=0.,pitch=0.,qnorm=1.)
                for i in range(21)]


def recovery_inputs():
    from types import SimpleNamespace
    from as2_agent.inspection.atlas_ui85 import PatrolLayer
    import cv2
    floor=np.ones((180,140),np.uint8)
    wall=np.zeros_like(floor)
    wall[72:110,49]=1
    snap=SimpleNamespace(revision="lab",lo=[-90,-70],floor=floor,walls=wall,
                         occupied=np.zeros_like(wall),data={"zones":{"MEETING":{"door":[]}}})
    jpeg=cv2.imencode(".jpg",np.full((120,180,3),111,np.uint8))[1].tobytes()
    return PatrolLayer(snap,[3.,0.]),jpeg


class RecoveryAdviceTests(unittest.TestCase):
    def setUp(self):
        from as2_agent.inspection.recovery_advice85 import RecoveryAdvice
        from as2_agent.navigation.grid50 import Scene,N
        from types import SimpleNamespace
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.scene=Scene(np.zeros((N,N),bool),np.ones((N,N),bool))
        atlas,self.jpeg=recovery_inputs()
        self.advice=RecoveryAdvice(self.folder,"HOME",atlas)
        self.point=SimpleNamespace(destination=np.array([3.,0.]),target=np.array([2.,0.]),range_m=2.,
                                   goal_xy=np.array([3.,0.]),remaining=[[0.,0.],[2.,0.]])
        self.diag={}

    def block(self):
        for i in range(26):
            self.advice.observe(i*.1, "ROUTE_BLOCKED_ENTRY", "MAP_GAP", np.zeros(3))

    def guide(self,t=2.6,epoch=1,**kwargs):
        stamp=kwargs.pop("stamp",round(t*10**9))
        return self.advice.guide(self.point,self.scene,np.zeros(3),t,epoch,self.diag,
                                 pose=np.zeros(3),pair=(self.jpeg,None,None,stamp),stamp=stamp,**kwargs)

    def test_switching_to_door_lane_invalidates_an_ordinary_reply(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        self.guide()
        answer(self.folder,Mock(reply=Mock(return_value='{"choice":"RIGHT"}')))
        self.assertFalse(self.guide(3.,lane=(np.array([.7,0.]),0.,.65)))
        self.assertEqual(self.diag["advice85"]["status"],"STALE")

    def test_persistent_grid_overlap_is_counted_and_can_request_advice(self):
        from as2_agent.agent.memory import BLOCKED
        self.assertIn("ROUTE_OVERLAP",BLOCKED)
        for i in range(25):
            self.advice.observe(i*.1,"ROUTE_OVERLAP","MAP_GAP",np.zeros(3))
        self.guide()
        self.assertEqual(self.advice.events[-1]["status"],"REQUESTED")
        self.assertEqual(self.advice.events[-1]["failures"]["ROUTE_OVERLAP"],25)

    def test_only_rechecked_short_steps_can_be_selected(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        option=dict(leg_m=.08,width_m=.55,remaining_m=1.2,turn_deg=0.)
        probe=Mock(return_value={"SHIFT_RIGHT":option})
        self.guide(steps=probe)
        self.assertIn("SHIFT_RIGHT",self.advice.events[-1]["options"])
        answer(self.folder,Mock(reply=Mock(return_value='{"choice":"SHIFT_RIGHT"}')))
        probe.return_value={}
        self.assertFalse(self.guide(3.,steps=probe))
        self.assertEqual(self.diag["advice85"]["status"],"REJECTED_BY_SCAN")
        self.assertNotIn("recovery_step85",self.diag)
        self.assertEqual(probe.call_count,2)
        np.testing.assert_equal(self.point.target,[2.,0.])

    def test_checked_translation_never_overwrites_station_or_guide(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        probe=Mock(return_value={"BACKUP":dict(leg_m=.1,width_m=.5,remaining_m=1.,turn_deg=0.)})
        self.guide(steps=probe)
        answer(self.folder,Mock(reply=Mock(return_value='{"choice":"BACKUP"}')))
        self.assertFalse(self.guide(2.7,stamp=2600000000,steps=probe))
        self.assertNotIn("recovery_step85",self.diag)
        self.assertTrue(self.guide(3.,steps=probe))
        self.assertEqual(self.diag["recovery_step85"],"BACKUP")
        np.testing.assert_equal(self.point.target,[2.,0.])
        np.testing.assert_equal(self.point.destination,[3.,0.])

    def test_door_advice_requires_lane_and_rechecks_before_selection(self):
        from as2_agent.inspection.recovery_advice85 import answer
        from path6 import MID
        self.scene.openings85=Mock(occupied63=np.zeros((2*MID+1,2*MID+1),bool),
                                   warning63=np.zeros((2*MID+1,2*MID+1),bool))
        self.block()
        self.diag["reverse_limit85"]=dict(leg=1317,back_m=.097,limit_m=.2,elapsed_s=5.)
        def guide(t,stamp=42):
            return self.advice.guide(self.point,self.scene,np.zeros(3),t,1,self.diag,pose=np.zeros(3),
                    pair=(self.jpeg,None,None,stamp),stamp=stamp,lane=(np.array([.52,0.]),0.,.54))
        self.assertFalse(guide(2.6))
        payload=json.loads((self.folder/"recovery_request.json").read_text())
        self.assertAlmostEqual(payload["retreat"]["back_m"],.097)
        self.assertEqual(set(payload["options"]),{"LEFT","RIGHT"})
        for xy in self.advice.pending[1].values():
            self.assertLessEqual(abs(xy[1]),.06)
            self.assertAlmostEqual(xy[0],.52)
        model=Mock()
        model.reply.return_value='{"choice":"LEFT"}'
        answer(self.folder,model)
        self.assertFalse(guide(2.9))
        self.assertIsNotNone(self.advice.pending)
        self.scene.openings85.occupied63[MID+9,MID]=True
        self.assertFalse(guide(3.,stamp=43))
        self.assertEqual(self.advice.events[-1]["status"],"REJECTED_BY_SCAN")

    def test_held_detour_gets_a_fresh_review_without_selecting_it(self):
        from as2_agent.inspection.recovery_advice85 import answer, StallReview
        self.block()
        self.guide()
        model=Mock(reply=Mock(return_value='{"choice":"HOLD"}'))
        answer(self.folder,model)
        self.assertFalse(self.guide(3.))
        self.assertIsNone(self.advice.active)
        stall=StallReview(self.folder,"MEETING-C",can_defer=False)
        def tick(t):
            diag=dict(held_detour85=self.advice.held)
            return stall.update(t,"ROUTE_OVERLAP",[0.,0.,0.],1,[0.,0.,0.],diag,outside=False)
        tick(3.)
        tick(9.2)
        request=json.loads((self.folder/"stall_request.json").read_text())
        self.assertIn("RECHECK_DETOUR",request["options"])
        self.assertNotIn("STOP",request["options"])
        self.assertIn("RIGHT",request["held_detour"]["options"])
        reply={"id":request["id"],"choice":"RECHECK_DETOUR"}
        (self.folder/"stall_reply.json").write_text(json.dumps(reply))
        self.assertEqual(tick(9.4),"RECHECK_DETOUR")
        self.advice.recheck_held(9.4)
        self.assertFalse(self.guide(9.5,stamp=2600000000))
        self.assertIsNone(self.advice.pending)
        self.assertFalse(self.guide(9.6))
        job=json.loads((self.folder/"recovery_request.json").read_text())
        self.assertGreater(job["scan_ns"],2600000000)
        self.assertEqual(job["previous_hold"]["choice"],"HOLD")
        answer(self.folder,model)
        self.assertFalse(self.guide(10.))
        self.assertIsNone(self.advice.active)
        tick(10.)
        tick(16.2)
        self.assertEqual(stall.events[-1]["options"],["WAIT","STOP"])

    def test_only_matching_observed_detours_are_given_to_qwen(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        self.assertFalse(self.guide())
        request = json.loads((self.folder/"recovery_request.json").read_text())
        model = Mock()
        model.reply.return_value = '{"choice":"HOLD"}'
        history = [[request["pose_m_rad"], "LEFT", "SCAN_BLOCKED"], [[3., 4., 1.], "RIGHT", "REACHED"]]
        answer(self.folder, model, history=history)
        text = model.reply.call_args.args[0][-1]["content"][-1]["text"]
        self.assertEqual(json.loads(text)["prior_detours"], {"LEFT": {"SCAN_BLOCKED": 1}})
        self.assertFalse(self.guide(3.))
        np.testing.assert_allclose(self.point.target, [2., 0.])

    def test_only_local_model_can_rank_current_passable_legs(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.assertFalse(self.guide(0.))
        self.assertFalse(list(self.folder.iterdir()))
        self.block()
        self.assertFalse(self.guide())
        model=Mock()
        model.reply.return_value='{"choice":"LEFT"}'
        answer(self.folder,model)
        model.reply.assert_called_once()
        self.assertEqual(len(model.reply.call_args.kwargs["images"]),3)
        self.assertEqual(model.reply.call_args.kwargs["images"][2].size,(180,120))
        self.assertNotIn("frames_b64",str(self.advice.events))
        self.assertIn("MAP_GAP",str(model.reply.call_args))
        self.assertTrue(self.guide(3.))
        self.assertGreater(self.point.target[1],0.)
        np.testing.assert_equal(self.point.destination,[3.,0.])
        self.assertFalse(self.guide(3.1,epoch=2))

    def test_stale_or_unlisted_advice_cannot_start_a_leg(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        self.assertFalse(self.guide())
        answer(self.folder,Mock(reply=Mock(return_value='{"choice":"BACKUP","speed":1}')))
        self.assertFalse(self.guide(3.))
        np.testing.assert_equal(self.point.target,[2.,0.])

    def test_detour_prompt_and_invalid_reply_use_actual_options(self):
        from as2_agent.inspection.recovery_advice85 import answer
        from as2_agent.agent.task_loop import TaskLoop
        self.block()
        self.guide()
        model=Mock(reply=Mock(return_value='{"choice":"BACKUP"}'))
        loop=TaskLoop(model,"返回固定点",[],True)
        loop.path=self.folder/"decisions.jsonl"
        answer(self.folder,model,loop=loop)
        prompt=model.reply.call_args.args[0][0]["content"]
        self.assertIn("LEFT",prompt)
        self.assertNotIn("BACKUP",prompt)
        self.assertIn('{"choice":"LEFT"}',prompt)
        self.assertIn('{"choice":"HOLD"}',prompt)
        self.assertFalse(self.guide(3.))
        row=json.loads(loop.path.read_text())
        self.assertEqual(row["raw_reply"],'{"choice":"BACKUP"}')
        self.assertEqual(row["error"],"NOT_OFFERED")
        self.assertNotIn("raw_reply",loop.events[-1])
        self.assertEqual(self.diag["advice85"]["reason"],"NOT_OFFERED")

    def test_rescan_rejects_new_obstacle_and_outdated_response(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        self.guide()
        answer(self.folder,Mock(reply=Mock(return_value='{"choice":"LEFT"}')))
        self.scene.hits=np.array([[.3,.19]])
        self.assertFalse(self.guide(3.))
        self.scene.hits=np.empty((0,2))
        self.assertFalse(self.guide(3.1))
        np.testing.assert_equal(self.point.target,[2.,0.])

    def test_worker_handles_late_unavailable_and_superseded_requests(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        self.guide()
        answer(self.folder,Mock(reply=Mock(return_value='{"choice":"RIGHT"}')))
        self.assertFalse(self.guide(30.))
        self.assertEqual(self.diag["advice85"]["status"],"STALE")
        self.block()
        self.guide()
        self.assertFalse(self.guide(3.))
        answer(self.folder,Mock(reply=Mock(side_effect=RuntimeError("offline"))))
        self.assertFalse(self.guide(4.))
        self.assertEqual(self.diag["advice85"]["status"],"UNAVAILABLE")

    def test_recovery_observes_actual_motion_and_remembers_failed_side(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        self.guide()
        model=Mock(reply=Mock(return_value='{"choice":"LEFT"}'))
        answer(self.folder,model)
        self.assertTrue(self.guide(3.))
        self.advice.guide(self.point,self.scene,np.array([.09,0.,.16]),3.3,1,self.diag,
                          pose=np.array([.09,0.,.16]),pair=(self.jpeg,None,None,46),stamp=46)
        self.advice.observe(3.4,"ROUTE_WAIT_COLLISION","REAR_RETURN",np.zeros(3))
        self.guide(5.6)
        job=json.loads((self.folder/"recovery_request.json").read_text())
        self.assertNotIn("LEFT",job["options"])
        self.assertEqual(job["memory"][-1]["net_m"],.09)
        self.assertEqual(job["memory"][-1]["reason"],"ROUTE_WAIT_COLLISION")

    def test_no_advice_with_wrong_camera_stamp(self):
        self.block()
        self.advice.guide(self.point,self.scene,np.zeros(3),2.6,1,self.diag,
                          pose=np.zeros(3),pair=(self.jpeg,None,None,41),stamp=42)
        self.assertFalse(list(self.folder.iterdir()))
        self.assertEqual(self.advice.audit()["events"],{"MISSING_CAMERA":1})

    def test_station_requests_direction_even_without_verified_options(self):
        from as2_agent.inspection.recovery_advice85 import answer
        from as2_agent.navigation.grid50 import Scene,N
        self.scene=Scene(np.zeros((N,N),bool),np.zeros((N,N),bool))
        self.block()
        reports=dict(SHIFT_LEFT="SIDE_SCAN",SHIFT_RIGHT="SIDE_GROUND",
                     FORWARD="NO_NEW_EXIT",BACKUP="RECENT_GAP")
        def guide(t):
            directions={}
            def steps(keys):
                directions.update({key:reports[key] for key in keys})
                self.diag["ground85"]={"SHIFT_RIGHT":dict(required=51,recent_support=45,carried_support=14)}
                return {}
            return self.guide(t,steps=steps,directions=directions)
        self.assertFalse(guide(2.6))
        model=Mock(reply=Mock(return_value='{"choice":"SHIFT_RIGHT"}'))
        answer(self.folder,model)
        request=json.loads(model.reply.call_args.args[0][-1]["content"][-1]["text"])
        self.assertEqual(request["options"],{})
        self.assertEqual(request["directions"],reports)
        self.assertEqual(request["ground"]["SHIFT_RIGHT"]["recent_support"],45)
        self.assertEqual(request["ground"]["SHIFT_RIGHT"]["carried_support"],14)
        self.assertEqual(set(request["recheck"]),set(reports))
        for reason in ("SIDE_GROUND","RECENT_GAP","COLLISION"):
            self.assertIn(reason,model.reply.call_args.args[0][0]["content"])
        self.assertFalse(guide(2.6))  # Identical sensor timestamp.
        self.assertIsNotNone(self.advice.pending)
        reports["SHIFT_RIGHT"]="SIDE_OCCUPIED"
        self.assertFalse(guide(3.))
        self.assertIsNone(self.advice.active)
        self.assertNotIn("recovery_step85",self.diag)
        self.assertEqual(self.advice.events[-1]["reason"],"SIDE_OCCUPIED")
        self.assertFalse(guide(4.1))
        again=json.loads((self.folder/"recovery_request.json").read_text())
        self.assertEqual(again["memory"][-1]["reason"],"SIDE_OCCUPIED")
        self.assertNotIn("SHIFT_RIGHT",again["recheck"])
        self.assertIn("BACKUP",again["recheck"])

    def test_recheck_needs_new_controller_proof_before_selection(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        self.guide(steps=lambda keys:{},directions={"BACKUP":"RECENT_GAP"})
        answer(self.folder,Mock(reply=Mock(return_value='{"choice":"BACKUP"}')))
        proof=dict(leg_m=.1,probe_m=.12,opened=["right"],width_m=.5,remaining_m=1.,turn_deg=0.)
        self.assertTrue(self.guide(3.,steps=lambda keys:{"BACKUP":proof},directions={"BACKUP":"CLEAR"}))
        self.assertEqual(self.diag["recovery_step85"],"BACKUP")
        self.assertEqual(self.advice.events[-1]["status"],"SELECTED")

    def test_unknown_floor_offers_no_candidate(self):
        from as2_agent.navigation.grid50 import Scene,N
        self.scene=Scene(np.zeros((N,N),bool),np.zeros((N,N),bool))
        self.block()
        self.assertFalse(self.guide())
        self.assertFalse(list(self.folder.iterdir()))
        self.assertEqual(self.advice.audit()["events"],{"NO_VERIFIED_OPTION":1})

    def test_missing_direction_reply_does_not_starve_task_review(self):
        from as2_agent.inspection.recovery_advice85 import StallReview
        self.advice.stall=StallReview(self.folder,"HOME",can_defer=False)
        self.block()
        self.guide()
        self.assertIsNotNone(self.advice.pending)
        self.assertFalse(self.guide(30.))
        self.advice.observe(30.,"ROUTE_OVERLAP","MAP_GAP",np.zeros(3))
        self.assertFalse(self.guide(33.))
        self.assertIsNone(self.advice.pending)

    def test_advice_first_stop_reason_does_not_count_an_inference(self):
        a=self.advice
        for i,expected in enumerate(("PROTECTED_AREA","NO_FLOOR_FIX","WAIT_STILL","NOT_RANKABLE")):
            diag={} if i>1 else {"advice_gate85":expected}
            a.observe(i*.1,"TURN_BLOCKED" if i==3 else "ROUTE_NO_ROUTE",None,
                      [.1 if i==2 else 0,0,0],diag=diag)
            self.assertEqual(diag["advice_gate85"],expected)
        self.assertEqual(a.audit()["events"],{})
        self.assertEqual(sum(a.audit()["blocked_frames"].values()),4)
        self.assertEqual(a.events,[])

    def test_request_and_model_return_have_separate_counters_and_memory(self):
        from as2_agent.inspection.recovery_advice85 import answer
        self.block()
        self.advice.feedback=[dict(choice="LEFT",reason="SCAN_BLOCKED")]
        self.guide()
        self.assertEqual(self.advice.audit()["events"],{"REQUESTED":1})
        model=Mock()
        model.reply.return_value='{"choice":"HOLD"}'
        answer(self.folder,model)
        context=json.loads(model.reply.call_args.args[0][-1]["content"][-1]["text"])
        self.assertEqual(context["memory"],self.advice.feedback)
        self.assertIn("ROUTE_BLOCKED_ENTRY",context["failures"])
        self.guide(3.)
        self.assertEqual(self.advice.audit()["events"],{"REQUESTED":1,"MODEL_RETURNED":1,
                                                        "WITH_FEEDBACK":1,"HOLD":1})
        self.advice.reset()
        self.assertEqual(self.advice.audit()["events"]["REQUESTED"],1)

class Visit(_VisitFixture,unittest.TestCase):
    def test_station_cue_before_first_map_and_when_scans_resume(self):
        from as2_agent.navigation.field56 import cue
        from tests43 import missing
        self.point_mode([.9,0.,0.])
        for station in ("MEETING-C","CART-C","ROBOT-C","EXT-A-C","HOME"):
            self.m.label=station
            self.k+=1
            row=missing(self.k,None)
            self.m.observe(row,[],b"jpeg")
            p=self.h.controller.step(row,None,failure="NO_MAP",search=self.m)
            self.m.constrain(row,p)
            row["follow6"]=p
            self.assertNotIn("seek57",row)
            tag,text=cue(row,{})
            self.assertEqual(tag,station+" / NO_MAP")
            self.assertIn("等待地图",text)
            self.assertNotIn("seek57",row)
            self.assertFalse(p["valid"])
            self.assertEqual(p["cmd"],[0.,0.,0.])
            self.assertIsNone(self.m.outcome)
        p=self.point_tick()
        self.r["follow6"]=p
        self.assertIn("seek57",self.r)
        self.assertNotIn("NO_MAP",cue(self.r,{})[0])

    def test_all_stations_and_home_do_not_start_person_detector(self):
        from as2_agent.app import preview50
        from types import SimpleNamespace
        from as2_agent.inspection.semantic85 import STATIONS
        for label in (*STATIONS,"HOME"):
            scope={"CART-C":"cart_auto","HOME":"return_home"}.get(label)
            args=SimpleNamespace(audit_report=None,ui_test=False,check=False,interface="test",
                max_forward=.30,command=label,mission="station",station_mode="visit",
                lab_scope=scope,live=True,device="cpu",imgsz=640)
            with patch.object(preview50,"parse",return_value=args),patch('as2_agent.inspection.lab85.prepare_child'), \
                 patch.object(preview50.host43,"pci_fault",return_value=False), \
                 patch.object(preview50,"vision_for",side_effect=AssertionError("YOLO")), \
                 patch.object(preview50,"session",return_value=0) as launch:
                self.assertEqual(preview50.main(),0)
                self.assertIsNone(launch.call_args.args[2])

    def test_station_sensor_pair_without_detector(self):
        import io,os,time,cv2
        from as2_agent.app import preview50
        # Exercise the live capture path with in-memory inputs and no SDK.
        args="preview50 --live --auto-follow --auto-search --search-step --mission find --command 椅子".split()
        with patch.object(sys,"argv",args), patch.object(sys.stdin,"isatty",return_value=True), \
             patch.dict(os.environ,DISPLAY=":0"), patch('as2_agent.app.preview50.Window'), \
             patch('as2_agent.inspection.lab85.make_station',return_value=self.m), tempfile.TemporaryDirectory() as tmp:
            a=preview50.parse()
            a.mission,a.command,a.station_mode="station","ROBOT-C","visit"
            self.m.label=a.command
            panel=Mock(screen={},displayed=None)
            panel.push.return_value=dict(why="WAIT")
            tap=preview50.Tap(a,settings(),None,None,panel,io.StringIO(),Path(tmp))
            tap.window=None
            tap.input=lambda: None
            image=cv2.imencode(".jpg",np.zeros((1080,1920,3),np.uint8))[1].tobytes()
            cloud=np.ones((5,3))
            try:
                r,g=scanframe(1,0.,"LOST")
                g.points64=np.empty((0,5),np.int32)
                g.diag["evidence19"].update(max_points=0,clusters=[])
                t=time.monotonic()-.02
                with patch('as2_agent.app.preview50.latest',return_value=(1,t,t,r["stamp_ns"],image,b"cdr")), \
                     patch('as2_agent.app.preview50.xyz',return_value=cloud), \
                     patch.object(tap.perception,"frame",return_value=g) as build:
                    tap.poll({},t-1,t+10.)
                self.assertEqual(build.call_args.args[3],())
                self.assertEqual(self.m.pair[0],image)
                self.assertIs(self.m.pair[1],cloud)
                self.assertEqual(self.m.excluded,())
                panel.push.assert_called_once()
            finally:
                tap.close47()

    def test_visit_unconfirmed_lidar_returns_cannot_force_braking_or_retreat(self):
        self.point_mode([2.,0.,0.])
        for _ in range(17):p=self.point_tick()
        self.assertTrue(p["valid"])
        self.assertEqual(self.m.result()["obstacle_source"],"LIDAR")
        proof=p["proof57"]["mission80"]
        self.assertEqual(proof["lidar85"]["stamp"],self.r["stamp_ns"])
        proof["lidar85"]["stamp"]-=1
        self.assertFalse(verified(p,auto_search=True))
        cluster=np.array([[530,y,h,h+350,1] for y in (-8,0,8) for h in range(-70,140,20)],np.int32)
        drops=np.array([[393,y,-410,-96,-1] for y in (-4,0,4)],np.int32)
        for self.scan in (cluster,drops,None):
            p=self.point_tick()
            self.assertGreater(p["cmd"][0],0.,self.r["seek57"])
            self.assertTrue(verified(p,auto_search=True))
            self.assertEqual(self.r["mission78"]["lidar85"]["confirmed_cells"],0)

    def test_other_station_legs_use_only_lidar_for_route_clearance(self):
        from as2_agent.inspection.semantic85 import ZONES
        self.mock_box=True
        for zone in ZONES:
            with self.subTest(zone=zone):
                self.m.label=zone+"-C"
                for _ in range(14):
                    p=self.tick()
                self.assertGreater(p["cmd"][0],0.,self.r["seek57"])
                self.assertEqual(p["proof57"]["obstacle_source"],"LIDAR")
                self.assertEqual(p["proof57"]["detectors"],1)
                self.assertNotIn("people",p["proof57"]["mission80"])
                self.assertEqual(self.m.excluded,())
        self.mock_box=False
        self.scan=np.array([[560,0,z,z+350,1] for z in range(-50,150,20)],np.int32)
        self.assertGreater(self.tick()["cmd"][0],0.)

    def test_home_ignores_visual_boxes_and_keeps_original_pair(self):
        self.m.label="HOME"
        self.point_mode([2.,0.,0.])
        self.mock_box=True
        with patch("tests_visual85.People.observe",side_effect=AssertionError("visual association")), \
             patch("tests_visual85.People.clearance",side_effect=AssertionError("visual stop")):
            for _ in range(17):p=self.point_tick()
        self.assertGreater(p["cmd"][0],0.,self.r["seek57"])
        self.assertEqual(self.m.pair[0],b"jpeg")
        self.assertEqual(self.r["mission78"]["people"],[])
        self.assertEqual(self.m.excluded,())
        self.assertEqual(self.m.result()["obstacle_source"],"LIDAR")

    def test_station_turn_ignores_unconfirmed_front_corner_returns(self):
        self.xy[0]=.89
        self.m.goal_pose=[.90,0.,-.60]
        for _ in range(12):p=self.tick()
        self.scan=np.array([[457,-43,z,z+310,1] for z in range(80,100)],np.int32)
        p=self.tick()
        self.assertEqual(p["action57"],"SCAN")
        self.assertLess(p["cmd"][2],0.)

    def test_station_confirmed_obstacle_still_blocks_the_body_sweep(self):
        from as2_agent.navigation.grid50 import Scene,N,M
        from as2_agent.navigation.recovery57 import assess,straight
        from as2_agent.inspection.visit_scan85 import VisitScan
        from path6 import MID
        r,g=scanframe(500,0.,"LOST")
        r["mission78"]={}
        g.occupied[MID+11,MID]=True
        occ=np.zeros((N,N),bool)
        occ[M+11,M]=True
        scene=Scene(occ,np.ones_like(occ))
        bound=VisitScan().bind(r,g,scene)
        self.assertEqual(assess(bound,straight(bound,.3)),"COLLISION")
        self.assertEqual(r["mission78"]["lidar85"]["confirmed_cells"],1)

    def test_visit_scan_rejects_mixed_stamp_and_missing_map(self):
        from as2_agent.inspection.visit_scan85 import VisitScan
        from as2_agent.navigation.grid50 import Scene,N
        layer=VisitScan()
        scene=Scene(np.zeros((N,N),bool),np.ones((N,N),bool))
        r,g=scanframe(500,0.,"LOST")
        r["mission78"]={}
        g.points64=np.empty((0,5),np.int32)
        self.assertIsNotNone(layer.bind(r,g,scene))
        g.diag["scan_ns"]+=1
        self.assertIsNone(layer.bind(r,g,scene))
        self.assertFalse(layer.clearance(r,{},[0.,0.,.18],"station",reach=0.))
        g.diag["scan_ns"]=r["stamp_ns"]
        for bad in (None,np.ones((8,3),bool),np.full(g.occupied.shape,np.nan)):
            g.occupied=bad
            self.assertIsNone(layer.bind(r,g,scene))

    def test_point_approach_uses_one_fix_and_one_route_beyond_80cm(self):
        fix=self.point_mode([4.,0.,0.])
        for _ in range(14):p=self.point_tick()
        self.assertTrue(p["valid"],(p,self.r["seek57"]))
        self.assertEqual(p["action57"],"APPROACH")
        fix.correct.side_effect=AssertionError("unexpected scan-to-map registration")
        for i in range(1,46):
            self.xy[0]=i*.025
            p=self.point_tick()
            self.assertTrue(p["valid"],(i,p,self.r["seek57"]))
        self.assertEqual(fix.register.call_count,1)
        self.assertEqual(self.m.planner.call_count,1)
        self.assertEqual(self.r["seek57"]["cart99"],"ROUTE_ODOMETRY")
        p["proof57"]["mission80"]["point85"][0]+=1
        self.assertFalse(verified(p,auto_search=True))

    def test_point_offset_generates_curve_and_reset_requires_new_fix(self):
        fix=self.point_mode([2.,.32,0.])
        for _ in range(16):p=self.point_tick()
        self.assertTrue(p["valid"],(p,self.r["seek57"]))
        self.assertGreater(p["cmd"][0],0.)
        self.assertGreater(p["cmd"][2],0.)
        self.assertFalse(self.tick(False,reset="ODOM_BREAK")["valid"])
        self.assertIsNone(self.m.outcome)
        self.assertEqual(self.m.phase,"RELOCALIZING")
        self.assertIsNone(self.m.route)
        self.assertIsNone(self.m.last_pose)
        self.assertIsNone(fix.predictor.fix)
        self.assertFalse(self.m.allowed)
        self.assertFalse(self.m.samples)
        self.assertIsNone(self.m.point_visit.origin)
        self.assertEqual(fix.register.call_count,1)
        self.xy=[3.,4.,.45]
        fix.correct.return_value=np.array([.6,.1,0.])
        fix.register.return_value=(np.array([.6,.1,0.]),"VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        for _ in range(3):
            self.assertFalse(self.point_tick()["valid"])
        for _ in range(18):p=self.point_tick()
        self.assertTrue(p["valid"],(p,self.r["seek57"]))
        self.assertEqual(fix.register.call_count,2)
        self.assertTrue(all(frame["local_seed"] is None for frame in fix.register.call_args.args[0]))
        self.assertEqual(self.m.planner.call_count,2)
        self.m.planner.assert_called_with([.6,.1,0.],[2.,.32,0.])
        self.assertEqual(self.m.result()["cart99"]["recoveries"],1)
        np.testing.assert_allclose(self.m.point_visit.origin,self.xy)

    def test_point_open_leg_cruises_at_one_metre_and_tapers_at_arrival(self):
        self.point_mode([1.2,0.,0.])
        for _ in range(30):
            p=self.point_tick()
        self.assertGreaterEqual(p["cmd"][0],.29)
        self.assertTrue(verified(p,auto_search=True))
        for i in range(1,30):
            self.xy[0]=i*.03
            p=self.point_tick()
            self.assertTrue(verified(p,auto_search=True),i)
        # At 33 cm the approach is still moving but already tapered.
        self.assertGreater(p["cmd"][0],0.)
        self.assertLess(p["cmd"][0],.14)
        self.xy[0]=.91
        self.assertEqual(self.point_tick()["cmd"],[0.,0.,0.])
        self.assertEqual(self.m.phase,"STATION_SETTLE")

    def test_point_gentle_bend_does_not_scale_down_to_a_shuffle(self):
        self.point_mode([2.3,.52,0.])
        for _ in range(30):
            p=self.point_tick()
        self.assertTrue(verified(p,auto_search=True))
        self.assertGreater(p["cmd"][0],.24)
        self.assertGreater(p["cmd"][2],0)
        self.assertLessEqual(p["cmd"][2],.18)

    def test_station_drive_yaw_limit_agrees_with_checked_plan(self):
        from copy import deepcopy
        from as2_agent.navigation.nav50 import approach_command

        self.point_mode([.7,-.23,0.])
        for _ in range(24):
            p=self.point_tick()
        self.assertTrue(verified(p,auto_search=True))
        self.assertEqual(p["action57"],"APPROACH")
        self.assertLess(p["cmd"][2],-.18)
        self.assertGreaterEqual(p["cmd"][2],-.30)
        self.assertEqual(p["cmd"],p["proof57"]["cmd"])
        for sign in (-1.,1.):
            self.assertEqual(approach_command(.24,sign*.36,.30,point_goal=True),(.2,sign*.30))
            # Approaching a detected object keeps its own speed profile.
            self.assertEqual(approach_command(.24,sign*.36,.30),(.12,sign*.18))
            for rate,ok in ((.30,True),(.301,False)):
                q=deepcopy(p)
                q["cmd"]=q["checked"]=q["proof57"]["cmd"]=[.22,0.,sign*rate]
                self.assertEqual(verified(q,auto_search=True),ok)
        # Low forward speed is still limited by the checked turning radius.
        self.assertAlmostEqual(approach_command(.10,.3,.30,point_goal=True)[1],.15)

    def test_point_large_initial_turn_only_with_verified_station_bearing(self):
        self.point_mode([.5,2.,0.])
        for _ in range(18):
            p=self.point_tick()
        self.assertEqual(p["cmd"],[0.,0.,.30])
        self.assertTrue(verified(p,auto_search=True))
        q=p["proof57"]
        q["mission80"]["point85"]=[p["proof57"]["mission80"]["range_m"],0.]
        self.assertFalse(verified(p,auto_search=True))

    def test_point_blocked_rear_corner_only_turns_forward_on_supported_floor(self):
        from as2_agent.navigation.grid50 import M,N,Scene
        from as2_agent.navigation.nav50 import Local
        from as2_agent.navigation.lattice50 import sweep
        occ=np.zeros((N,N),bool)
        occ[M-7,M+6]=True
        floor=~occ
        def decide():
            scene=Scene(occ,floor)
            pivot=np.zeros((22,3))
            pivot[:,2]=np.linspace(0.,-.33,22)
            self.assertEqual(sweep(scene,pivot),"COLLISION")
            return Local(point_goal=True).decide(scene,np.zeros(3),.1,np.array([-.434,-1.469]),
                np.zeros(2),np.empty((0,2)),np.zeros(3))
        nav=decide()
        self.assertEqual(nav["mode"],"DRIVE")
        self.assertGreater(nav["cmd"][0],0.)
        self.assertEqual(nav["cmd"][2],0.)
        floor[M+9:]=False
        self.assertLessEqual(decide()["cmd"][0],0.)
        floor[:]=True
        occ[M+10,M]=True
        self.assertLessEqual(decide()["cmd"][0],0.)

    def test_pivot_travel_limits_tail_advance_even_when_turn_has_changed_heading(self):
        from as2_agent.navigation.grid50 import M,N,Scene
        from as2_agent.navigation.nav50 import Local
        for drift in (.0,.13,.31):
            with self.subTest(drift=drift):
                occ=np.zeros((N,N),bool)
                occ[M-5,M+7]=occ[M,M+8]=True
                local=Local(point_goal=True)
                def step(t,x,credit):
                    scene=Scene(occ,~occ,offset=np.array([-x,0.]))
                    scene.pivot_forward85=credit
                    return local.decide(scene,np.array([x,0.,0.]),t,np.array([-.61-x,-.96]),
                                        np.zeros(2),np.empty((0,2)),np.zeros(3),seq=int(t*10))
                plan=step(.1,0.,drift)
                if drift>.20:
                    self.assertNotEqual(plan.get("result"),"TURN_ADVANCE")
                    self.assertLessEqual(plan["cmd"][0],0.)
                    self.assertEqual(plan["advance_check85"]["status"],"PIVOT_TRAVEL")
                    local.cancel()
                    self.assertEqual(step(.8,0.,0.)["advance_check85"]["status"],"PIVOT_TRAVEL")
                    local.reset_advance()
                    self.assertEqual(step(.9,0.,0.)["result"],"TURN_ADVANCE")
                    continue
                self.assertEqual(plan["result"],"TURN_ADVANCE")
                self.assertAlmostEqual(plan["advance85"]["remaining_m"],.20-drift)
                self.assertEqual(step(.2,.20-drift,0.)["mode"],"REPLAN_AFTER_ADVANCE")
                self.assertNotEqual(step(.3,.20-drift,0.).get("result"),"TURN_ADVANCE")

    def test_station_tail_clearance_is_one_straight_odometry_leg_then_replan(self):
        from as2_agent.navigation.grid50 import M,N,Scene,rot
        from as2_agent.navigation.nav50 import Local
        from as2_agent.navigation.recovery57 import assess

        # A post behind the left side blocks clockwise yaw. Mirror it as well.
        for side in (1,-1):
            with self.subTest(side=side):
                occ=np.zeros((N,N),bool)
                occ[M-5,M+side*7]=occ[M,M+side*8]=True
                floor=~occ
                local=Local(point_goal=True)
                start=np.array([3.,-4.,1.25])
                def step(t,d):
                    shift=np.array([d,0.])
                    scene=Scene(occ,floor,offset=-shift)
                    pose=start.copy()
                    pose[:2]+=rot(start[2])@shift
                    plan=local.decide(scene,pose,t,np.array([-.61,-side*.96])-shift,
                                      np.zeros(2),np.empty((0,2)),np.zeros(3),seq=int(t*10))
                    return scene,plan
                for k,d in enumerate((0.,0.,.04,.10,.15,.19),1):
                    scene,plan=step(k*.1,d)
                    self.assertEqual(plan["mode"],"DRIVE")
                    self.assertEqual(plan["result"],"TURN_ADVANCE")
                    self.assertGreater(plan["cmd"][0],0.)
                    self.assertLessEqual(plan["cmd"][0],.12)
                    self.assertEqual(plan["cmd"][1:],[0.,0.])
                    self.assertAlmostEqual(plan["advance85"]["remaining_m"],.20-d)
                    self.assertAlmostEqual(plan["route"][-1][0],.20-d)
                    self.assertEqual(assess(scene,np.column_stack((plan["route"],plan["yaw_path"]))),"CLEAR")
                _,plan=step(.7,.20)
                self.assertEqual(plan["mode"],"REPLAN_AFTER_ADVANCE")
                self.assertEqual(plan["cmd"],[0.,0.,0.])
                self.assertAlmostEqual(plan["advance85"]["moved_m"],.20)
                self.assertIsNone(local.route)
                # The tail still blocks a complete pivot, but a checked turn
                # and its first forward segment now fit at this pose.
                _,plan=step(.8,.20)
                self.assertNotEqual(plan.get("result"),"TURN_ADVANCE")
                self.assertEqual(plan["advance_check85"]["status"],"TURN_AVAILABLE")

    def test_station_tail_advance_needs_a_way_out_after_the_straight(self):
        from as2_agent.navigation.grid50 import M,N,Scene
        from as2_agent.navigation.nav50 import Local
        from as2_agent.navigation.recovery57 import assess,straight
        occ=np.zeros((N,N),bool)
        occ[M-5,M+7]=occ[M,M+8]=occ[M+12,M-7]=True
        scene=Scene(occ,~occ)
        self.assertEqual(assess(scene,straight(scene,.20)),"CLEAR")
        plan=Local(point_goal=True).decide(scene,np.zeros(3),.1,np.array([-.61,-.96]),
                np.zeros(2),np.empty((0,2)),np.zeros(3))
        self.assertNotEqual(plan.get("result"),"TURN_ADVANCE")
        self.assertEqual(plan["advance_check85"]["status"],"COLLISION")

    def test_station_tail_clearance_stops_for_new_obstacle_or_unknown_floor(self):
        from as2_agent.navigation.grid50 import M,N,Scene
        from as2_agent.navigation.nav50 import Local
        for block in ("post","floor"):
            local=Local(point_goal=True)
            occ=np.zeros((N,N),bool)
            occ[M-3,M+6]=True
            floor=~occ
            def step(t):
                return local.decide(Scene(occ,floor),np.zeros(3),t,np.array([-.61,-.96]),
                                    np.zeros(2),np.empty((0,2)),np.zeros(3),seq=int(t*10))
            self.assertEqual(step(.1).get("result"),"TURN_ADVANCE")
            if block=="post":
                occ[M+11,M]=True
            else:
                floor[M+9:]=False
            plan=step(.2)
            self.assertEqual(plan["cmd"],[0.,0.,0.])
            self.assertEqual(plan["advance85"]["reason"],"COLLISION" if block=="post" else "UNKNOWN_GROUND")

    def plan_from_contact(self,cell,goal):
        import place47
        from as2_agent.inspection import semantic85
        import tempfile
        from pathlib import Path
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder=Path(tmp.name)
        rows=np.array([[x,y,8,int((x,y)==cell),0] for x in range(-40,41)
                       for y in range(-40,41)],np.int32)
        place47.atomic(folder/"current.npz",rows)
        fix=self.point_mode(goal)
        self.m.planner=Mock(side_effect=lambda a,b,**kw:semantic85.plan(folder,a,b,rolling=True,**kw))
        return fix

    def test_tight_start_runs_measured_forward_steps_before_turning(self):
        fix=self.plan_from_contact((-4,0),[1.4,.9,0.])
        h,step=self.point_actuator()
        for _ in range(95):
            p=step()
            if h.guard.last[2]:
                break
            self.assertGreaterEqual(h.guard.last[0],0.)
            self.assertEqual(h.guard.last[1],0.)
        self.assertGreater(h.guard.last[2],0.,(self.m.phase,h.row.get("seek57")))
        self.assertGreaterEqual(h.xy[0],.38)
        self.assertGreaterEqual(self.m.planner.call_count,3)
        self.assertEqual(fix.register.call_count,1)

    def test_tight_start_new_live_nose_never_gets_a_forward_command(self):
        self.plan_from_contact((-4,0),[1.5,.5,0.])
        h,step=self.point_actuator()
        for _ in range(20):
            step([.48,0.])
            self.assertFalse(any(h.guard.last))
        self.assertNotEqual(self.m.outcome,"LOCALIZATION_LOST")

    def test_tight_start_uses_alternative_if_live_forward_leg_is_blocked(self):
        fix=self.plan_from_contact((-4,4),[1.5,0.,0.])
        h,step=self.point_actuator()
        for _ in range(26):
            step([.7,0.])
            self.assertEqual(h.guard.last[0],0.)
            self.assertEqual(h.guard.last[2],0.)
            if h.guard.last[1]<0:
                break
        self.assertLess(h.guard.last[1],0.,self.m.phase)
        self.assertEqual(self.m.planner.call_count,2)
        self.assertEqual(fix.register.call_count,1)

    def test_tight_start_retries_cleared_live_leg_without_looping_global_plans(self):
        self.plan_from_contact((-4,4),[1.5,0.,0.])
        h,step=self.point_actuator()
        def no_strip(r,g):
            h.recovery_scan(r,g)
            r["strips57"]["right"]["raw_ok58"]=False
        for _ in range(22):
            step([.70,0.],configure=no_strip)
            self.assertFalse(any(h.guard.last))
        for _ in range(30):
            step([1.3,.8],configure=no_strip)
            if h.guard.last[0]:
                break
        self.assertGreater(h.guard.last[0],0.,self.m.phase)
        self.assertEqual(self.m.planner.call_count,2)

    def test_tight_start_needs_verified_rear_and_moves_only_backward(self):
        self.plan_from_contact((4,0),[-1.,.5,0.])
        h,step=self.point_actuator()
        for _ in range(28):
            p=step([1.,.95])  # full live grid with an unrelated return off the route
            if h.guard.last[0]<0:
                break
            self.assertFalse(any(h.guard.last))
        self.assertLess(h.guard.last[0],0.,self.m.phase)
        self.assertEqual(h.row["rear58"]["reason"],"SUPPORTED")
        self.assertEqual(p["proof57"]["mission80"]["mode"],"backup")

    def test_bound_start_can_use_ground_from_previous_station_without_changing_scene(self):
        from as2_agent.following.trail58 import PROBE85
        import time
        self.plan_from_contact((4,0),[-1.,.5,0.])
        plan=self.m.planner.side_effect
        fine=(np.zeros((202,202),np.int8),np.array([-101,-101]))
        self.m.planner=Mock(side_effect=lambda a,b,**kw:plan(a,b,start_grid=fine,**kw))
        self.m.wall_map=Mock()
        self.m.wall_map.reconcile.side_effect=lambda live,*args:live
        self.m.revision="lab"
        self.m.previous_floor85=dict(revision="lab",host=time.monotonic(),stamp=1,
                    pose=[0.,0.,0.],odom=[0.,0.,0.],
                    samples=np.column_stack((PROBE85*.05,np.ones(len(PROBE85)))).tolist())
        h,step=self.point_actuator()
        def blind(row,g):
            h.recovery_scan(row,g)
            row["map17"]["floor50"]=[c for c in row["map17"]["floor"] if c[0]>=0]
            for key in ("rear","rear_brake63"):
                row["path"]["map47"][key]=[]
            row["strips57"]["rear"].update(points=0,clear=False)
        for _ in range(28):
            p=step([1.,.95],configure=blind)
            if h.guard.last[0]<0:
                break
        self.assertLess(h.guard.last[0],0.,self.m.phase)
        self.assertEqual(h.row["rear58"]["floor_source85"],"ATLAS_RECENT")
        self.assertEqual(p["proof57"]["mission80"]["mode"],"backup")
        self.assertFalse(h.row["rear58"]["direct"])
        def veto(row,g):
            blind(row,g)
            row["strips57"]["rear"]["raw_ok58"]=False
        step([1.,.95],configure=veto)
        self.assertFalse(any(h.guard.last))

    def test_tight_start_side_uses_live_strip(self):
        self.plan_from_contact((0,4),[1.5,0.,0.])
        h,step=self.point_actuator()
        for _ in range(26):
            p=step([1.,.95])
            if h.guard.last[1]:
                break
            self.assertFalse(any(h.guard.last))
        self.assertLess(h.guard.last[1],0.,self.m.phase)
        self.assertEqual(p["proof57"]["strip"]["sign"],-1)
        self.assertNotIn("rear58",h.row)
        def blocked(r,g):
            h.recovery_scan(r,g)
            r["strips57"]["right"]["raw_ok58"]=False
        step([1.,.95],configure=blocked)
        self.assertFalse(any(h.guard.last))

    def test_station_tail_advance_replans_and_turns_without_relocating(self):
        fix=self.point_mode([-.61,-.96,0.])
        h,step=self.point_actuator()
        legs=[]
        for _ in range(80):
            p=step([-.15,.30])
            plan=h.row.get("mission78",{}).get("plan",{})
            if plan.get("result")=="TURN_ADVANCE":
                self.assertEqual(h.guard.last[1:],(0.,0.))
                if p["valid"]:
                    self.assertEqual(p["action57"],"APPROACH")
                    self.assertEqual(p["proof57"]["mission80"]["mode"],"approach")
            if plan.get("mode")=="REPLAN_AFTER_ADVANCE":
                self.assertEqual(plan["advance85"]["reason"],"COMPLETE")
                legs.append(plan["advance85"]["moved_m"])
            if h.guard.last[2]<0:
                break
        self.assertEqual(len(legs),2)
        for leg in legs:
            self.assertAlmostEqual(leg,.20,delta=.005)
        self.assertAlmostEqual(h.xy[0],.40,delta=.01)
        self.assertLess(h.guard.last[2],0.)
        self.assertEqual(self.m.planner.call_count,3)
        self.assertEqual(fix.register.call_count,1)

    def test_station_checks_tail_through_the_planned_turn(self):
        from as2_agent.navigation.grid50 import M,N,Scene
        from as2_agent.navigation.nav50 import tail_blocks_turn
        # The first 19 degrees fit. Near 44 degrees the left rear hits a post.
        occ=np.zeros((N,N),bool)
        occ[M-2,M+9]=True
        scene=Scene(occ,~occ)
        self.assertFalse(tail_blocks_turn(scene,-.33))
        self.assertTrue(tail_blocks_turn(scene,-1.20))
        self.assertFalse(tail_blocks_turn(scene,.50))
        # A front obstacle cannot request a forward recovery.
        scene=Scene(occ[::-1].copy(),~occ[::-1])
        self.assertFalse(tail_blocks_turn(scene,-1.20))

    def test_point_does_not_stop_to_pivot_in_a_clear_moderate_bend(self):
        self.point_mode([1.5,0.,0.])
        for _ in range(18):
            p=self.point_tick()
        self.m.route=np.linspace([0.,0.],[.44,.20],11).tolist()+[[.44,1.8]]
        self.m.point_visit.index=0
        for _ in range(6):
            p=self.point_tick()
            self.assertEqual(p["action57"],"APPROACH")
            self.assertGreater(p["cmd"][0],0.)
            self.assertTrue(verified(p,auto_search=True))

    def test_point_straight_when_aligned_keeps_rest_of_global_route(self):
        self.point_mode([4.,.045,0.])
        for _ in range(16):p=self.point_tick()
        self.assertGreater(p["cmd"][0],0)
        self.assertEqual(p["cmd"][2],0.)
        self.assertEqual(self.r["nav50"]["station_route85"][-1],[4.,.045])
        for i in range(1,9):
            self.xy=[i*.025,0.,0.]
            self.point_tick()
        self.assertEqual(self.r["nav50"]["station_route85"][-1],[3.8,.045])
        self.m.planner.assert_called_once()

    def test_unresolved_depth_keeps_nearest_returns_in_both_projections(self):
        from tests_visual85 import People
        people=People()
        result=dict(status="POSSIBLE_WALL",CAD_Z90=dict(nearest_m=3.1,torso_points=15),
                    X_TEST=dict(nearest_m=.95,torso_points=14))
        with patch("tests_visual85.estimate",return_value=(result,[],None)):
            people.observe(object(),[(6,object())],None)
        self.assertEqual(people.rows[0]["torso_min85"],[3.1,.95])
        self.assertNotIn("x",people.rows[0])

    def test_body_echo_cannot_move_into_person_box_but_new_external_return_blocks(self):
        from as2_agent.skills.side84 import SideReview
        from types import SimpleNamespace
        _,cloud=self.station_people()
        review=SideReview()
        for i in range(1,5):
            stamp=i*100000000
            pts=np.array([[330,-110,30,430,1]] if i<4 else [[410,-170,30,430,1]])
            review.update(dict(stamp_ns=stamp,mission78=dict(kind="station")),cloud,
                          SimpleNamespace(hits=[]),np.zeros(3),pts)
            row=dict(id=9,status="WIDE_DEPTH",confidence=.41,box=[1572,351,1870,713])
            if i>=3:
                result=review.check(row,stamp,None,station=True)
                self.assertEqual(bool(result),i==3,row)

    def test_home_unrelated_lidar_does_not_stop_two_person_candidates(self):
        from follow17 import RecordedBank
        from as2_agent.skills.side84 import SideReview
        from types import SimpleNamespace
        from as2_agent.navigation.proof57 import side_review_reason
        _,cloud=self.station_people(distance=3.)
        review=SideReview()
        review.reference=RecordedBank()
        # Captured body coordinates in mm. The first two are near the head,
        # the lower returns project hundreds of pixels below the small box.
        pts=np.array([[368,-74,117,431,1],[402,-86,128,442,1],
                      [544,-56,-64,242,1],[598,-73,-102,214,1]])
        side=dict(id=7,confidence=.42,status="WIDE_DEPTH",box=[1576,345,1864,659])
        small=dict(id=9,confidence=.39,status="SMALL",box=[1028,434,1053,494])
        scene=SimpleNamespace(hits=[],relative=lambda hits:np.asarray(hits))
        for i in range(1,6):
            stamp=i*100000000
            data=dict(stamp_ns=stamp,mission78=dict(kind="station"))
            if i==4:
                scene.hits=[[.66,-.39]]
            if i==5:
                scene.hits=[]
                pts=np.vstack((pts,[[650,12,101,416,1]]))
            review.update(data,cloud,scene,np.zeros(3),pts)
            if i==3:
                for candidate in (side,small):
                    row=candidate.copy()
                    sample=review.check(row,stamp,None,station=True)
                    self.assertIsNotNone(sample,row)
                    self.assertIsNone(side_review_reason(sample,stamp,[.23,0.,-.1],.56,station=True))
                self.assertIsNone(review.check(dict(side,qwen_person="MOVING_PERSON"),stamp,None,station=True))
            if i==4:
                # A past map hit with no image coordinates remains an obstacle,
                # but cannot be attached to a current person detection.
                self.assertIsNotNone(review.check(side.copy(),stamp,None,station=True))
                self.assertEqual(scene.hits,[[.66,-.39]])
            if i==5:
                self.assertIsNone(review.check(small.copy(),stamp,None,station=True))
        self.assertEqual(pts[:2,0].tolist(),[368,402])

    def test_mask_support_required_for_pillar_inside_person_rectangle(self):
        from as2_agent.skills.side84 import SideReview
        from types import SimpleNamespace
        _,cloud=self.station_people(distance=3.)
        scene=SimpleNamespace(hits=[])
        side=SideReview()
        mask=np.zeros((1080,1920),np.uint8)
        mask[280:680,1000:1060]=1
        for i in range(1,6):
            stamp=i*100000000
            # A pillar is inside the rectangular box but well outside its silhouette.
            pts=np.array([[900,-220,50,380,1]])
            if i==4:
                mask[280:680,1120:1340]=1
            if i==5:
                mask[280:680,1120:1340]=0
            side.update(dict(stamp_ns=stamp,mission78=dict(kind="station")),
                        cloud,scene,np.zeros(3),pts)
            row=dict(id=7,status="SPARSE",box=[990,265,1350,705],confidence=.5)
            sample=side.check(row,stamp,None,station=True,mask=mask)
            if i==3:
                self.assertIsNotNone(sample,row)
                self.assertEqual(row["association84"]["outside"],1)
                self.assertNotIn("x",row)
            if i>=4:
                self.assertIsNone(sample,row)

    def test_untracked_candidate_keeps_its_own_mask_even_without_filtered_points(self):
        from types import SimpleNamespace
        from tests_visual85 import People
        from depth43 import TL,ROT,project_pair
        _,cloud=self.station_people(distance=3.)
        # Same geometry as the mask test, through the real projection and
        # mission interfaces. No tracker ID and no historical image reuse.
        mask=np.zeros((1080,1920),np.uint8)
        mask[442:490,1000:1060]=1
        info=[dict(box=[990,425,1350,505],confidence=.48)]
        for filtered in (True,False):
            people=People()
            for i in range(1,5):
                p=np.array([[900,-220,100,420,1]] if i<4 else [[650,12,101,416,1]])
                raw=(np.vstack((cloud,p[:,:3]*.001))-TL)@ROT["CAD_Z90"]
                people.observe(project_pair(raw),[(None,mask)],raw,info)
                r=dict(t_s=i*.1,seq=i,stamp_ns=i*100000000,detector_count=1,
                       mission78=dict(kind="station"))
                people.update(r,np.zeros(3),SimpleNamespace(hits=[]),p if filtered else None)
                row=people.rows[0]
                self.assertEqual(row["box_depth"],"UNRESOLVED")
                self.assertNotIn("x",row)
                if i>=3:
                    self.assertEqual(people.complete,i==3,(filtered,row))

    def test_point_route_stops_at_live_wall_and_keeps_origin(self):
        from follow17 import MID
        original=scanframe
        def blocked(*args):
            r,g=original(*args)
            cells=[[x,y] for x in (8,9) for y in range(-23,24)]
            g.occupied[tuple((np.asarray(cells)+MID).T)]=True
            g.diag["evidence19"].update(confirmed=cells,clusters=[dict(
                decision="CONFIRMED",points=1000,count=10,cells=cells,
                centre_mm=[410,0,380],kind42="WALL",sign=1)])
            return r,g
        fix=self.point_mode([2.,0.,0.])
        for _ in range(16):p=self.point_tick()
        self.assertGreater(p["cmd"][0],0.)
        with patch.object(sys.modules[__name__],"scanframe",blocked):
            for _ in range(5):
                self.assertEqual(self.point_tick()["cmd"],[0.,0.,0.])
        self.assertIsNone(self.m.outcome)
        self.assertEqual(fix.register.call_count,1)
        self.assertEqual(fix.correct.call_count,1)

    def test_station_cruise_uses_longer_checked_probe_and_slows_at_goal(self):
        from limits6 import horizon46
        from as2_agent.following.follow56 import Follow
        self.point_mode([5.,0.,0.],max_forward=.60)
        h,step=self.point_actuator()
        h.guard.max_forward=.60
        h.h.controller=Follow(settings(),.86,max_forward=.60)
        speeds=[]
        for _ in range(210):
            p=step()
            speeds.append(h.guard.last[0])
            if p["valid"] and p["cmd"][0]>.30:
                self.assertFalse(verified(p,auto_search=True,max_forward=.30))
                self.assertGreaterEqual(p["reach"],horizon46(p["cmd"][0],0.,p["distance"]))
                self.assertGreater(p["distance"],1.)
                self.assertGreater(p["proof57"]["width"],.60)
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"OBSERVED",self.m.phase)
        self.assertAlmostEqual(max(speeds),.60)
        self.assertLess(max(np.diff(speeds)),.033)
        self.assertLess([v for v in speeds if v][-1],.16)

    def test_station_wide_probe_measures_side_clearance_without_changing_footprint(self):
        from sweep16 import plan,N,MID
        occ=np.zeros((N,N),bool)
        floor=np.ones_like(occ)
        def probe():
            return plan(occ,floor,[.60,0.,0.],travel=1.005,wide_probe=True)
        self.assertGreaterEqual(probe()["width_m"],.80)
        occ[MID+12,MID+7]=True
        self.assertEqual(probe()["status"],"CLEAR")
        self.assertLess(probe()["width_m"],.66)
        occ[MID+12,MID]=True
        self.assertEqual(probe()["status"],"TRAJECTORY_BLOCKED")

    def test_station_only_accelerates_in_wide_clear_space(self):
        from as2_agent.navigation.tune63 import station_speed
        self.assertEqual(station_speed(2.5,1.,.60),.60)
        self.assertEqual(station_speed(2.5,1.,.30),.30)
        self.assertLessEqual(station_speed(2.5,.58,.60),.30)
        self.assertEqual(station_speed(2.5,.58,.60),station_speed(2.5,.58,.30))
        self.assertLessEqual(station_speed(.9,1.,.60),.30)
        self.assertLessEqual(station_speed(.4,1.,.60),.16)
        self.assertGreater(station_speed(1.4,.75,.60),.30)
        self.assertLess(station_speed(1.4,.75,.60),.60)

    def test_station_changes_sides_for_the_whole_lidar_barrier(self):
        """A short route on the atlas runs through a new, asymmetric row of returns."""
        from path6 import MID
        from as2_agent.inspection.semantic85 import StationRoute
        fix=self.point_mode([3.5,0.,0.])
        saved=StationRoute(np.linspace([0.,0.],[3.5,0.],71).tolist(),
                           np.ones((150,120)),np.array([-40,-60]))
        self.m.planner.side_effect=lambda a,b:saved
        h,step=self.point_actuator()
        def barrier(r,g):
            h.recovery_scan(r,g)
            cells=[[22,j] for j in range(-18,2)]
            g.occupied[tuple((np.asarray(cells)+MID).T)]=True
            g.diag["evidence19"].update(confirmed=cells,clusters=[dict(
                decision="CONFIRMED",points=1200,count=10,cells=cells,
                centre_mm=[1100,-400,310],kind42="BULK",sign=1)])
        for _ in range(12):
            step(configure=barrier)
        line=np.asarray(h.row["nav50"]["station_route85"])
        self.assertGreater(line[np.argmin(abs(line[:,0]-1.1)),1],.40)
        self.assertGreater(h.row["mission78"]["target_odom_m"][1],.35)
        np.testing.assert_allclose(self.m.point_visit.destination,[3.5,0.])
        self.assertTrue((saved.xy[:,1]==0).all())
        live=h.row["seek57"]["rolling85"]
        self.assertEqual(live["confirmed_cells"],20)
        self.assertGreater(live["length_m"],3.5)
        self.assertEqual(fix.register.call_count,1)

    def test_station_never_steers_on_a_spent_lattice_edge(self):
        from as2_agent.navigation.grid50 import Scene,M,N
        from as2_agent.navigation.nav50 import Local
        # A reused route on the return run ended 8 mm behind the body.
        occ=np.zeros((N,N),bool)
        occ[M+20,M]=True
        scene=Scene(occ,~occ)
        planner=Local(point_goal=True)
        planner.route=np.array([[0.,0.,0.],[-.008,-.003,.20]])
        planner.goal=np.array([2.2,0.])
        planner.time=0.
        plan=planner.decide(scene,np.zeros(3),.1,planner.goal,np.zeros(2),
                            np.empty((0,2)),np.zeros(3),seq=1)
        self.assertNotEqual(plan["result"],"REUSED")
        self.assertGreater(np.linalg.norm(plan["route"][-1]),1.9)

    def test_station_reject_discards_local_curve_and_keeps_fixed_goal(self):
        from as2_agent.inspection.semantic85 import StationRoute
        self.point_mode([3.,0.,0.])
        self.m.planner.side_effect=lambda a,b:StationRoute(
            np.linspace(a[:2],b[:2],61).tolist(),np.ones((150,120)),np.array([-40,-60]))
        for _ in range(14):
            self.point_tick()
        local=self.m.route80.local
        local.route=np.array([[0.,0.,0.],[.01,.0,.02]])
        self.r["sweep17"].update(status="TRAJECTORY_BLOCKED",blocked_stage="front_clearance",
                                  hits=[[7,6]],hit_xy_m=[.35,.30])
        self.m.constrain(self.r,dict(valid=False,cmd=[0.,0.,0.],why="TRAJECTORY_BLOCKED"))
        self.assertIsNone(local.route)
        self.point_tick()
        self.assertLess(self.r["mission78"]["target_odom_m"][1],-.05)
        self.assertEqual(self.r["nav50"]["station_route85"][-1],[3.,0.])
        for _ in range(18):
            self.point_tick()
        np.testing.assert_allclose(self.r["mission78"]["target_odom_m"],[2.7,0.])
        self.m.planner.assert_called_once()

    def test_point_steers_before_live_obstacle_at_horizon_and_rejoins(self):
        from as2_agent.inspection.semantic85 import StationRoute
        fix=self.point_mode([5.,0.,0.])
        self.m.planner.side_effect=lambda a,b:StationRoute(
            np.linspace(a[:2],b[:2],101).tolist(),np.ones((180,100)),np.array([-30,-50]))
        h,step=self.point_actuator()
        positions=[]
        for _ in range(390):
            ahead=np.linalg.norm([2.7,0.]-h.xy)
            step([2.7,0.] if ahead<=2.65 else None)
            positions.append([*h.xy,*h.guard.last])
            if h.m.outcome:break
            if len(positions)>100 and h.xy[0]<.15:break
        path=np.asarray(positions)
        self.assertEqual(h.m.outcome,"OBSERVED",h.m.phase)
        travelling=path[(path[:,0]>.2)&(path[:,0]<4.7)]
        self.assertTrue((travelling[:,2]>0.).all(),"stopped during live detour")
        self.assertGreater(abs(path[path[:,0]<1.7,1]).max(),.1)
        self.assertGreater(np.min(np.linalg.norm(path[:,:2]-[2.7,0.],axis=1)),.25)
        # Rejoin towards the centre line until the photo area is reached.
        self.assertLess(abs(path[-1,1]),.5*np.max(np.abs(path[:,1])))
        self.assertLessEqual(np.linalg.norm(path[-1,:2]-[5.,0.]),.30)
        self.assertLessEqual(abs(h.yaw),math.radians(15))
        self.assertFalse(h.m.result()["blocked_view85"])
        self.assertEqual(fix.register.call_count,1)
        self.m.planner.assert_called_once()

    def test_station_pose_check_tracks_measured_cruise_without_changing_other_limits(self):
        from tests17 import sample
        from as2_agent.following.follow56 import Follow
        self.point_mode([5.,0.,0.],max_forward=.60)
        h,step=self.point_actuator()
        h.guard.max_forward=.60
        h.h.controller=Follow(settings(),.86,max_forward=.60)
        def configure(row,g):
            h.recovery_scan(row,g)
            g.diag["state_t"]=h.h.t+.1
        for _ in range(48):
            p=step(configure=configure)
            if h.guard.last[0]>=.60:break
        self.assertEqual(h.guard.last[0],.60)
        ref=p["proof57"]
        self.assertEqual(ref.get("state_t"),h.h.t)
        self.assertTrue(h.guard.need_stop)
        for k in (1,2,3):
            h.h.t=ref["state_t"]+k*.05
            state=sample(h.h.t,.55)
            state["position"]=[ref["position"][0]+k*.0275,0.,0.]
            h.guard.state(state)
        h.guard.tick()
        self.assertTrue(h.guard.need_stop,h.guard.wait_reason45)
        self.assertGreater(h.guard.last[0],0.)
        self.assertIn("cruise_progress",h.h.events[-1])
        # A fourth tick without another checked plan cannot keep extending the old one.
        h.h.t+=.05
        state=sample(h.h.t,.55)
        state["position"]=[ref["position"][0]+.11,0.,0.]
        h.guard.state(state)
        h.guard.tick()
        self.assertEqual(h.guard.wait_reason45,"POSE_DISAGREEMENT")

    def test_cruise_requires_verified_motion_in_the_checked_direction(self):
        from as2_agent.navigation.proof57 import cruise_progress
        from tests17 import sample
        rows=[sample(2.+k*.05,.55) for k in range(4)]
        for k,row in enumerate(rows):
            row.update(position=[1.,2.+k*.0275,0.],heading=float(np.pi/2))
        proof=dict(kind="APPROACH",state_t=2.,heading=float(np.pi/2),position=[1.,2.],
                   reach=1.005,width=.82,obstacle_source="LIDAR",cmd=[.60,0.,.03],
                   mission80=dict(mode="approach",point85=[1.,4.]))
        def vote(states=rows,prior=(.60,0.,.03),**fields):
            return cruise_progress(dict(proof,**fields),prior,states)
        self.assertTrue(vote())
        for changes in (dict(kind="BACKUP"),dict(kind="BYPASS"),dict(mission80={}),
                        dict(width=.54),dict(state_t=None),dict(state_t=2.01),
                        dict(cmd=[.60,0.,.17]),dict(reach=.28),dict(prior=(0.,0.,0.))):
            self.assertIsNone(vote(**changes),changes)
        self.assertIsNone(vote(rows[:1]+rows[2:]))
        for fields in (dict(position=[1.03,2.0825,0.]),dict(position=[1.,1.9175,0.]),
                       dict(position=[1.,2.125,0.]),dict(velocity=[-.55,0.,0.]),
                       dict(source_ns=rows[2]["source_ns"]),dict(heading=1.72)):
            self.assertIsNone(vote(rows[:-1]+[dict(rows[-1],**fields)]),fields)
        self.assertIsNone(vote([rows[0],dict(rows[1],position=[1.,2.,0.]),*rows[2:]]))

    @staticmethod
    def forward_packets(xs=(0.,.016,.025), speeds=(.30,.29,-.14), heading=0.):
        from tests17 import sample
        rows=[]
        for i,(x,v) in enumerate(zip(xs,speeds)):
            row=sample(10.+i*.05,v)
            row.update(heading=heading,position=[float(x*np.cos(heading)),float(x*np.sin(heading)),0.])
            rows.append(row)
        return rows

    def test_point_single_reverse_reading_keeps_checked_forward_motion(self):
        from sway31 import short_motion
        self.point_mode([5.,0.,0.])
        h,step=self.point_actuator()
        for _ in range(50):
            step()
            if h.guard.last[0]>.2:break
        before=h.guard.last[0]
        self.assertGreater(before,.2)
        def inject(row,g):
            h.recovery_scan(row,g)
            packets=self.forward_packets()
            g.diag.update(registered=True,state_t=packets[-1]["t"],short31=short_motion(packets))
            g.twist=row["path"]["twist"]=[-.14,0.,0.]
        p=step(configure=inject)
        self.assertTrue(p["valid"],p["why"])
        self.assertLessEqual(p["cmd"][0],before)
        self.assertGreater(h.guard.last[0],0.)
        self.assertIn("forward_vote31",h.row["sweep17"])
        self.assertEqual(h.row["path"]["twist"][0],-.14)
        self.assertEqual(p["cmd"],p["proof57"]["cmd"])
        # Even a plausible transient cannot override a new obstacle.
        p=step(h.xy+[.40,0.],configure=inject)
        self.assertLessEqual(p["cmd"][0],0.,p["why"])

    def test_point_repeated_negative_readings_still_brake(self):
        from sway31 import short_motion
        self.point_mode([5.,0.,0.])
        h,step=self.point_actuator()
        for _ in range(50):
            step()
            if h.guard.last[0]>.2:break
        self.assertGreater(h.guard.last[0],.2)
        def inject(row,g):
            h.recovery_scan(row,g)
            packets=self.forward_packets(speeds=(.30,-.06,-.14))
            g.diag.update(registered=True,state_t=packets[-1]["t"],short31=short_motion(packets))
            g.twist=row["path"]["twist"]=[-.14,0.,0.]
        p=step(configure=inject)
        self.assertEqual(p["why"],"BRAKE_BEFORE_HANDOFF")
        self.assertEqual(h.guard.last[0],0.)

    def test_forward_vote_requires_fresh_matching_packets_and_both_steps(self):
        from sway31 import short_motion, forward_vote
        def vote(rows,applied=.3,**overrides):
            diag=dict(registered=True,state_t=rows[-1]["t"],short31=short_motion(rows))
            diag.update(overrides)
            return forward_vote(diag,[-.14,0.,0.],applied)
        rows=self.forward_packets(heading=2.8)
        self.assertTrue(vote(rows))
        for applied in (None,0.,-.3,float("nan")):
            self.assertFalse(vote(rows,applied))
        self.assertFalse(vote(rows,state_t=10.))
        self.assertFalse(vote(rows,registered=False))
        self.assertFalse(vote(rows,short31={}))
        self.assertFalse(vote(rows[1:]))
        for xs in ((0.,.02,.018),(0.,.025,.025),(0.,0.,.02),(0.,.2,.3)):
            self.assertFalse(vote(self.forward_packets(xs)))
        self.assertFalse(vote(self.forward_packets(speeds=(.3,.29,-.08))))
        for key,delta in (("source_ns",40000000),("t",.04)):
            bad=self.forward_packets()
            bad[-1][key]+=delta
            self.assertFalse(vote(bad))

    def test_direction_window_allows_one_spike_but_never_a_reverse_or_gap(self):
        from sway31 import short_motion,forward_vote
        def vote(rows,applied=.52):
            motion=short_motion(rows)
            return forward_vote(dict(short31=motion,state_t=rows[-1]["t"],registered=True),
                                rows[-1]["velocity"],applied)
        # Last step 4.1 mm, total 76.8 mm. The old 5 mm per step check stopped.
        xs=(0.,.0292,.0512,.0727,.0768)
        speeds=(.4,.45,.46,.41,-.19)
        rows=self.forward_packets(xs,speeds,2.8)
        self.assertTrue(vote(rows))
        self.assertFalse(vote(rows,0.))
        self.assertFalse(vote(rows[1:]))
        for fields in (dict(error=1),dict(source_ns=rows[0]["source_ns"]),dict(t=rows[0]["t"]),
                       dict(position=[.2,.3,0.]),dict(heading=1.5)):
            self.assertFalse(vote([rows[0],dict(rows[1],**fields),*rows[2:]]),fields)
        for last in (.0727,.07,.24):
            self.assertFalse(vote(self.forward_packets((*xs[:-1],last),speeds)))
        self.assertFalse(vote(self.forward_packets(xs,(.4,.45,.46,-.12,-.19))))
        self.assertFalse(vote(self.forward_packets((0.,.0294,.0545,.0745,.0736),
                                                    (.48,.52,.55,-.385,-.088)),.60))

    def blocked_bend(self, station=4.65):
        """A detour points left and slightly back, as on frame 137."""
        self.point_mode([station,0.,0.])
        self.m.wall_map=Mock()
        self.m.wall_map.reconcile.side_effect=lambda live,*args:live
        point=self.m.point_visit
        guide=point.guide
        def bend(path,pose,odom,**kwargs):
            if not guide(path,pose,odom,**kwargs):
                return False
            point.target=odom[:2]+[-.134,.333]
            point.range_m=math.dist(point.target,odom[:2])
            return True
        point.guide=bend
        self.m.route80.local.decide=Mock(side_effect=lambda *a,**kw:dict(
            mode="NO_ROUTE",cmd=[0.,0.,0.],attempt60=dict(trigger="NO_ROUTE",phase="REAR_VETO")))
        return self.point_actuator()

    def test_blocked_bend_can_side_step_away_and_replan_once(self):
        h,step=self.blocked_bend()
        phases=[]
        for _ in range(54):
            step([.40,.25])
            phases.append(h.row["nav50"].get("mode"))
            self.assertFalse(any(h.guard.last[::2]))
        self.assertIn("SIDESTEP",phases)
        self.assertEqual(phases.count("PREPARE_SIDE"),1)
        self.assertIn("SIDE_REPLAN",phases)
        self.assertAlmostEqual(h.xy[1],-.08,delta=.011)
        self.assertFalse(any(h.guard.last))

    def overlap_bend(self,mode="OVERLAP"):
        h,step=self.blocked_bend()
        self.m.route80.local.decide.side_effect=lambda *a,**kw:dict(
            mode=mode,result=mode,expanded=0,cmd=[0.,0.,0.],
            attempt60=dict(trigger=mode,phase="REAR_VETO"))
        def feed(obstacle=None,configure=None):
            def complete(row,g):
                (configure or h.recovery_scan)(row,g)
                for name in ("occ","weak","drops"):
                    row["map17"].setdefault(name,[])
            return step(obstacle,complete)
        return h,feed

    def test_grid_overlap_reorients_once_and_replans_from_actual_heading(self):
        h,step=self.overlap_bend()
        phases=[]
        for _ in range(80):
            step()
            phases.append(h.row["seek57"]["phase"])
            self.assertFalse(any(h.guard.last[:2]))
        self.assertGreater(h.yaw,.16)
        self.assertLessEqual(h.yaw,.26)
        self.assertIn("STATION_REPLAN",phases)
        self.assertEqual(phases[-1],"ROUTE_OVERLAP")
        self.assertEqual(h.row["nav50"]["overlap85"]["reason"],"ALREADY_TRIED")
        self.assertFalse(any(h.guard.last))

    def test_grid_overlap_rescan_stops_on_new_collision(self):
        h,step=self.overlap_bend()
        for _ in range(22):
            step()
            if h.guard.last[2]:
                break
        self.assertGreater(h.guard.last[2],0.)
        step([.35,0.])
        self.assertFalse(any(h.guard.last))
        self.assertEqual(h.row["nav50"]["overlap85"]["reason"],"COLLISION")

    def test_actual_start_overlap_never_triggers_grid_rescan(self):
        h,step=self.overlap_bend("START_OVERLAP")
        for _ in range(23):
            step([.35,0.])
            self.assertFalse(any(h.guard.last))
            self.assertNotIn("overlap85",h.row["nav50"])

    def test_grid_overlap_rejects_unverified_rear_and_unsettled_base(self):
        h,step=self.overlap_bend()
        def rear(row,g):
            h.recovery_scan(row,g)
            row["strips57"]["rear"]["raw_ok58"]=False
        for _ in range(22):
            step(configure=rear)
            self.assertFalse(any(h.guard.last))
        self.assertEqual(h.row["nav50"]["overlap85"]["reason"],"REAR_SCAN")
        def bad_twist(row,g):
            h.recovery_scan(row,g)
            row["path"]["twist"]=[.08,0.,0.]
        step(configure=bad_twist)
        self.assertFalse(any(h.guard.last))
        self.assertEqual(h.row["nav50"]["overlap85"]["reason"],"SETTLE")

    def test_near_front_cell_does_not_abort_a_measured_side_escape(self):
        h,step=self.blocked_bend()
        for _ in range(30):
            step([.4,.25])
            if h.row["nav50"]["mode"]=="PREPARE_SIDE":break
        self.assertEqual(h.row["nav50"]["mode"],"PREPARE_SIDE")
        for _ in range(28):
            step([.45,0.])
            if self.m.route80.side.used:break
        self.assertAlmostEqual(h.xy[1],-.08,delta=.011)
        self.assertIsNotNone(self.m.route80.side.used)

    def test_cancelled_before_start_does_not_count_as_executed(self):
        h,step=self.blocked_bend()
        for _ in range(30):
            step([.4,.25])
            if h.row["nav50"]["mode"]=="SIDESTEP":break
        self.assertFalse(any(h.guard.last))
        step([.40,0.])
        self.assertEqual(self.m.route80.side.trial.attempts,0)
        for _ in range(20):
            step([.4,.25])
            if h.guard.last[1]:break
        self.assertLess(h.guard.last[1],0.)
        step([.40,0.])
        self.assertEqual(self.m.route80.side.trial.attempts,1)

    def test_no_route_reports_vetoes_on_both_sides(self):
        from as2_agent.navigation.recovery57 import observe
        h,step=self.blocked_bend()
        def both(row,world):
            h.recovery_scan(row,world)
            strip=np.array([[.3,.32,-.4],[.3,-.32,-.4],[-.55,0.,-.40]])
            row["strips57"]=observe(world,strip,defer_rear=True,sides=True)
        for _ in range(17):
            step([.40,0.],both)
            self.assertFalse(any(h.guard.last))
        nav=h.row["nav50"]
        self.assertEqual(nav.get("mode"),"NO_ROUTE")
        self.assertEqual(nav.get("side63",{}).get("checks"),
                         {"left":"SIDE_OCCUPIED","right":"SIDE_OCCUPIED"})

    def test_blocked_bend_qwen_uses_station_distance(self):
        from as2_agent.inspection.recovery_advice85 import RecoveryAdvice
        h,step=self.blocked_bend()
        atlas,jpeg=recovery_inputs()
        observe=self.m.observe
        self.m.observe=lambda r,b,j,**kw:observe(r,b,jpeg,**kw)
        with tempfile.TemporaryDirectory() as tmp:
            self.m.advice=RecoveryAdvice(Path(tmp),"CART-C",atlas)
            for _ in range(55):
                step()
                self.assertFalse(any(h.guard.last))
                if self.m.advice.pending:
                    break
            self.assertIsNotNone(self.m.advice.pending)
            self.assertLess(h.row["mission78"]["range_m"],.4)
            self.assertEqual(h.row["mission78"]["dock_odom_m"],[4.65,0.])
            self.assertEqual(h.row["nav50"]["mode"],"NO_ROUTE")

    def test_home_escape_left_brakes_for_new_obstacle(self):
        from as2_agent.navigation.recovery57 import observe
        self.m.label="HOME"
        h,step=self.blocked_bend()
        def mirror(row,world):
            h.recovery_scan(row,world)
            strip=np.array([[.3,.32,-.4],[-.55,0.,-.40]])
            row["strips57"]=observe(world,strip,defer_rear=True,sides=True)
            row["path"]["map47"]["side63"]=[[x,y] for x in range(-8,9) for y in range(5,8)]
        for _ in range(20):
            step([.4,-.25],mirror)
            if h.guard.last[1]:
                break
        self.assertGreater(h.guard.last[1],0.)
        step([.40,0.],mirror)
        self.assertFalse(any(h.guard.last))
        self.assertEqual(h.row["nav50"]["side63"]["reason"],"SIDE_OCCUPIED")

    def test_side_escape_requires_new_exit(self):
        h,step=self.blocked_bend()
        for _ in range(12):
            step([2.,.25])
            self.assertFalse(any(h.guard.last))
        self.assertEqual(h.row["nav50"]["side63"]["checks"]["right"],"NO_NEW_EXIT")

    def test_interrupted_side_escape_rechecks_after_veto_then_keeps_completed_budget(self):
        h,step=self.blocked_bend()
        for _ in range(25):
            step([.4,.25])
            if h.guard.last[1]:break
        self.assertLess(h.guard.last[1],0.)
        h.xy[:]=0.  # First command never reached the base (WAIT_FRESH).
        step([.40,0.])
        self.assertFalse(any(h.guard.last))
        for _ in range(8):
            step([.40,0.])
            self.assertFalse(any(h.guard.last))
        for _ in range(35):
            step([.4,.25])
            if h.xy[1]<-.07:break
        self.assertLess(h.xy[1],-.07)
        for _ in range(20):step([.4,.25])
        self.assertGreater(h.xy[1],-.10)
        self.assertIsNotNone(self.m.route80.side.used)

    def test_partial_side_motion_does_not_restart_a_whole_leg(self):
        h,step=self.blocked_bend()
        for _ in range(30):
            step([.4,.25])
            if h.xy[1]<-.025:break
        self.assertLess(h.xy[1],-.025)
        step([.40,0.])
        self.assertFalse(any(h.guard.last))
        for _ in range(36):
            step([.4,.25])
            if self.m.route80.side.used:break
        self.assertIsNotNone(self.m.route80.side.used)
        self.assertAlmostEqual(h.xy[1],-.08,delta=.01)

    def test_no_motion_escape_retries_are_bounded(self):
        h,step=self.blocked_bend()
        commands=0
        for _ in range(110):
            step([.40,0.] if h.guard.last[1] else [.4,.25])
            if h.guard.last[1]:
                commands+=1
                h.xy[:]=0.
        self.assertEqual(commands,3)
        self.assertEqual(h.row["nav50"]["side63"]["reason"],"RETRY_LIMIT")

    def test_side_escape_requires_covered_ground_and_fresh_scan(self):
        from path6 import MID
        h,step=self.blocked_bend()
        def uncovered(row,world):
            h.recovery_scan(row,world)
            world.floor[:,:MID-4]=False
            row["map17"]["floor"]=[c for c in row["map17"]["floor"] if c[1]>=-4]
            row["path"]["map47"]["side63"]=[]
        for _ in range(12):
            step([.40,.25],uncovered)
        self.assertFalse(any(h.guard.last))
        self.assertIn(h.row["nav50"]["side63"]["checks"]["right"],("SIDE_GROUND","SIDE_SWEEP"))
        step([.40,.25])
        self.assertEqual(h.row["nav50"]["mode"],"PREPARE_SIDE")
        self.m.route80.side.escape_stamp+=1000000000
        step([.40,.25])
        self.assertEqual(h.row["nav50"]["side63"]["reason"],"STALE_SCAN")
        self.assertFalse(any(h.guard.last))

    def test_blocked_near_goal_can_request_short_verified_detours(self):
        from as2_agent.inspection.recovery_advice85 import RecoveryAdvice
        h,step=self.blocked_bend(.57)
        atlas,jpeg=recovery_inputs()
        observe=self.m.observe
        self.m.observe=lambda r,b,j,**kw:observe(r,b,jpeg,**kw)
        with tempfile.TemporaryDirectory() as tmp:
            self.m.advice=RecoveryAdvice(Path(tmp),"CART-C",atlas)
            for _ in range(40):
                step()
                self.assertFalse(any(h.guard.last))
                if self.m.advice.pending:
                    break
            self.assertIsNotNone(self.m.advice.pending)
            event=self.m.advice.events[-1]
            self.assertGreaterEqual(event["blocked_s"],2.)
            for option in event["options"].values():
                self.assertLessEqual(option["leg_m"],.57)
                self.assertLess(option["remaining_m"],.57)
            self.assertEqual(h.row["nav50"]["mode"],"NO_ROUTE")

    def test_side_escape_requires_a_rear_veto(self):
        h,step=self.blocked_bend()
        for phase in ("BRAKE","NO_REVERSE_FEEDBACK","CHECK_REAR"):
            self.m.route80.local.decide.side_effect=lambda *a,**kw:dict(
                mode="NO_ROUTE",cmd=[0.,0.,0.],attempt60=dict(phase=phase))
            for _ in range(13):
                step([.40,.25])
                self.assertFalse(any(h.guard.last))
            self.assertNotIn("side63",h.row["nav50"])

    def test_too_short_rear_path_can_still_open_a_side_exit(self):
        h,step=self.blocked_bend(.57)
        self.m.route80.local.decide.side_effect=lambda *a,**kw:dict(
            mode="NO_ROUTE",cmd=[0.,0.,0.],attempt60=dict(phase="SHORT_OR_CLOSE"))
        for _ in range(22):
            step([.4,.25])
            if h.guard.last[1]:
                break
        self.assertLess(h.guard.last[1],0.,h.row["seek57"])

    def test_local_planner_only_receives_revalidated_qwen_hint(self):
        from as2_agent.inspection.recovery_advice85 import RecoveryAdvice,answer
        self.point_mode([2.,0.,0.])
        self.m.wall_map=Mock()
        self.m.wall_map.reconcile.side_effect=lambda live,*args:live
        h,step=self.point_actuator()
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            atlas,jpeg=recovery_inputs()
            observe=self.m.observe
            self.m.observe=lambda r,b,j,**kwargs:observe(r,b,jpeg,**kwargs)
            self.m.advice=RecoveryAdvice(folder,"CART-C",atlas)
            blocked=dict(mode="BLOCKED_ENTRY",cmd=[0.,0.,0.],attempt60=dict(phase="REAR_VETO"))
            with patch.object(self.m.route80.local,"decide",return_value=blocked):
                for _ in range(50):
                    step()
                    self.assertFalse(any(h.guard.last))
                    if self.m.advice.pending:
                        break
            self.assertTrue(self.m.advice.pending,h.row["seek57"])
            answer(folder,Mock(reply=Mock(return_value='{"choice":"RIGHT"}')))
            for _ in range(8):
                step()
                if h.guard.last[2]:
                    break
            self.assertLess(h.guard.last[2],0.,h.row["seek57"])
            self.assertEqual(h.row["seek57"]["recovery_choice85"],"RIGHT")
            self.assertEqual(h.row["mission78"]["dock_odom_m"],[2.,0.])
            self.assertEqual(self.m.result()["advice85"][-1]["status"],"SELECTED")

    def checked_step(self,obstacle,key):
        from as2_agent.inspection.recovery_advice85 import RecoveryAdvice,answer
        from as2_agent.navigation.nav50 import Local
        h,step=self.blocked_bend(1.3)
        del self.m.route80.local.decide
        decide=Local.decide
        def blocked(local,scene,*args,**kw):
            if getattr(scene,"departure85",None) or local.back is not None or local.turn_start is not None:
                return decide(local,scene,*args,**kw)
            return dict(mode="NO_ROUTE",cmd=[0.,0.,0.])
        with tempfile.TemporaryDirectory() as tmp,patch.object(Local,"decide",blocked):
            folder=Path(tmp)
            atlas,jpeg=recovery_inputs()
            observe=self.m.observe
            self.m.observe=lambda r,b,j,**kwargs:observe(r,b,jpeg,**kwargs)
            self.m.advice=RecoveryAdvice(folder,"CART-C",atlas)
            for _ in range(50):
                step(obstacle)
                self.assertFalse(any(h.guard.last))
                self.assertIsNone(self.m.route80.side.anchor)
                self.assertIsNone(self.m.route80.local.back)
                self.assertIsNone(self.m.route80.local.turn_start)
                if self.m.advice.pending:
                    break
            self.assertTrue(self.m.advice.pending,h.row["seek57"])
            opts=self.m.advice.events[-1]["options"]
            self.assertIn(key,opts)
            self.assertNotIn("SHIFT_LEFT",opts)
            if key in ("SHIFT_RIGHT","BACKUP"):
                ground=self.m.advice.events[-1]["ground"][key]
                self.assertGreater(ground["required"],0)
                self.assertEqual(ground["recent_support"],ground["required"])
                self.assertNotIn("measured",ground)
            answer(folder,Mock(reply=Mock(return_value=json.dumps(dict(choice=key)))))
            if key in ("BACKUP","FORWARD"):
                for _ in range(35):
                    step(obstacle)
                    if h.row["seek57"]["phase"]=="STATION_REPLAN":
                        break
                self.assertEqual(h.row["seek57"]["phase"],"STATION_REPLAN")
                distance=opts[key]["leg_m"]
                self.assertAlmostEqual(h.xy[0],distance*(-1 if key=="BACKUP" else 1),delta=.01)
                self.assertEqual(self.m.advice.feedback[-1]["choice"],key)
                self.assertAlmostEqual(self.m.advice.feedback[-1]["net_m"],distance,delta=.01)
                return
            step(obstacle)
            self.assertEqual(h.row["nav50"]["mode"],"PREPARE_SIDE")
            self.assertFalse(any(h.guard.last))
            for _ in range(5):
                p=step([.40,.25])
                if h.guard.last[1]:
                    break
            self.assertLess(h.guard.last[1],0.,p["why"])
            self.assertEqual(p["reach"],.12)
            self.assertEqual(h.row["mission78"]["dock_odom_m"],[1.3,0.])
            step([.40,0.])
            self.assertFalse(any(h.guard.last))
            self.assertEqual(h.row["nav50"]["side63"]["reason"],"SIDE_OCCUPIED")
            self.assertEqual(self.m.advice.feedback[-1]["reason"],"SIDE_OCCUPIED")
            self.assertIsNone(self.m.route80.side.used)
            self.assertEqual(self.m.route80.side.trial.attempts,1)
            self.assertNotIn(key,self.m.advice.tried)
            for _ in range(45):
                step(obstacle)
                if self.m.advice.pending:break
            self.assertTrue(self.m.advice.pending)
            self.assertIn(key,self.m.advice.events[-1]["options"])

    def test_model_step_uses_the_existing_measured_side_leg_and_brakes(self):
        self.checked_step([.4,.25],"SHIFT_RIGHT")

    def test_advised_right_step_uses_same_sweep_as_local_escape_at_left_front_corner(self):
        from as2_agent.navigation.grid50 import Scene,N
        from as2_agent.navigation.side63 import SideStep
        from as2_agent.inspection.semantic85 import project_fixed
        from path6 import MID
        scene=Scene(np.zeros((N,N),bool),np.ones((N,N),bool))
        scene.live_grid62=dict(occ=[],weak=[],drops=[])
        scene.floor63=np.ones((2*MID+1,2*MID+1),bool)
        scene.departure85="RIGHT"
        scene.advised_side85=True
        row=dict(seq=1,t_s=.1,side63=True,stamp_ns=10,gap_ms=0,state="LOST",identity_check="LOST",
                 path=dict(scan_ns=10,registered=True,twist=[0]*3,map47=dict(epoch=1),evidence19=dict(clusters=[])),
                 mission78=dict(kind="station",confirmed=True,obstacle_source="LIDAR",lidar85=dict(stamp=10)),
                 strips57=dict(right=dict(raw_ok58=True,points=10,stamp58=10,sign=-1)))
        def preview():
            plan=dict(mode="START_OVERLAP",person=[1.,0.])
            SideStep().consider(row,scene,plan,np.zeros(3),(1,None,1),0.,approach=True,point_goal=True)
            return plan
        original=scene
        scene=project_fixed(original,np.zeros(3),np.array([[.444,.138]]))
        self.assertEqual(preview()["mode"],"PREPARE_SIDE")
        # A partial, swept rescan can become possible before a full search turn.
        scene=project_fixed(original,np.zeros(3),np.array([[.43,0.]]))
        prepared=preview()
        self.assertEqual(prepared["mode"],"PREPARE_SIDE")
        self.assertEqual(prepared["side63"]["opened"],["rescan_left"])
        scene.live_grid62["occ"]=[[9,3]]
        self.assertEqual(preview()["mode"],"PREPARE_SIDE")
        scene.live_grid62["occ"]=[[8,3]]
        self.assertEqual(preview()["side63"]["checks"]["right"],"SIDE_OCCUPIED")

    def test_model_step_uses_the_existing_rear_trail_and_replans(self):
        self.checked_step([.4,.25],"BACKUP")

    def test_model_step_uses_fixed_forward_endpoint_and_replans(self):
        self.checked_step([-.4,.25],"FORWARD")

    def test_station_side_handoff_needs_both_registrations_and_current_scan(self):
        import time
        from types import SimpleNamespace
        from path6 import MID
        h,step=self.blocked_bend()
        self.m.revision="lab"
        self.m.rear_atlas85=SimpleNamespace(distance=np.ones((120,120)),lo=np.array([-60,-60]),
                    fine_grid=(np.zeros((300,300),np.int8),np.array([-150,-150])))
        self.m.previous_floor85=dict(revision="lab",host=time.monotonic(),stamp=1,
                    pose=[0.,.18,0.],odom=[0.,0.,0.],start_odom=[0.,0.,0.],
                    samples=[[x*.05,y*.05,1.] for x in range(-10,11) for y in range(-7,-3)])
        def uncovered(row,world):
            h.recovery_scan(row,world)
            world.floor[:,:MID-4]=False
            for name in ("floor","floor50"):
                if name not in row["map17"]:continue
                row["map17"][name]=[c for c in row["map17"].get(name,[]) if c[1]>=-4]
            row["path"]["map47"]["side63"]=[]
        for _ in range(10):
            step([.4,.25],uncovered)
            self.assertFalse(any(h.guard.last))
        self.m.previous_floor85["samples"].extend([[x*.05,y*.05,1.] for x in range(-10,11) for y in range(-12,-7)])
        for _ in range(12):
            step([.4,.25],uncovered)
            if h.guard.last[1]:break
        self.assertLess(h.guard.last[1],0.,(h.row["nav50"].get("side63"),h.row["seek57"]["phase"]))
        self.assertEqual(h.row["nav50"]["side_strip63"]["floor_source85"],"ATLAS_RECENT")
        def veto(row,world):
            uncovered(row,world)
            row["strips57"]["right"]["raw_ok58"]=False
        step([.4,.25],veto)
        self.assertFalse(any(h.guard.last))

    def test_station_route_reverse_after_handoff_with_blind_rear(self):
        from types import SimpleNamespace
        from path6 import MID
        import time
        self.point_mode([2.,0.,0.])
        self.m.wall_map=Mock()
        self.m.wall_map.reconcile.side_effect=lambda live,*args:live
        self.m.revision="lab"
        self.m.rear_atlas85=SimpleNamespace(distance=np.ones((120,120)),lo=np.array([-60,-60]),
                    fine_grid=(np.zeros((300,300),np.int8),np.array([-150,-150])))
        self.m.previous_floor85=dict(revision="lab",host=time.monotonic(),stamp=1,
                    pose=[0.,.24,0.],odom=[0.,0.,0.],
                    samples=[[x*.05,y*.05,1.] for x in range(-18,0) for y in range(-12,13)])
        h,step=self.point_actuator()
        def blind(row,g):
            h.recovery_scan(row,g)
            g.floor[:MID]=False
            for key in ("floor","floor50"):
                row["map17"][key]=[c for c in row["map17"].get(key,[]) if c[0]>=0]
            row["path"]["map47"].update(rear=[],rear_brake63=[])
            row["strips57"]["rear"].update(points=0,clear=False)
        for _ in range(30):
            p=step([.40,0.],blind)
            if h.guard.last[0]<0:
                break
        self.assertLess(h.guard.last[0],0.,h.row.get("rear58"))
        self.assertEqual(p["proof57"]["mission80"]["mode"],"backup")
        self.assertEqual(h.row["rear58"]["floor_source85"],"ATLAS_RECENT")
        self.assertEqual(h.row["rear58"]["atlas85"]["alignment_m"],.24)
        def veto(row,g):
            blind(row,g)
            row["strips57"]["rear"]["raw_ok58"]=False
        step([.40,0.],veto)
        self.assertFalse(any(h.guard.last))

    def test_station_u_turn_guard_uses_open_side(self):
        self.point_mode([-2.1,-.11,0.])
        h,step=self.point_actuator()
        for _ in range(32):
            step([.30,-.60])
            if h.guard.last[2]:
                break
        self.assertGreater(h.guard.last[2],0.,h.row["seek57"])
        self.assertEqual(h.row["nav50"]["turn_choice85"]["chosen"],"LEFT")

    def test_point_nose_blocked_reverse_replan_continue(self):
        fix=self.point_mode([2.,0.,0.])
        h,step=self.point_actuator()
        xs=[]
        for i in range(60):
            p=step([.40,0.] if i<27 else None)
            if h.guard.last[0]<0:
                self.assertEqual(p["proof57"]["mission80"]["mode"],"backup")
                self.assertEqual(h.row["rear58"]["reason"],"SUPPORTED")
            xs.append(h.xy[0])
        self.assertAlmostEqual(min(xs),-.20,delta=.01,msg=str(h.row.get("seek57")))
        self.assertGreater(h.guard.last[0],0.,h.row["seek57"])
        self.assertGreaterEqual(self.m.planner.call_count,2)
        self.assertEqual(fix.register.call_count,1)

    def partial_retreat_limit(self):
        self.point_mode([2.,0.,0.])
        h,step=self.point_actuator()
        for _ in range(40):
            step([.40,0.])
            if h.guard.last[0]<0 and h.xy[0]<-.065:
                break
        self.assertLess(h.guard.last[0],0.)
        leg=h.row["nav50"]["leg_seq"]
        # Simulate cumulative execution across several interrupted bursts.
        h.guard.reverse_time=5.01
        step([.40,0.])
        self.assertEqual(h.guard.wait_reason45,"STEP_LIMIT")
        self.assertFalse(any(h.guard.last))
        self.assertIsNotNone(h.guard.verify)
        return h,step,leg

    def test_partial_reverse_replans_once_from_stopped_pose(self):
        h,step,leg=self.partial_retreat_limit()
        def feedback(row,g):
            h.recovery_scan(row,g)
            row.update(h.guard.reverse_status())
        old_calls=self.m.planner.call_count
        h.xy[0]=-.097
        for _ in range(36):
            settling=h.guard.verify is not None
            p=step(configure=feedback)
            if settling:
                self.assertFalse(p["valid"])
                self.assertFalse(any(h.guard.last))
            self.assertNotEqual((p.get("proof57") or {}).get("leg_seq"),leg)
            if h.guard.last[0]>0:
                break
        self.assertGreater(h.guard.last[0],0.,h.row["seek57"])
        self.assertEqual(self.m.planner.call_count,old_calls+1)
        self.assertAlmostEqual(self.m.planner.call_args.args[0][0],-.097,places=3)
        self.assertFalse(h.guard.reverse_status()["reverse_hold63"])
        self.assertEqual(self.m.result()["reverse_limits85"][-1]["leg"],leg)
        self.assertFalse(any(e["event"]=="BACKUP_COMPLETE" for e in h.h.events))

    def test_partial_reverse_cannot_restart_on_renumber_or_lost_feedback(self):
        h,step,leg=self.partial_retreat_limit()
        self.m.route80.reset_leg()
        for _ in range(15):
            step([.40,0.])
            self.assertFalse(any(h.guard.last))
        self.assertNotEqual(h.row["nav50"].get("leg_seq"),leg)
        state=h.guard.reverse_status()
        self.assertTrue(state["reverse_hold63"])
        self.assertEqual(state["reverse_limit63"]["leg"],leg)
        self.assertIsNotNone(state["reverse_limit63"]["after"])
        h.guard.stop("OPERATOR")
        self.assertIsNone(h.guard.reverse_status()["reverse_limit63"])

    def test_exhausted_reverse_without_safe_exit_does_not_loop(self):
        h,step,leg=self.partial_retreat_limit()
        def feedback(row,g):
            h.recovery_scan(row,g)
            row.update(h.guard.reverse_status())
        self.m.route80.local.decide=Mock(return_value=dict(mode="NO_ROUTE",cmd=[0.,0.,0.],
                                         attempt60=dict(trigger="NO_ROUTE",phase="NO_REVERSE_FEEDBACK")))
        for _ in range(15):
            step(configure=feedback)
        self.assertEqual(len(self.m.reverse_limits),1)
        self.m.reverse_limits[0]["t_s"]-=30.
        p=step(configure=feedback)
        self.assertFalse(p["valid"])
        self.assertEqual(self.m.outcome,"RETREAT_BLOCKED")
        self.assertFalse(any(h.guard.last))

    def test_point_reverse_needs_rear_ground(self):
        from path6 import MID
        self.point_mode([2.,0.,0.])
        h,step=self.point_actuator()
        def unknown(r,g):
            h.recovery_scan(r,g)
            g.floor[:MID]=False
            r["map17"]["floor"]=[v for v in r["map17"]["floor"] if v[0]>0]
            r["path"]["map47"].pop("rear")
            r["path"]["map47"].pop("rear_brake63")
        for _ in range(20):
            step([.40,0.],unknown)
            self.assertEqual(h.guard.last[:2],(0.,0.))
        self.assertEqual(h.row["rear58"]["reason"],"NO_MAP_SUPPORT")

    def test_point_recovery_goes_around_persistent_obstacle(self):
        fix=self.point_mode([2.,0.,0.])
        # Use the same spacing as the global planner, including during detours.
        self.m.planner.side_effect=lambda a,b:np.linspace(a[:2],b[:2],46).tolist()
        h,step=self.point_actuator()
        positions=[]
        for _ in range(340):
            step([.40,0.])
            positions.append(h.xy.copy())
            if h.m.outcome:break
        path=np.asarray(positions)
        self.assertLess(path[:,0].min(),-.18)
        self.assertGreater(abs(path[:,1]).max(),.25,h.m.phase)
        self.assertGreater(h.xy[0],1.0,h.row["seek57"])
        self.assertEqual(h.m.outcome,"OBSERVED")
        self.assertEqual(len(h.m.samples),3)
        self.assertEqual(fix.register.call_count,1)

    def test_point_detour_looks_ahead_without_crossing_a_corner(self):
        from as2_agent.inspection.station85 import PointVisit
        guide=PointVisit()
        start=np.zeros(3)
        guide.bind(start,start,1,1,[1.,1.,0.])
        path=[[.05*i,0.] for i in range(21)]+[[1.,.05*i] for i in range(1,21)]
        pose=np.array([.25,-.35,0.])
        self.assertTrue(guide.guide(path,pose,pose))
        self.assertGreaterEqual(guide.target[0],1.)
        self.assertLessEqual(guide.target[1],.06)

    def test_cart_detour_respects_meeting_boundary_only_in_planning_copy(self):
        from as2_agent.inspection.station85 import PointVisit
        from as2_agent.navigation.grid50 import Scene,M
        visit=PointVisit([[1.,-.4],[2.,-.4],[2.,.4],[1.,.4]])
        odom=np.array([3.,1.,np.pi/2])
        visit.bind(np.zeros(3),odom,1,1,[3.,0.,0.])
        cells=np.zeros((2*M+1,2*M+1),bool)
        scene=Scene(cells,~cells)
        overlay=visit.planning_scene(scene,odom)
        self.assertTrue(overlay.occ[M,M+24])
        self.assertFalse(overlay.occ[M+24,M])
        self.assertFalse(scene.occ[M,M+24])

    def test_point_flank_can_step_away(self):
        self.point_mode([2.,0.,0.])
        h,step=self.point_actuator()
        for _ in range(11):step()
        h.yaw=.04
        from as2_agent.navigation.grid50 import rot
        flank=h.xy+rot(h.yaw)@np.array([.40,.25])
        for _ in range(18):
            p=step(flank)
            if h.guard.last[1]:break
        self.assertLess(h.guard.last[1],0.,h.row.get("seek57"))
        self.assertNotIn("rear58",h.row)
        p["proof57"]["strip"]["sign"]=1
        self.assertFalse(verified(p,auto_search=True))

    def test_point_home_turns_to_saved_heading_and_stops_without_photo(self):
        self.m.label="HOME"
        self.point_mode([.26,0.,-2.90])
        h,step=self.point_actuator()
        rates=[]
        for _ in range(240):
            p=step()
            self.assertEqual(p["cmd"][:2],[0.,0.])
            rates.append(h.guard.last[2])
            if self.m.outcome:break
        self.assertLess(min(rates),0.)
        self.assertLessEqual(max(rates),0.)
        self.assertEqual(self.m.outcome,"RETURNED")
        self.assertLessEqual(abs(self.m.observed_pose[2]+2.90),math.radians(10))
        self.assertFalse(self.m.samples)
        self.m.planner.assert_not_called()

    def test_home_keeps_turning_across_boundary_then_settles_without_backing_up(self):
        # Return 22:58, frames 719, 831, 832, 837 and the final resting pose.
        self.m.label="HOME"
        self.point_mode([.282,0.,-math.radians(171.1)])
        for _ in range(14):p=self.point_tick()
        self.assertEqual(self.m.phase,"STATION_FACE")
        last=171.1
        for distance,deg in ((.299,92.3),(.304,91.5),(.322,90.8),(.327,83.5),
                             (.299,50.),(.311,16.),(.305,10.5),(.306,8.1)):
            for yaw in np.linspace(last,deg,2+int(abs(deg-last)/5))[1:]:
                self.xy=[.282-distance,0.,math.radians(yaw-171.1)]
                p=self.point_tick()
                self.assertEqual(p["cmd"][:2],[0.,0.])
                if yaw>10:
                    self.assertLess(p["cmd"][2],0.)
                else:
                    self.assertFalse(p["valid"])
            last=deg
        for _ in range(4):
            self.assertIsNone(self.m.outcome)
            self.assertFalse(self.point_tick()["valid"])
        info=self.m.result()
        self.assertEqual(info["outcome"],"RETURNED")
        self.assertAlmostEqual(info["home_entry_m"],.282)
        self.assertIsNone(info["cart_entry_m"])
        self.assertFalse(self.m.samples)
        self.m.planner.assert_not_called()

    def test_home_only_reapproaches_after_settled_outside_the_outer_radius(self):
        self.m.label="HOME"
        self.point_mode([.30,0.,.8])
        for _ in range(14):self.point_tick()
        self.xy[0]=-.10
        self.assertEqual(self.point_tick()["cmd"],[0.,0.,.18])
        for _ in range(4):
            self.xy[0]=-.11
            self.assertFalse(self.point_tick()["valid"])
            self.assertEqual(self.m.phase,"STATION_DRIFT")
        self.xy[0]=-.05
        self.assertEqual(self.point_tick()["cmd"],[0.,0.,.18])
        self.m.planner.assert_not_called()
        self.xy[0]=-.12
        for _ in range(5):self.point_tick()
        self.assertIsNone(self.m.result()["home_entry_m"])
        self.assertIsNone(self.m.outcome)
        self.m.planner.assert_called_once()

    def test_home_old_entry_cannot_be_reused_after_relocalization(self):
        self.m.label="HOME"
        fix=self.point_mode([.28,0.,.7])
        for _ in range(14):self.point_tick()
        self.assertFalse(self.tick(False,reset="POSE_JUMP")["valid"])
        pose=np.array([-.08,0.,.7])
        fix.register.return_value=(pose,"VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        fix.correct.return_value=pose
        for _ in range(16):self.point_tick()
        self.assertIsNone(self.m.outcome)
        self.assertIsNone(self.m.result()["home_entry_m"])
        self.m.planner.assert_called_once()

    def test_point_home_does_not_turn_through_obstacle_or_declare_arrival(self):
        self.m.label="HOME"
        self.point_mode([.22,0.,1.2])
        with patch('as2_agent.inspection.station85.assess',return_value="COLLISION"):
            for _ in range(18):
                p=self.point_tick()
                self.assertFalse(p["valid"])
            self.assertIsNone(self.m.outcome)
            self.assertEqual(self.m.phase,"TURN_BLOCKED")
        self.assertGreater(self.point_tick()["cmd"][2],0.)

    def test_point_odom_discontinuity_is_reported_separately(self):
        from as2_agent.inspection.lab85 import station_reason
        self.point_mode([2.,0.,0.])
        for _ in range(16):p=self.point_tick()
        self.assertTrue(p["valid"])
        self.k+=4
        self.assertFalse(self.point_tick()["valid"])
        self.assertIsNone(self.m.outcome)
        self.assertIsNone(self.m.last_pose)
        self.assertIn("里程计",station_reason(self.m.result()))
        for _ in range(18):p=self.point_tick()
        self.assertTrue(p["valid"])
        self.assertEqual(self.m.planner.call_count,2)
        self.assertEqual(self.m.result()["cart99"]["recoveries"],1)

    def test_late_vision_holds_motion_but_keeps_position_and_route(self):
        fix=self.point_mode([2.,0.,0.])
        for _ in range(16):p=self.point_tick()
        self.assertTrue(p["valid"])
        route=self.m.route
        # Like scans 350, 351 (late detection), 354 (next processed scan).
        self.xy[0]=.025
        p=self.tick(False,late=True)
        self.assertFalse(p["valid"])
        self.assertEqual(p["cmd"],[0.,0.,0.])
        self.assertAlmostEqual(self.r["mission78"]["pose85"][0],.025)
        self.assertEqual(self.r["seek57"]["phase"],"PROCESS_STALE")
        self.assertIs(self.m.route,route)
        self.assertFalse(self.m.samples)
        self.k+=2
        self.xy[0]=.061
        p=self.point_tick()
        self.assertTrue(p["valid"],(self.m.outcome,self.r["seek57"]))
        self.assertAlmostEqual(self.m.last_pose[0],.061)
        self.assertEqual(fix.register.call_count,1)
        self.m.planner.assert_called_once()

    def test_late_vision_does_not_complete_home_or_hide_a_reset(self):
        self.m.label="HOME"
        self.point_mode([.70,0.,0.])
        for _ in range(16):self.point_tick()
        self.m.goal_pose=[0.,0.,0.]
        for _ in range(12):
            self.assertFalse(self.tick(False,late=True)["valid"])
        self.assertIsNone(self.m.outcome)
        self.assertEqual(self.m.settled,0)
        self.assertFalse(self.tick(False,late=True,reset="ODOM_BREAK")["valid"])
        self.assertIsNone(self.m.outcome)
        self.assertIsNone(self.m.last_pose)
        self.assertEqual(self.m.phase,"RELOCALIZING")
        for _ in range(6):
            self.assertFalse(self.tick(False,late=True)["valid"])
        self.assertIsNone(self.m.outcome)
        for _ in range(18):
            self.assertFalse(self.point_tick()["valid"])
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"RETURNED")

    def test_recovery_deadline_starts_at_loss_and_is_not_refreshed_by_resets(self):
        fix=self.point_mode([2.,0.,0.])
        self.k=400
        for _ in range(16):p=self.point_tick()
        self.assertTrue(p["valid"])
        self.m.started-=45.
        self.assertFalse(self.tick(False,reset="POSE_JUMP")["valid"])
        self.assertIsNone(self.m.outcome)
        self.k+=200
        self.assertFalse(self.tick(False,reset="TIME_GAP")["valid"])
        self.assertIsNone(self.m.outcome)
        self.k+=105
        self.assertFalse(self.point_tick()["valid"])
        self.assertEqual(self.m.outcome,"LOCALIZATION_LOST")
        self.assertTrue(fix.expired)
        self.assertEqual(self.m.planner.call_count,1)

    def test_return_guard_stops_during_reset_then_resumes_only_with_new_plan(self):
        self.m.label="HOME"
        fix=self.point_mode([4.,0.,0.])
        h,step=self.point_actuator()
        for _ in range(50):
            step()
            if h.guard.last[0]>.2:break
        self.assertGreater(h.guard.last[0],.2)
        def new_epoch(row,g):
            h.recovery_scan(row,g)
            g.diag["map47"]["epoch"]=2
        def reset(row,g):
            new_epoch(row,g)
            g.diag["map47"]["reset"]="POSE_JUMP"
        self.assertFalse(step(configure=reset)["valid"])
        self.assertEqual(h.guard.last[0],0.)
        self.assertIsNone(self.m.route)
        fix.register.return_value=(None,"NO_CONSENSUS",dict(status="SHIFT_UNRESOLVED"))
        for _ in range(10):
            self.assertFalse(step(configure=new_epoch)["valid"])
            self.assertEqual(h.guard.last[0],0.)
        self.assertGreaterEqual(fix.register.call_count,2)
        self.assertEqual(self.m.planner.call_count,1)
        self.assertIsNone(self.m.outcome)
        pose=np.array([.45,0.,0.])
        fix.register.return_value=(pose,"VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        fix.correct.return_value=pose
        for _ in range(40):
            step(configure=new_epoch)
            if h.guard.last[0]>0:break
        self.assertGreater(h.guard.last[0],0.)
        self.m.planner.assert_called_with(pose.tolist(),[4.,0.,0.])
        self.assertEqual(self.m.point_visit.epoch,2)
        self.assertEqual(self.m.result()["recovery85"][-1]["status"],"RESTORED")

    def test_other_station_rejects_cached_fix_and_partial_photos_after_break(self):
        self.m.label="ROBOT-C"
        self.xy=[.9,0.,0.]
        for _ in range(10):self.tick()
        self.assertTrue(self.m.samples)
        self.assertFalse(self.tick(False)["valid"])
        old=self.r["stamp_ns"]
        self.assertFalse(self.m.samples)
        self.assertIsNone(self.m.observed_pose)
        self.assertIsNone(self.m.outcome)
        def locate(r,revision):
            r["place57"]=dict(pose85=dict(verified_ns=verified))
            return self.xy
        verified=old
        for _ in range(22):
            self.k+=1
            r,g=scanframe(self.k,0.,"LOST")
            self.m.observe(r,[],b"new",points=np.ones((5,3)))
            with patch('as2_agent.inspection.station85.valid_pose',side_effect=locate):
                self.assertIsNone(self.m.inspect57(r,g,object()))
            if verified==old:
                self.assertFalse(self.m.samples)
                self.assertIsNone(self.m.last_pose)
            if self.k>=18:verified=r["stamp_ns"]
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertTrue(all(s[2]==b"new" for s in self.m.samples))

    def test_odom_gap_requires_measured_feedback_between_exact_endpoints(self):
        from as2_agent.inspection.station85 import PointVisit
        feedback=[dict(t=1+i*.05,source_ns=1_000_000_000+i*50_000_000,error=0,mode=3,
                       speed=.2,vz=0.,yaw=0.,gyro=0.,heading=0.,roll=0.,pitch=0.,qnorm=1.,
                       position=[i*.01,0.,0.],velocity=[.2,0.,0.]) for i in range(9)]
        start=np.zeros(3)
        end=np.array([.08,0.,0.])
        for rows in (feedback[1:],feedback[:-1],feedback[:2]+feedback[6:],
                     [*feedback[:4],dict(feedback[4],error=2),*feedback[5:]],
                     [*feedback[:4],dict(feedback[4],position=[.5,0.,0.]),*feedback[5:]]):
            visit=PointVisit()
            visit.bind(start,start,1,1,[1.,0.,0.],state_t=1.)
            visit.feedback=rows
            self.assertIsNone(visit.estimate(end,1,400000001,state_t=1.4))
            self.assertEqual(visit.stamp,1)
        visit.feedback=feedback
        self.assertIsNone(visit.estimate(end,2,400000001,state_t=1.4))
        np.testing.assert_allclose(visit.estimate(end,1,400000001,state_t=1.4),end)
        self.assertIsNone(visit.estimate(end,1,400000001,state_t=1.4))

    def test_clipped_motion_compensates_translation_and_yaw(self):
        from as2_agent.skills.side84 import SideReview
        from as2_agent.navigation.grid50 import rot
        from types import SimpleNamespace
        row,cloud=self.clipped_pillar()
        for fixed in (True,False):
            review=SideReview()
            for i in range(7):
                pose=np.array([.022*i,0.,-.01*i])
                stamp=(i+1)*100000000
                post=(cloud[-9:,:2]-pose[:2])@rot(pose[2]) if fixed else cloud[-9:,:2]
                body=cloud.copy()
                body[-9:,:2]=post
                review.update(dict(stamp_ns=stamp),body,SimpleNamespace(hits=[]),pose,None)
                obs=row.copy()
                review.check(obs,stamp,None,station=True)
            self.assertEqual(obs["side_motion"]=="STABLE_RETURN",fixed,obs)

    def test_point_odom_transform_uses_heading_and_unwraps_yaw(self):
        from as2_agent.inspection.station85 import PointVisit
        visit=PointVisit()
        origin=np.array([1.,3.,np.pi])
        visit.bind([5.,5.,np.pi/2],origin,9,1,[5.,7.,0.])
        np.testing.assert_allclose(visit.destination,[-1.,3.],atol=1e-6)
        pose=visit.estimate(np.array([.95,3.,-np.pi+.01]),9,100000001)
        np.testing.assert_allclose(pose,[5.,5.05,np.pi/2+.01],atol=1e-6)
        self.assertIsNone(visit.estimate(origin,9,500000001))
        self.assertIsNone(visit.estimate(origin,10,200000001))

    def test_equipment_photo_accepts_15_degrees_and_keeps_still_requirement(self):
        from as2_agent.inspection.lab85 import station_arrival
        from as2_agent.inspection.assets85 import EXPECTED
        from as2_agent.navigation.field56 import cue
        for zone in EXPECTED:
            with self.subTest(zone=zone):
                self.xy=[0.,0.,0.]
                # EXT-B was 20 cm from its reference and about 4.67 degrees off.
                angle=-4.67 if zone=="EXT-B" else 15.
                goal=[.20,0.,float(np.deg2rad(angle))]
                self.m=self.station_class(settings(),zone+"-C","visit",goal,None)
                self.addCleanup(self.m.close)
                self.point_mode(goal)
                waiting=0
                for _ in range(32):
                    p=self.point_tick()
                    self.assertFalse(p["valid"])
                    waiting+=self.m.phase=="STATION_SETTLE"
                    if self.m.phase=="STATION_SETTLE":
                        self.r["follow6"]=p
                        heading,message=cue(self.r,{})
                        self.assertIn("ARRIVED",heading)
                        self.assertIn("已到达",message)
                    if waiting<5:self.assertFalse(self.m.samples)
                    if self.m.outcome:break
                self.assertEqual(self.m.outcome,"OBSERVED",self.m.phase)
                self.assertEqual(len(self.m.samples),3)
                self.assertFalse(self.m.result().get("blocked_view85"))
                frames=[dict(station=self.m.label,pose=pose,jpeg=jpeg,sensor_time=ns,
                             captured_at=at,image=np.zeros((32,48,3),np.uint8))
                        for _,pose,jpeg,_,at,ns in self.m.samples]
                self.assertIsNotNone(station_arrival(frames,self.m.result(),goal,self.m.label))
                frames[0]["pose"]=[0.,0.,float(np.deg2rad(angle+16))]
                self.assertIsNone(station_arrival(frames,self.m.result(),goal,self.m.label))

    def test_blocked_turn_can_use_the_current_device_view(self):
        self.m.label="EXT-B-C"
        self.point_mode([.20,0.,-.35])
        with patch("as2_agent.inspection.station85.assess",return_value="OCCUPIED"), \
                patch.object(self.m.turn_recovery,"step",wraps=self.m.turn_recovery.step) as escape:
            for _ in range(30):
                self.assertFalse(self.point_tick()["valid"])
                if self.m.outcome:break
        escape.assert_called_once()
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertTrue(self.m.result()["blocked_view85"])
        self.assertEqual(len(self.m.samples),3)

    def test_blocked_device_turn_waits_for_recovery_check_before_side_view(self):
        self.m.label="EXT-B-C"
        self.point_mode([.20,0.,-.78])
        def braking(planner,r,g,live,bound,pose,odom,diag,*args,**kwargs):
            diag.update(phase="TURN_BLOCKED",turn_recovery85=dict(checks={},waiting="BRAKE"))
        with patch("as2_agent.inspection.station85.assess",return_value="OCCUPIED"), \
                patch.object(self.m.turn_recovery,"step",side_effect=braking):
            for _ in range(25):
                self.assertFalse(self.point_tick()["valid"])
        self.assertEqual(self.m.phase,"TURN_BLOCKED")
        self.assertFalse(self.m.samples)
        self.assertIsNone(self.m.outcome)

    def test_clear_turn_outside_photo_tolerance_still_aligns(self):
        self.point_mode([.20,0.,float(np.deg2rad(15.1))])
        for _ in range(14):p=self.point_tick()
        self.assertEqual(self.m.phase,"STATION_FACE")
        self.assertGreater(p["cmd"][2],0.)
        self.assertFalse(self.m.samples)

    def test_photo_angle_does_not_change_other_station_rules(self):
        from as2_agent.inspection.pose85 import heading_limit,blocked_view
        self.assertAlmostEqual(heading_limit("MEETING-C"),.06)
        self.assertAlmostEqual(heading_limit("MEETING-L"),.06)
        self.assertAlmostEqual(heading_limit("HOME"),np.deg2rad(10))
        for station in ("MEETING-C","MEETING-L","HOME","ROBOT-L"):
            self.assertFalse(blocked_view(station,.35))
        self.assertFalse(blocked_view("CART-C",1.3))

    def test_cart_keeps_facing_through_turn_drift_and_counts_while_stopped(self):
        from as2_agent.inspection.lab85 import cart_arrival
        # 14:48 visit: entered at 9.5 cm / -42 degrees, then passed
        # 10.1 cm / -13 degrees before reaching 17.2 cm / 0.1 degree.
        goal=[.095,0.,-.74]
        self.point_mode(goal)
        for _ in range(14):self.point_tick()
        self.assertEqual(self.m.phase,"STATION_FACE")
        for i in range(1,11):
            self.xy=[-.0077*i,0.,-.074*i]
            self.point_tick()
            self.assertNotIn(self.m.phase,("STATION_PLAN","ROUTE_TURN"))
        self.assertEqual(self.m.phase,"STATION_SETTLE")
        self.m.planner.assert_not_called()
        self.mock_box=True
        for _ in range(15):
            self.assertFalse(self.tick(False)["valid"])
            if self.m.outcome:break
        info=self.m.result()
        self.assertEqual(info["outcome"],"OBSERVED")
        frames=[dict(station="CART-C",pose=pose,jpeg=jpeg,sensor_time=ns,captured_at=at,
                     image=np.zeros((32,48,3),np.uint8))
                for _,pose,jpeg,_,at,ns in self.m.samples]
        self.assertIsNotNone(cart_arrival(frames,info,goal))
        frames[0]["pose"]=[-.26,0.,-.74]
        self.assertIsNotNone(cart_arrival(frames,info,goal))
        for entry in (None, .31, -1., True, float("nan")):
            self.assertIsNone(cart_arrival(frames,dict(info,cart_entry_m=entry),goal))
        frames[0]["pose"]=[-.31,0.,-.74]
        self.assertIsNone(cart_arrival(frames,info,goal))

    def test_cart_crossing_old_boundary_during_capture_does_not_turn_back(self):
        # The 21:10 run reached 9.9 cm, stopped facing the carts at 18.25 cm,
        # then crossed 20 cm with the waypoint now behind the robot.
        self.point_mode([.099,0.,-.78])
        for _ in range(14):self.point_tick()
        for i in range(1,11):
            self.xy=[.02815*i,0.,-.074*i]
            self.point_tick()
        for distance in (.18868,.19322,.19594,.19765,.19823,.19904,.19956,.20017,.20083,
                         .201,.201,.201,.201,.201,.201):
            self.xy=[.099+distance,0.,-.746]
            p=self.point_tick()
            self.assertEqual(self.m.phase,"STATION_SETTLE")
            self.assertEqual(p["cmd"],[0.,0.,0.])
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertEqual(len(self.m.samples),3)

    def test_cart_enters_at_30cm_and_only_faces_the_camera(self):
        self.point_mode([-.30,0.,.35])
        for _ in range(14):p=self.point_tick()
        self.assertEqual(p["cmd"],[0.,0.,.18])
        self.assertEqual(self.m.phase,"STATION_FACE")
        self.assertAlmostEqual(self.m.result()["cart_entry_m"],.30)
        for i in range(1,6):
            self.xy=[.01*i,0.,.07*i]
            self.assertEqual(self.point_tick()["cmd"][:2],[0.,0.])
        for _ in range(15):
            self.assertFalse(self.point_tick()["valid"])
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertEqual(len(self.m.samples),3)

    def test_cart_transient_drift_does_not_replan_or_count_outside_samples(self):
        self.point_mode([.29,0.,0.])
        for _ in range(15):
            self.point_tick()
            if self.m.samples:break
        self.assertEqual(len(self.m.samples),1)
        for x in (-.08,-.1102,-.111,-.112,-.111):
            self.xy[0]=x
            self.assertFalse(self.point_tick()["valid"])
        self.assertFalse(self.m.samples)
        self.xy[0]=-.08
        for _ in range(4):
            self.assertFalse(self.point_tick()["valid"])
            self.assertFalse(self.m.samples)
        for _ in range(12):
            self.assertFalse(self.point_tick()["valid"])
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertTrue(all(abs(pose[0]+.08)<1.e-6 for _,pose,*_ in self.m.samples))

    def test_cart_alignment_is_released_if_displaced_outside_photo_area(self):
        self.point_mode([.095,0.,-.74])
        for _ in range(14):self.point_tick()
        for i in range(1,9):
            self.xy=[-.04*i,0.,-.04*i]
            self.point_tick()
        for _ in range(6):self.point_tick()
        self.assertIsNone(self.m.result()["cart_entry_m"])
        self.assertIn(self.m.phase,("APPROACH","ROUTE_TURN"))
        self.assertFalse(self.m.samples)

    def test_point_approach_from_outside_cart_area_and_capture(self):
        self.point_mode([.45,0.,0.])
        for _ in range(16):p=self.point_tick()
        self.assertTrue(p["valid"],(p,self.r["seek57"]))
        self.assertGreater(p["cmd"][0],0.)
        for _ in range(8):
            self.xy[0]+=.021
            self.point_tick()
        for _ in range(15):self.assertFalse(self.point_tick()["valid"])
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertEqual(len(self.m.samples),3)

    def test_point_route_keeps_real_odom_jump_and_blocked_start_guards(self):
        fix=self.point_mode([2.,0.,0.])
        fix.correct.return_value=None
        for _ in range(9):self.assertFalse(self.point_tick()["valid"])
        self.m.planner.assert_not_called()
        fix.correct.return_value=np.zeros(3)
        for _ in range(14):p=self.point_tick()
        self.assertTrue(p["valid"])
        self.xy[0]=.5
        self.assertFalse(self.point_tick()["valid"])
        self.assertIsNone(self.m.outcome)
        self.assertIsNone(self.m.point_visit.origin)
        self.assertEqual(self.m.phase,"RELOCALIZING")
        self.assertIsNone(self.m.route)
        self.assertIsNone(self.m.last_pose)

    def test_station_turn_separates_camera_yaw_from_person_motion(self):
        from as2_agent.skills.side84 import SideReview
        from types import SimpleNamespace
        rows,cloud=self.station_people()
        def check(sign):
            review=SideReview()
            for i in range(3):
                stamp=(1+i)*100000000
                odom=np.array([0.,0.,sign*i*.022])
                review.update(dict(stamp_ns=stamp),cloud,SimpleNamespace(hits=[]),odom,None)
                row=dict(rows[2],box=[430+i*20,250,570+i*20,550],status="SPARSE")
                result=review.check(row,stamp,None,station=True)
            return result
        self.assertIsNotNone(check(1))
        self.assertIsNone(check(-1))

    def test_no_prior_no_motion(self):
        for _ in range(12):
            self.assertFalse(self.tick(False)["valid"])
        self.assertIsNone(self.m.outcome)

    def test_moving_station_continues_through_short_shift_dips(self):
        from as2_agent.inspection.cart99 import CartFix
        from depth43 import TL,ROT
        from scipy.spatial import cKDTree
        from as2_agent.localization import lidar86
        # Simulate a robot moving through a static scene at 10 Hz. Inject
        # only the shift score dips. Both ICP fits run on actual 3D arrays.
        world=np.random.default_rng(5).uniform([2.,-2.,.2],[5.,2.,2.2],(560,3))
        ref=(None,None,None,None,dict(zones=dict(MEETING=dict(polygon=[]))))
        fix=self.m.cart_fix=CartFix(self.m.pool,ref)
        fix.index=lidar86.Index.__new__(lidar86.Index)
        fix.index.tree=cKDTree(world)
        fix.index.view_counts=np.ones(len(world))
        def distinct(tree,points,pose,diag):
            weak=self.k>12 and self.k%5 in (0,1,2)
            diag["shift_margin"]=.0286 if weak else .055
            return not weak
        with patch.object(fix,"register",return_value=(np.zeros(3),"VERIFIED")), \
             patch.object(fix,"clear_pose",return_value=True), \
             patch('as2_agent.mapping.survey87.ViewHistory.distinct',side_effect=distinct):
            for i in range(1,43):
                self.xy[0]=max(0,i-12)*.012
                raw=(world-[self.xy[0],0,0]-TL)@ROT["CAD_Z90"]
                p=self.tick(False,raw=raw)
                self.m.pool.submit(lambda:None).result(timeout=2)
                if i>12:
                    self.assertTrue(p["valid"] and p["cmd"][0]>0,(i,self.r["seek57"]))
            self.assertEqual(fix.relative_fixes,18)
            self.assertEqual(fix.single_drops,0)
            self.assertFalse(self.tick(False,raw=raw+[0,10,0])["valid"])

    def test_approach_and_drop(self):
        for _ in range(14): p=self.tick()
        self.assertTrue(p["valid"],(p,self.r.get("seek57")))
        self.assertEqual(p["action57"],"BYPASS")
        self.assertFalse(self.tick(False)["valid"])
        self.assertFalse(self.m.bypass)

    def test_turn_drift_replans_from_settled_pose(self):
        self.m.goal_pose=[0.,.9,0.]
        self.m.route=[[0.,0.],[0.,.9]]
        self.m.planner=Mock(side_effect=lambda a,b:[a[:2],b[:2]])
        for _ in range(8):self.tick()
        self.xy[0]=.082
        for i in range(1,16):
            self.xy[2]=i*.1
            self.tick()
            self.assertEqual(self.m.phase,"BYPASS_TURN")
        self.xy[2]=np.pi/2
        self.assertFalse(self.tick()["valid"])
        self.assertEqual((self.m.phase,self.m.bad_legs),("STATION_REPLAN",0))
        self.tick()
        self.m.pool.submit(lambda:None).result(timeout=2)
        self.m.planner.assert_called_once_with(self.xy,self.m.goal_pose)

    def test_straight_leg_still_checks_cross_track_error(self):
        for _ in range(14):self.tick()
        self.assertTrue(self.m.pass_moving)
        self.xy[1]=.082
        self.assertFalse(self.tick()["valid"])
        self.assertEqual((self.m.phase,self.m.bad_legs),("BYPASS_INTERRUPTED",1))

    def test_pivot_without_yaw_progress_releases_leg(self):
        self.m.route=[[0.,0.],[0.,.9]]
        for _ in range(50):
            cmd=self.tick()
            if self.m.phase=="STATION_TURN_STALLED":break
        self.assertEqual(self.m.phase,"STATION_TURN_STALLED")
        self.assertFalse(cmd["valid"])
        self.assertIsNone(self.m.bypass)

    def test_cart_live_requires_fresh_icp_even_with_an_old_map_pose(self):
        from as2_agent.inspection.cart99 import CartFix
        fix=self.m.cart_fix=CartFix(self.m.pool,None)
        with patch.object(fix,"register",return_value=(np.zeros(3),"VERIFIED")), \
             patch.object(fix,"correct",return_value=np.zeros(3)) as fit:
            self.assertFalse(self.tick(False,reset="START")["valid"])
            self.assertIsNone(self.m.outcome)
            for _ in range(3):
                self.assertFalse(self.tick(False)["valid"])
            self.m.pool.submit(lambda:None).result(timeout=2)
            for _ in range(14):
                p=self.tick(False)
                self.m.pool.submit(lambda:None).result(timeout=2)
            self.assertTrue(p["valid"],(p,self.r.get("seek57")))
            self.assertGreater(p["cmd"][0],0.)
            fit.return_value=None
            self.assertFalse(self.tick(True)["valid"])
            self.assertIsNone(self.m.bypass)
            self.assertEqual(self.m.outcome,"LOCALIZATION_LOST")

    def test_cart_pose_disagreement_stops_before_start(self):
        from as2_agent.inspection.cart99 import CartFix
        fix=self.m.cart_fix=CartFix(self.m.pool,None)
        with patch.object(fix,"register",return_value=(np.ones(3),"VERIFIED")), \
             patch.object(fix,"correct",return_value=np.ones(3)):
            for _ in range(3):self.assertFalse(self.tick()["valid"])
            self.m.pool.submit(lambda:None).result(timeout=2)
            self.assertFalse(self.tick()["valid"])
            self.assertEqual(self.m.outcome,"POSE_CONFLICT")

    def test_cart_stops_drops_old_leg_and_replans_after_review(self):
        from as2_agent.inspection.cart99 import CartFix
        fix=self.m.cart_fix=CartFix(self.m.pool,None)
        fix.index=object()
        pose=np.zeros(3)
        with patch.object(fix,"register",return_value=(pose,"VERIFIED",dict(status="WEAK"))) as job, \
             patch.object(fix,"correct",return_value=pose) as fit:
            def tick():
                p=self.tick(False)
                self.m.pool.submit(lambda:None).result(timeout=2)
                return p
            for _ in range(14):p=tick()
            self.assertTrue(p["valid"])
            fit.return_value=None
            self.assertFalse(tick()["valid"])
            self.assertEqual(self.m.phase,"HOLD_FIX")
            self.assertFalse(tick()["valid"])
            self.assertEqual(self.m.phase,"RELOCALIZING")
            self.assertIsNone(self.m.bypass)
            self.assertIsNone(self.m.route)
            fit.return_value=pose
            for _ in range(7):self.assertFalse(tick()["valid"])
            self.assertEqual(job.call_count,2)
            for _ in range(8):p=tick()
            self.assertTrue(p["valid"])
            self.assertIsNone(self.m.outcome)
            self.assertEqual(self.m.result()["cart99"]["reviews"][-1]["trigger"],"LOCALIZATION_LOST")

    def test_turn_recovery_survives_ambiguous_burst_then_replans(self):
        from as2_agent.inspection.cart99 import CartFix
        fix=self.m.cart_fix=CartFix(self.m.pool,None)
        fix.index=object()
        pose=np.zeros(3)
        self.m.planner=Mock(side_effect=[[[0.,0.],[0.,.9]],[[0.,0.],[.9,0.]]])
        results=[(pose,"VERIFIED",dict(status="WEAK")),
                 (None,"NO_CONSENSUS",dict(status="SHIFT_UNRESOLVED")),
                 (pose,"VERIFIED",dict(status="WEAK",source="LOCAL_ICP",votes=[0,2]))]
        with patch.object(fix,"register",side_effect=results), \
             patch.object(fix,"correct",return_value=pose) as fit:
            def tick():
                p=self.tick(False)
                self.m.pool.submit(lambda:None).result(timeout=2)
                return p
            for _ in range(12):p=tick()
            self.assertEqual(p["action57"],"SCAN")
            fit.return_value=None
            for _ in range(2):self.assertFalse(tick()["valid"])
            self.assertIsNone(self.m.bypass)
            for _ in range(4):self.assertFalse(tick()["valid"])
            self.assertEqual(self.m.phase,"RELOCALIZING")
            self.assertIsNone(self.m.outcome)
            fit.return_value=pose
            for _ in range(4):self.assertFalse(tick()["valid"])
            self.assertIsNone(fix.review)
            self.assertIsNone(self.m.bypass)
            for _ in range(10):p=tick()
            self.assertEqual(p["action57"],"BYPASS")
            self.assertEqual(self.m.result()["cart99"]["recoveries"],1)

    def test_pose_arrival(self):
        self.xy[0]=.89
        for _ in range(24):
            self.assertFalse(self.tick()["valid"])
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertGreaterEqual(len(self.m.samples),3)

    def test_home_stops_in_zone_when_already_aligned(self):
        self.m.label="HOME"
        self.m.goal_pose=[.36,0.,.03]
        self.m.route=[[0.,0.],[.36,0.]]
        for _ in range(12):
            p=self.tick()
        self.assertGreater(p["cmd"][0],0.)
        self.xy[0]=.075
        for _ in range(5):
            self.assertFalse(self.tick()["valid"])
        self.assertEqual(self.m.outcome,"RETURNED")
        self.assertFalse(self.m.samples)

    def test_cart_also_stops_at_25cm_without_rolling_route(self):
        self.xy[0]=.65
        self.m.route=[[.65,0.],[.90,0.]]
        for _ in range(20):
            self.assertFalse(self.tick()["valid"])
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"OBSERVED")

    def test_atlas_robot_stops_and_collects_three_frames_inside_arrival_zone(self):
        self.m.label="ROBOT-C"
        self.point_mode([.28,0.,0.])
        for _ in range(30):
            cmd=self.point_tick()["cmd"]
            self.assertEqual(cmd[0],0)
            if self.m.outcome:break
        result=self.m.result()
        self.assertEqual((result["outcome"],result["samples"]),("OBSERVED",3))
        self.assertAlmostEqual(result["station_entry_m"],.28)

    def test_other_station_still_approaches_at_25cm(self):
        self.m.label="ROBOT-C"
        self.xy[0]=.65
        self.m.route=[[.65,0.],[.90,0.]]
        for _ in range(12):
            p=self.tick()
        self.assertGreater(p["cmd"][0],0.)

    def test_turn_to_view(self):
        self.xy[0]=.89
        self.m.goal_pose=[.90,0.,.5]
        for _ in range(12): p=self.tick()
        self.assertEqual(p["action57"],"SCAN")
        self.assertGreater(p["cmd"][2],0)

    def test_teach_never_moves(self):
        self.m.operation="teach"
        for _ in range(18):self.assertFalse(self.tick()["valid"])
        self.assertEqual(self.m.outcome,"LOCATED")

    def test_still_registration_requires_fresh_repeats_and_never_feeds_visit(self):
        from types import SimpleNamespace
        from scipy.spatial import cKDTree
        ref=np.zeros(3)
        pts=np.argwhere(np.ones((8,8),bool))*2+[12,-8]
        base=Path("as2_shared/lab/current.npz")
        c=SimpleNamespace(published=(1,ref,ref,(), "lab"),prior=(ref,ref,cKDTree(pts),1),
                          base=base,hyp=(base,ref,b"x"*32),local_epoch=1,explicit="lab",
                          status="ALIGNED",source=str(base),conflicts70=0,disputed76=None,
                          history76=None,inconsistent76=None)
        self.m.revision=(b"x"*32).hex()
        self.m.operation="teach"
        for k in range(1,7):
            _,g=scanframe(k,0.,"LOST")
            g.diag["odom30"]=ref
            g.place_features=pts[k%2::2]
            self.m.verify_still(g,c)
        self.assertIsNotNone(self.m.station_fix)
        self.assertEqual(self.m.station_fix[2],64)
        self.assertFalse(hasattr(c,"proof70"))
        self.m.operation="visit"
        self.m.verify_still(g,c)
        self.assertIsNone(self.m.station_fix)
        self.assertFalse(self.m.station_scans)
        self.m.operation="teach"
        c.conflicts70=1
        self.m.verify_still(g,c)
        self.assertFalse(self.m.station_scans)

    def test_manual_turn_teaches_original_view_in_map_frame(self):
        self.m.operation="teach-turn"
        self.xy=[.0,.0,0.]
        for _ in range(9):self.assertFalse(self.tick(False)["valid"])
        self.assertIsNotNone(self.m.teach_origin)
        for yaw in np.arange(.05,1.51,.05):
            self.xy=[.02,0.,yaw]
            self.assertFalse(self.tick(False)["valid"])
        self.xy=[.02,0.,np.pi/2]
        with patch('as2_agent.inspection.station85.valid_pose',return_value=[4.,5.,-np.pi]):
            for i in range(10):
                r,g=scanframe(self.k+1+i,0.,"LOST")
                g.diag["odom30"]=self.xy
                self.m.observe(r,[],b"jpeg",points=np.ones((5,3)))
                self.assertIsNone(self.m.inspect57(r,g,object()))
                if self.m.outcome:break
        self.assertEqual(self.m.outcome,"LOCATED")
        np.testing.assert_allclose(self.m.observed_pose,[4.,4.98,np.pi/2],atol=1e-6)

    def test_teach_turn_relocalizes_after_gyro_limit_and_heading_wrap(self):
        states=self.turn_states()
        self.m.operation="teach-turn"
        self.m.epoch=10
        self.m.teach_origin=np.array([0.,0.,2.55])
        self.m.teach_last=(self.m.teach_origin.copy(),1_000_000_000)
        self.m.teach_state_t=1.
        self.m.last_pose=[1.,2.,.4]
        for i in range(2,20,2):
            self.m.note_turn(states[max(0,i-4):i+1],"FEEDBACK_LIMIT")
        self.m.note_turn(states[-5:],None)
        r,g=scanframe(20,0.,"LOST")
        g.diag.update(odom30=[0.,0.,states[-1]["heading"]],state_t=2.,map47=dict(epoch=20,reset="INVALID_INPUT"))
        self.m.observe(r,[],b"jpeg",points=np.ones((5,3)))
        self.assertIsNone(self.m.inspect57(r,g,object()))
        self.assertIsNone(self.m.outcome)
        self.assertIsNone(self.m.last_pose)
        self.assertEqual(self.m.epoch,20)
        self.assertEqual(self.m.teach_still,0)
        self.assertEqual(self.m.result()["turn_updates"],1)
        np.testing.assert_allclose(self.m.teach_origin,[0,0,2.55])
        with patch('as2_agent.inspection.station85.valid_pose',return_value=[4.,5.,1.5]):
            for i in range(21,36):
                r,g=scanframe(i,0.,"LOST")
                g.diag.update(odom30=[0.,0.,states[-1]["heading"]],state_t=i*.1,
                              map47=dict(epoch=20,reset=None))
                self.m.observe(r,[],b"jpeg",points=np.ones((5,3)))
                self.assertIsNone(self.m.inspect57(r,g,object()))
                if self.m.outcome:break
        self.assertEqual(self.m.outcome,"LOCATED")
        np.testing.assert_allclose(self.m.observed_pose,[4.,5.,0.],atol=1e-6)

    def test_visit_never_bridges_turn_reset(self):
        self.m.epoch=10
        self.m.note_turn(self.turn_states(),"FEEDBACK_LIMIT")
        self.assertFalse(self.m.turn_rows)
        r,g=scanframe(20,0.,"LOST")
        g.diag.update(map47=dict(epoch=20,reset="INVALID_INPUT"))
        self.m.observe(r,[],b"jpeg",points=np.ones((5,3)))
        self.assertIsNone(self.m.inspect57(r,g,object()))
        self.assertEqual(self.m.outcome,"MAP_RESET")

    def test_turn_needs_continuous_agreeing_feedback(self):
        from as2_agent.inspection.station85 import continuous_turn
        rows=self.turn_states()
        def valid(items):
            return continuous_turn(items,[0,0,2.55],[0,0,rows[-1]["heading"]],[0,0,2.55])
        self.assertTrue(valid(rows))
        self.assertFalse(valid(rows[:8]+rows[11:]))
        for change in (dict(gyro=-1.),dict(position=[.18,0.,0.]),dict(error=1),
                       dict(heading=float("nan")),dict(source_ns=0)):
            self.assertFalse(valid(rows[:8]+[dict(rows[8],**change)]+rows[9:]))

    def test_manual_turn_rejects_odometry_jump(self):
        self.m.operation="teach-turn"
        for _ in range(9):self.assertFalse(self.tick(False)["valid"])
        self.xy=[1.,0.,0.]
        self.assertFalse(self.tick(False)["valid"])
        self.assertEqual(self.m.outcome,"POSE_JUMP")
        self.assertIsNone(self.m.observed_pose)

    def test_manual_turn_does_not_bridge_sensor_gap(self):
        self.m.operation="teach-turn"
        for _ in range(9):self.tick(False)
        self.k+=10
        self.assertFalse(self.tick()["valid"])
        self.assertEqual(self.m.outcome,"ODOM_UNCERTAIN")
        self.assertIsNone(self.m.observed_pose)

    def test_manual_turn_preserves_view_until_stable_fix(self):
        self.m.operation="teach-turn"
        self.m.label="MEETING-C"
        with patch.object(self.m,"pin_view") as view:
            for _ in range(9):self.tick(False)
            self.assertEqual(view.call_count,1)
            for _ in range(10):self.tick()
            self.assertEqual(self.m.outcome,"LOCATED")
            self.assertEqual(view.call_count,1)

    def test_corner(self):
        v=next_leg([[0.,0.],[.3,0.],[.3,1.]], [0.,0.,0.])
        np.testing.assert_allclose(v,[.3,0.])

    def test_unvalidated_start_never_authorizes(self):
        self.m.starts=[[.7,.1,0.]]
        for _ in range(10): self.assertFalse(self.tick()["valid"])
        self.assertEqual(self.m.outcome,"OUTSIDE_PILOT")

    def test_registered_snapshot_to_capture(self):
        from as2_agent.inspection.pose85 import valid_pose as real_pose
        self.m.revision="d"*64
        self.m.goal_pose=[0,0,0]
        def registered(r,revision):
            d=r["path"]
            epoch=d["map47"]["epoch"]
            stamp=d["scan_ns"]=r["stamp_ns"]
            r["place57"]=dict(name="lab",revision85="d"*64,epoch=epoch,
                pose85=dict(pose=[0,0,0],verified_ns=stamp,scan_ns=stamp,epoch=epoch,site="lab"))
            return real_pose(r,map_revision=revision)
        with tempfile.TemporaryDirectory() as tmp:
            self.m.sample_dir=Path(tmp)
            for _ in range(30):
                self.k+=1
                r,g=scanframe(self.k,0.,"LOST")
                r["detector_count"]=0
                self.m.observe(r,[],b"example",points=np.ones((5,3)))
                with patch('as2_agent.inspection.station85.valid_pose',side_effect=registered):
                    p=self.h.controller.step(r,g,search=self.m)
                    self.m.constrain(r,p)
                self.assertFalse(p["valid"])
                if self.m.outcome:break
            self.m.save_samples(None)
            self.assertEqual(len(list(Path(tmp).glob("*.npz"))),3)


class _VisualReplay(Station):
    """Offline adapter for historical detections and shared object-route checks.
    Real station sessions never load the visual obstacle policy.
    """
    def __init__(self,*args,**kwargs):
        from tests_visual85 import People
        from as2_agent.following.pedestrian_review import PersonReview
        super().__init__(*args,**kwargs)
        self.obstacles=self.people=People()
        self.person_review=PersonReview(None)
        self.obstacles.bind=self.bind_visual

    def observe(self,r,boxes,jpeg,*,points=None,pedestrians=(),person_info=(),**kwargs):
        from depth43 import project_pair
        super().observe(r,boxes,jpeg,points=points)
        r["mission78"].pop("obstacle_source")
        self.people.observe(project_pair(points) if pedestrians else None,pedestrians,points,person_info)
        r["mission78"]["people"]=self.people.rows

    def start_point_visit(self,fix,room=(),*,max_forward=.30):
        from tests_visual85 import VisualRoute
        super().start_point_visit(fix,room,max_forward=max_forward)
        self.route80=VisualRoute(point_goal=True,max_forward=max_forward)

    def bind_visual(self,r,g,s):
        self.people.update(r,np.asarray(g.diag["odom30"]),s,person_review=self.person_review,jpeg=self.pair[0])
        return self.people.scene(s)


class VisualRouteReplay(_VisitFixture,unittest.TestCase):
    station_class=_VisualReplay

    def test_station_checks_uncertain_side_on_actual_arc_and_rechecks_packet(self):
        from as2_agent.navigation.proof57 import mission_clear
        self.point_mode([2.,0.,0.])
        for _ in range(14): self.point_tick()
        side=dict(id=33,confidence=.89,status="LOW_COVERAGE",box=[600,335,655,492])
        for _ in range(6):
            p=self.tick(False,observations=([side],self.station_people(1.35)[1]))
        self.assertTrue(p["valid"],self.r["mission78"]["people"])
        self.assertGreater(p["cmd"][0],0.)
        q=p["proof57"]
        sample=q["mission80"]["sectors"][0]
        self.assertTrue(sample["route85"])
        self.assertIsNone(self.r["mission78"]["people"][0].get("x"))
        self.assertFalse(mission_clear(q,[.12,0.,.18]))
        self.assertTrue(mission_clear(q,[.12,0.,-.18]))
        sample["scans"][-1][1]=.80
        self.assertFalse(verified(p,auto_search=True))
        near=dict(side,torso_min85=[2.9,.76])
        self.assertFalse(self.tick(False,observations=([near],self.station_people(3.)[1]))["valid"])
        for cloud in [self.station_people(.9)[1],self.station_people(3.,hole=True)[1],None]:
            self.assertFalse(self.tick(False,observations=([side],cloud))["valid"])

    def test_station_two_boxes_do_not_turn_one_missing_id_into_a_global_hold(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        # Observations in the CART-C report, frame 1929.
        person=dict(id=33,status="OK",confidence=.835,box=[408,47,715,627],x=1.69,y=1.07)
        other=dict(id=None,status="PROJECTION_DISAGREEMENT",confidence=.705,box=[396,61,508,620])
        _,cloud=self.station_people(3.)
        for _ in range(8):p=self.tick(False,observations=([person,other],cloud))
        self.assertTrue(p["valid"],self.r["mission78"]["people"])
        self.assertEqual(p["proof57"]["detectors"],2)
        self.assertEqual(len(p["proof57"]["mission80"]["people"]),1)
        self.assertEqual(len(p["proof57"]["mission80"]["sectors"]),1)
        self.assertFalse(self.tick(False,observations=([person,other],self.station_people(.85)[1]))["valid"])
        for _ in range(5):
            p=self.tick(False,observations=([person,dict(other,box=[805,90,1100,880])],cloud))
            self.assertFalse(p["valid"])

    def test_station_checks_an_arc_away_from_an_unresolved_flank(self):
        from as2_agent.navigation.proof57 import mission_clear
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        side=dict(id=33,confidence=.89,status="LOW_COVERAGE",box=[600,335,655,492])
        _,cloud=self.station_people(1.25)
        for _ in range(6):p=self.tick(False,observations=([side],cloud))
        self.assertTrue(p["valid"],self.r["seek57"])
        self.assertEqual(self.r["seek57"]["phase"],"SIDE_AVOID")
        self.assertLess(p["cmd"][2],0.)
        self.assertGreater(p["cmd"][0],0.)
        self.assertFalse(mission_clear(p["proof57"],[.12,0.,0.]))
        with patch('as2_agent.skills.mission_route80.assess',return_value="COLLISION"):
            self.assertFalse(self.tick(False,observations=([side],cloud))["valid"])

    def test_uncertain_central_box_needs_both_projection_minima_and_clear_route(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        person=dict(id=33,confidence=.89,status="LOW_COVERAGE",box=[825,80,1050,660])
        _,cloud=self.station_people(3.)
        for ranges in (None,[.9,3.],[3.,.9],[3.,3.]):
            for _ in range(4):
                p=self.tick(False,observations=([dict(person,torso_min85=ranges)],cloud))
            self.assertEqual(p["valid"],ranges==[3.,3.],self.r["mission78"]["people"])
        del p["proof57"]["mission80"]["sectors"][0]["torso_min85"]
        self.assertFalse(verified(p,auto_search=True))

    def test_stationary_torso_noise_does_not_create_a_walking_track(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14): self.point_tick()
        _,cloud=self.station_people(3.)
        side=dict(id=4,status="OK",confidence=.9,box=[310,245,550,670],x=.90,y=1.17)
        for y in [1.17,1.14,1.17,1.14,1.17,1.14]:
            p=self.tick(False,observations=([dict(side,y=y)],cloud))
        row=self.r["mission78"]["people"][0]
        self.assertEqual(row["motion_state"],"STILL_PERSON")
        self.assertEqual(row["velocity"],[0.,0.])
        self.assertAlmostEqual(row["velocity_raw85"][1],-.30)
        self.assertTrue(p["valid"],(row,self.r["seek57"]))
        self.assertEqual(p["proof57"]["mission80"]["people"][0][3:],[0.,0.])
        # A new step towards the path must not wait five more scans.
        p=self.tick(False,observations=([dict(side,y=1.03)],cloud))
        self.assertEqual(p["cmd"][:2],[0.,0.])
        self.assertLess(self.r["mission78"]["people"][0]["velocity"][1],-1.)
        # A checked turn away can fit at 1.03 m. Move into its swept path.
        p=self.tick(False,observations=([dict(side,y=.85)],cloud))
        self.assertFalse(p["valid"])
        for _ in range(8):
            p=self.tick(False,observations=([dict(side,x=.80,y=0.)],cloud))
        self.assertEqual(self.r["mission78"]["people"][0]["motion_state"],"STILL_PERSON")
        self.assertFalse(p["valid"])

    def test_station_edge_crossing_uses_torso_position_before_extrapolating(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14): self.point_tick()
        _,cloud=self.station_people(3.)
        edge=dict(id=4,status="OK",confidence=.9,box=[0,245,200,670],x=.9,edge_side=1)
        for y in [1.17,1.14,1.17,1.14,1.17,1.14]:
            p=self.tick(False,observations=([dict(edge,y=y)],cloud))
        self.assertTrue(p["valid"],self.r["mission78"]["people"])
        self.assertEqual(self.r["mission78"]["people"][0]["motion_state"],"STILL_PERSON")
        p=self.tick(False,observations=([dict(edge,y=1.01)],cloud))
        self.assertFalse(p["valid"])
        self.assertEqual(self.r["mission78"]["people"][0]["status"],"EDGE_CROSSING")

    def test_route_only_side_proof_keeps_approaching_and_hidden_obstacles(self):
        from depth43 import TL
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        side=dict(id=6,confidence=.61,status="SPARSE",box=[600,335,655,492])
        for distance in (3.,3.,3.,2.91):
            p=self.tick(False,observations=([side],self.station_people(distance)[1]))
        self.assertTrue(p["valid"],self.r["mission78"]["people"])
        sample=p["proof57"]["mission80"]["sectors"][0]
        self.assertTrue(sample["route85"])
        sample["scans"][-1][1]=2.5
        self.assertFalse(verified(p,auto_search=True))
        for distance in (2.2,1.5,.9):
            self.assertFalse(self.tick(False,observations=([side],self.station_people(distance)[1]))["valid"])
        _,cloud=self.station_people(3.)
        # The fallback must count a near return even outside the silhouette.
        side.update(status="LOW_COVERAGE")
        for _ in range(6):
            p=self.tick(False,observations=([side],np.vstack([cloud,TL+[.64,.50,-.10]])))
            self.assertFalse(p["valid"])

    def test_static_person_with_ambiguous_depth_is_checked_against_the_route(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        _,cloud=self.station_people(3.)
        # Two observations of track 6 during the CART-C run.
        side=dict(id=6,confidence=.6597,status="MIXED_DEPTH",box=[600,335,655,492],
                  qwen_person="STILL_PERSON")
        for _ in range(4):p=self.tick(False,observations=([side],cloud))
        self.assertTrue(p["valid"],self.r["mission78"]["people"])
        self.assertGreater(p["cmd"][0],0.)
        near=self.station_people(.80)[1]
        self.assertFalse(self.tick(False,observations=([side],near))["valid"])
        for _ in range(4):
            self.assertFalse(self.tick(False,observations=([dict(side,qwen_person="MOVING_PERSON")],cloud))["valid"])

    def test_position_unknown_alone_does_not_hold_but_unclear_route_does(self):
        from as2_agent.following.pedestrian_review import PersonReview
        from as2_agent.navigation.field56 import cue
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        self.m.person_review=PersonReview(None)
        side=dict(id=6,confidence=.66,status="MIXED_DEPTH",box=[600,335,655,492])
        for _ in range(6):
            p=self.tick(False,observations=([side],self.station_people(3.)[1]))
        self.assertEqual(self.r["mission78"]["people"][0]["motion_state"],"POSITION_UNKNOWN")
        self.assertTrue(p["valid"])
        self.assertGreater(p["cmd"][0],0.)
        p=self.tick(False,observations=([side],self.station_people(2.5)[1]))
        self.assertFalse(p["valid"])
        self.assertEqual(self.r["seek57"]["phase"],"PERSON_UNCERTAIN")
        self.assertEqual(self.r["mission78"]["people"][0]["review"],"SIDE_CLOSING")
        self.assertIn("3.00→3.00→2.50",cue(self.r,{})[1])
        self.assertNotIn("行人在移动",cue(self.r,{})[1])

    def test_far_conflicting_layers_and_wall_need_actual_range_and_clear_scans(self):
        from as2_agent.navigation.field56 import cue
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        _,cloud=self.station_people(3.)
        for status,box in (("TWO_LAYERS",[852,329,934,462]),("POSSIBLE_WALL",[600,335,655,492])):
            row=dict(id=6,confidence=.37,status=status,box=box,torso_min85=[3.,3.1])
            for _ in range(6):p=self.tick(False,observations=([row],cloud))
            self.assertTrue(p["valid"],self.r["mission78"]["people"])
            sample=p["proof57"]["mission80"]["sectors"][0]
            sample["torso_min85"]=[.7,3.]
            self.assertFalse(verified(p,auto_search=True))
            for bad in ([.7,3.],None):
                self.assertFalse(self.tick(False,observations=([dict(row,torso_min85=bad)],cloud))["valid"])
                self.assertIn("框内最近回波 0.70" if bad else "两组投影",cue(self.r,{})[1])
            self.assertFalse(self.tick(False,observations=([row],self.station_people(.8)[1]))["valid"])

    def test_point_side_ambiguous_layers_can_clear_but_not_across_path(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        _,cloud=self.station_people()
        for status in ("MIXED_DEPTH","TWO_LAYERS","WIDE_DEPTH"):
            row=dict(id=9,confidence=.41,status=status,box=[1572,351,1870,713])
            for _ in range(4):p=self.tick(False,observations=([row],cloud))
            self.assertTrue(p["valid"],self.r["mission78"]["people"])
            self.assertEqual(len(p["proof57"]["mission80"]["sectors"]),1)
        for change in (dict(confidence=.71),dict(box=[800,320,1100,700])):
            p=self.tick(False,observations=([dict(row,status="MIXED_DEPTH",**change)],cloud))
            self.assertFalse(p["valid"])

    def test_static_hint_can_propose_a_detour_but_never_clear_the_original_command(self):
        from as2_agent.following.pedestrian_review import PersonReview
        from concurrent.futures import Future
        from depth43 import TL
        self.point_mode([2.,0.,0.])
        for _ in range(14): self.point_tick()
        future=Future()
        self.m.person_review=PersonReview(lambda clip:future)
        row=dict(id=9,status="TWO_LAYERS",confidence=.41,box=[1572,351,1870,713])
        _,cloud=self.station_people()
        a=np.deg2rad(-52.)
        def tick(radius=1.04):
            post=np.array([[radius*np.cos(a),radius*np.sin(a),h] for h in np.linspace(-.1,.1,15)])+TL
            return self.tick(False,observations=([row],np.vstack([cloud,post])))
        for i in range(5):
            self.assertFalse(tick()["valid"])
        future.set_result("STATIC_OBJECT")
        # Force a new laser patch, not enough history to call it stationary.
        self.m.people.side.returns.clear()
        p=tick()
        self.assertTrue(p["valid"],self.r["mission78"]["people"])
        self.assertEqual(self.r["seek57"]["avoid_source"],"STATIC_OBJECT")
        self.assertGreater(p["cmd"][2],0.)
        sector=p["proof57"]["mission80"]["sectors"][0]
        from as2_agent.navigation.proof57 import side_review_reason
        self.assertEqual(side_review_reason(sector,p["proof57"]["stamp"],[.12,0.,0.],.56,
                                           station=True),"SIDE_NEAR")
        sector["scans"][2][1]=.4
        self.assertFalse(verified(p,auto_search=True))
        self.assertFalse(tick(.73)["valid"])
        row.update(id=10)
        self.assertFalse(tick()["valid"])

    def test_point_right_waypoint_still_tries_clear_progress_before_waiting(self):
        from depth43 import TL
        self.point_mode([1.15,-.43,0.])
        for _ in range(14):self.point_tick()
        _,cloud=self.station_people()
        row=dict(id=9,confidence=.41,box=[1572,351,1870,713])
        for i in range(10):
            row.update(status=("WIDE_DEPTH","MIXED_DEPTH","TWO_LAYERS")[i%3])
            a=np.deg2rad(-52.)
            post=np.array([[1.08*np.cos(a),1.08*np.sin(a),h] for h in np.linspace(-.1,.1,15)])+TL
            p=self.tick(False,observations=([row],np.vstack([cloud,post])))
        self.assertEqual(self.r["seek57"]["phase"],"SIDE_AVOID")
        self.assertGreater(p["cmd"][0],0.)
        self.assertGreaterEqual(p["cmd"][2],0.)
        self.assertLess(self.r["seek57"]["blocked_cmd"][2],0.)
        self.assertFalse(self.tick(False,observations=([row],self.station_people(.8)[1]))["valid"])

    def test_point_side_track_survives_depth_status_change_but_not_near_return(self):
        self.point_mode([2.,0.,0.])
        for _ in range(12):self.point_tick()
        rows,cloud=self.station_people()
        side=dict(rows[2],box=[155,290,300,535],status="OK",x=3.,y=3.)
        for _ in range(4):
            p=self.tick(False,observations=([side],cloud))
        self.assertTrue(p["valid"],self.r["seek57"])
        sparse=dict(side,status="SPARSE")
        p=self.tick(False,observations=([sparse],cloud))
        self.assertTrue(p["valid"],self.r["mission78"])
        self.assertTrue(self.tick(False,observations=([side],cloud))["valid"])
        near=self.station_people(.92)[1]
        self.assertFalse(self.tick(False,observations=([sparse],near))["valid"])

    def test_point_clipped_pillar_rechecks_turn_and_resumes(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        row,cloud=self.clipped_pillar()
        for i in range(8):
            p=self.tick(False,observations=([row],cloud))
            if i<4:self.assertFalse(p["valid"])
        obs=self.r["mission78"]["people"][0]
        self.assertEqual(obs["side_motion"],"STABLE_RETURN")
        self.assertEqual(obs["return_projection"],"OUTSIDE_BOX")
        self.assertEqual(p["cmd"],[0.,0.,-.18],self.r["seek57"])
        self.assertEqual(self.r["mission78"]["plan"]["cmd"],p["cmd"])
        self.assertTrue(self.r["mission78"]["people_resolved"])
        p["proof57"]["mission80"]["sectors"][0]["scans"][-1][1]=.86
        self.assertFalse(verified(p,auto_search=True))
        for _ in range(23):
            p=self.tick(False,observations=([row],cloud))
        self.assertFalse(p["valid"],"a jammed pivot must not spin indefinitely")
        self.assertGreater(self.point_tick()["cmd"][0],0.)

    def test_point_side_avoidance_needs_current_coverage_and_clear_sweep(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        row,cloud=self.clipped_pillar(side=-1)
        for i in range(8):
            self.assertFalse(self.tick(False,observations=([dict(row,id=i+1)],cloud))["valid"])
        for _ in range(8):
            self.assertFalse(self.tick(False,observations=([row],cloud[-9:]))["valid"])
        with patch('as2_agent.skills.mission_route80.assess',return_value="COLLISION"):
            for _ in range(10):
                self.assertFalse(self.tick(False,observations=([row],cloud))["valid"])
        p=self.tick(False,observations=([row],cloud))
        self.assertEqual(p["cmd"],[0.,0.,.18],self.r["seek57"])
        near=self.clipped_pillar(.86,-1)[1]
        self.assertFalse(self.tick(False,observations=([row],near))["valid"])

    def test_point_side_prefers_clear_arc_and_keeps_other_people(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        row,cloud=self.clipped_pillar(1.09)
        row.update(chair_overlap=.8)
        for _ in range(8):
            p=self.tick(False,observations=([row],cloud))
        self.assertEqual(p.get("action57"),"APPROACH",self.r["seek57"])
        self.assertLess(p["cmd"][2],0.)
        self.assertEqual(self.r["seek57"]["phase"],"SIDE_AVOID")
        central=dict(id=4,status="OK",box=[850,220,1060,910],confidence=.97,x=.86,y=0.)
        for _ in range(4):
            self.assertFalse(self.tick(False,observations=([row,central],cloud))["valid"])

    def test_point_tiny_far_box_needs_range_and_continuity(self):
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        tiny=dict(id=5,box=[947,429,974,503],confidence=.82,status="SMALL")
        for _ in range(4):
            p=self.tick(False,observations=([tiny],self.station_people(3.)[1]))
        self.assertGreater(p["cmd"][0],0.,self.r["mission78"])
        p["proof57"]["mission80"]["sectors"][0]["scans"][-1][1]=1.60
        self.assertFalse(verified(p,auto_search=True))
        self.assertFalse(self.tick(False,observations=([tiny],self.station_people(.82)[1]))["valid"])
        for _ in range(4):
            self.assertFalse(self.tick(False,observations=([tiny],self.station_people(3.,hole=True)[1]))["valid"])

    def test_clipped_profile_preserves_measured_angles_and_distance(self):
        from depth43 import TL
        from as2_agent.navigation.grid50 import rot
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        row,cloud=self.clipped_pillar()
        cloud[-9:,:2]=(cloud[-9:,:2]-TL[:2])@rot(np.deg2rad(14.)).T+TL[:2]
        for _ in range(8):
            p=self.tick(False,observations=([row],cloud))
        self.assertGreater(p["cmd"][0],0.,self.r["seek57"])
        self.assertLess(p["cmd"][2],0.)
        sample=p["proof57"]["mission80"]["sectors"][0]
        sample["radii"]=[2.]*len(sample["radii"])
        self.assertFalse(verified(p,auto_search=True))

    def test_point_actuator_does_not_immediately_turn_back_into_edge(self):
        from depth43 import TL,ROT
        from as2_agent.navigation.grid50 import rot
        self.point_mode([2.,-.30,0.])
        h,step=self.point_actuator()
        for _ in range(20):step()
        # A 1.095 m surface gives a conservative ~1.03 m sector minimum
        # after including the rounded confirmed map cell and its extent.
        row,cloud=self.clipped_pillar(1.095)
        mask=np.zeros((1080,1920),np.uint8)
        mask[323:590,:117]=1
        origin=h.xy.copy()
        yaw=h.yaw
        post=cloud[-9:,:2]@rot(yaw).T+origin
        chair=origin+rot(yaw)@np.array([1.75,3.031])
        turns=0
        for _ in range(90):
            bearing=np.arctan2(*((chair-h.xy)@rot(h.yaw))[::-1])
            if bearing>np.deg2rad(66):
                step(post[0].tolist())
            else:
                body=cloud.copy()
                body[-9:,:2]=(post-h.xy)@rot(h.yaw)
                h.feed(obstacle=post[0].tolist(),people=1,points=(body-TL)@ROT["CAD_Z90"],pedestrians=[(3,mask)],
                       person_info=[row],configure=h.recovery_scan)
                self.m.pool.submit(lambda:None).result(timeout=2)
            turns+=int(h.guard.last[2]<-.1)
            if h.xy[0]-origin[0]>.85 and np.linalg.norm(h.xy-[2.,-.30])>.30:
                self.assertGreater(h.guard.last[0],0.)
        self.assertGreater(turns,0)
        self.assertGreater(h.xy[0]-origin[0],.85)
        self.assertLessEqual(np.linalg.norm(h.xy-[2.,-.30]),.30)
        self.assertEqual(h.guard.last[0],0.)

    def test_qwen_opinion_can_suggest_a_turn_but_cannot_clear_a_post(self):
        from as2_agent.following.pedestrian_review import PersonReview
        from concurrent.futures import Future
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        future=Future()
        self.m.person_review=PersonReview(lambda clip:future)
        row,cloud=self.clipped_pillar()
        row["confidence"]=.81
        for _ in range(8):
            self.assertFalse(self.tick(False,observations=([row],cloud))["valid"])
        future.set_result("STATIC_OBJECT")
        p=self.tick(False,observations=([row],cloud))
        self.assertEqual(self.r["mission78"]["people"][0]["qwen_person"],"STATIC_OBJECT")
        self.assertEqual(p["cmd"],[0.,0.,-.18])
        self.assertEqual(p["proof57"]["mission80"]["sectors"][0]["track"],3)
        near=self.clipped_pillar(.84)[1]
        self.assertFalse(self.tick(False,observations=([row],near))["valid"])

    def test_clipped_display_distinguishes_sector_from_person_range(self):
        from as2_agent.navigation.field56 import cue
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        row,cloud=self.clipped_pillar()
        row.update(chair_overlap=.83)
        for _ in range(3):
            self.tick(False,observations=([row],cloud))
        obs=self.r["mission78"]["people"][0]
        self.assertEqual(obs["box_depth"],"OUTSIDE_PROJECTION")
        msg=cue(self.r,{})[1]
        for value in ("51%","框内距离未知","侧方","1.03","座椅"):
            self.assertIn(value,msg)
        self.assertNotIn("2.00",msg)

    def test_point_visit_without_pedestrian_maintains_side_scan_history(self):
        from depth43 import ROT,TL
        self.point_mode([2.,0.,0.])
        for _ in range(14):self.point_tick()
        rows,cloud=self.station_people()
        raw=(cloud-TL)@ROT["CAD_Z90"]
        for _ in range(3):self.tick(False,raw=raw)
        p=self.tick(False,observations=([rows[0]],cloud))
        self.assertTrue(p["valid"],self.r["mission78"])

    def test_station_small_boxes_use_measured_space_and_current_proof(self):
        people=self.station_people()
        for _ in range(12):
            p=self.tick(observations=people)
            self.m.pool.submit(lambda:None).result(timeout=2)
        self.assertEqual(p.get("action57"),"BYPASS",self.r["mission78"])
        self.assertEqual(len(p["proof57"]["mission80"]["sectors"]),3)
        p["proof57"]["mission80"]["sectors"][1]["scans"][-1][0]-=1
        self.assertFalse(verified(p,auto_search=True))
        self.assertFalse(self.tick(observations=self.station_people(1.06))["valid"])
        for _ in range(5):
            self.assertFalse(self.tick(observations=self.station_people(hole=True))["valid"])

    def test_station_turn_checks_actual_turn_and_preserves_near_field(self):
        self.m.route=[[0.,0.],[0.,.9]]
        self.m.goal_pose=[0.,.9,0.]
        for _ in range(12):
            p=self.tick(observations=self.station_people(1.10))
            self.m.pool.submit(lambda:None).result(timeout=2)
        self.assertEqual(p.get("action57"),"SCAN",self.r["mission78"])
        self.assertEqual(p["cmd"][0],0.)
        p["proof57"]["mission80"]["sectors"][0]["scans"][-1][1]=.65
        self.assertFalse(verified(p,auto_search=True))
        self.assertFalse(self.tick(observations=self.station_people(1.01))["valid"])

class Runner(unittest.TestCase):
    def test_status_reports_selected_patrol_and_home_without_legacy_trial(self):
        from as2_agent.inspection import lab85 as lab
        from as2_agent.inspection import patrol99
        import io
        from contextlib import redirect_stdout
        data=dict(stage=8,revision="test-revision",stations={"CART-C":[0,0,0]},
                  zones={key:dict(polygon=[]) for key in lab.ZONE_NAMES})
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"reports"/"mapping99"/"cleaned"
            folder.mkdir(parents=True)
            (folder.parent/"default_patrol.txt").write_text("cleaned\n")
            output=io.StringIO()
            with patch.object(lab,"ROOT",Path(tmp)),redirect_stdout(output), \
                 patch.object(lab,"selected_map",return_value=(folder,data)) as selected, \
                 patch.object(patrol99,"read_home",return_value=dict(pose=[1.,2.,0.])) as home:
                self.assertEqual(lab.main(["status"]),0)
            selected.assert_called_once_with(folder)
            home.assert_called_once_with(folder,data)
            self.assertIn("固定返回点",output.getvalue())
            self.assertNotIn("validation-cart.json",output.getvalue())

    def test_station_private_floor_handoff_and_media_after_child_exit(self):
        from as2_agent.inspection import lab85 as lab
        from concurrent.futures import ThreadPoolExecutor
        seen=[]
        def child(cmd,**kwargs):
            env=kwargs["env"]
            tmp=Path(env["AS2_LAB_SCRATCH"])
            token=cmd[cmd.index("--mission-id")+1]
            self.assertEqual(env["AS2_REVIEW_EXPORT85"],token)
            previous=tmp/"previous_floor.json"
            seen.append(previous.read_bytes() if previous.exists() else None)
            (tmp/"stopped_floor.json").write_bytes(b'{"revision":"lab"}')
            folder=lab.ROOT/"runs"/("AS2_R6_63_mission_"+token)/"report"
            folder.mkdir(parents=True)
            result=dict(station="EXT-B-C",operation="visit",revision="lab",outcome="OBSERVED")
            recording=dict(camera=12,interval_s=3.,review_export85=True,error=None)
            (folder/"summary.json").write_text(json.dumps(dict(preview=False,mission78=result,recording66=recording)))
            np.savez(tmp/"0.npz",jpeg=np.array([1],np.uint8),points=np.zeros((1,3)),
                     pose=np.zeros(3),captured_at="today",stamp_ns=42)
            return Mock(returncode=0)
        with tempfile.TemporaryDirectory() as tmp,patch.object(lab,"ROOT",Path(tmp)), \
             patch.object(sys.stdin,"isatty",return_value=True),patch.object(lab,"authorize",return_value="station_auto"), \
             patch.object(lab,"_last_floor85",None),patch.object(lab.subprocess,"run",side_effect=child), \
             patch.object(lab.cv2,"imdecode",return_value=np.zeros((2,2,3),np.uint8)),patch.object(lab,"_review_export") as export:
            for domain in (0,0,1):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    lab.station_session(dict(revision="lab"),"EXT-B-C","visit","test",domain,live=True,
                                        atlas=Path(tmp),auto_station=True,media=pool)
            self.assertEqual(seen,[None,b'{"revision":"lab"}',None])
            self.assertEqual(export.call_count,3)
            snapshots=list((Path(tmp)/"runs").glob("*/stopped_floor.json"))
            self.assertEqual(len(snapshots),3)
            self.assertTrue(all(p.read_bytes()==b'{"revision":"lab"}' for p in snapshots))

    def test_station_exit_reports_cue_error_and_distinguishes_motion(self):
        from as2_agent.inspection import lab85 as lab
        report=dict(preview=False,capture=dict(fault66=dict(type="KeyError",seq=1,
                    stack=[dict(file="field56.py",function="cue")])),
                    sport=dict(sessions=0,move_count=0,stop_count=0,low_requests=0,stop_wait_incomplete=False))
        def child(cmd,**kwargs):
            token=cmd[cmd.index("--mission-id")+1]
            folder=lab.ROOT/"runs"/("AS2_R6_63_mission_"+token)/"report"
            folder.mkdir(parents=True)
            (folder/"summary.json").write_text(json.dumps(report))
            return Mock(returncode=1)
        with tempfile.TemporaryDirectory() as tmp,patch.object(lab,"ROOT",Path(tmp)), \
             patch.object(sys.stdin,"isatty",return_value=True),patch.object(lab,"authorize",return_value=None), \
             patch.object(lab.subprocess,"run",side_effect=child):
            for moves in (0,1):
                report["sport"]["move_count"]=moves
                with self.assertRaises(RuntimeError) as caught:
                    lab.station_session({},"MEETING-C","visit","test",0,live=True)
                text=str(caught.exception)
                self.assertIn("第 1 帧",text)
                self.assertIn("界面提示",text)
                self.assertIn("KeyError",text)
                self.assertEqual("未下发运动指令" in text,moves==0)
                self.assertEqual("遥控器确认停稳" in text,moves!=0)

    def test_cart_and_home_sessions_have_time_to_cross_lab(self):
        from as2_agent.app import preview50
        import os
        token="9"*32
        with patch.object(sys.stdin,"isatty",return_value=True):
            for goal,env,seconds in (("CART-C","AS2_CART_VISIT",300),("HOME","AS2_HOME_VISIT",300),
                                      ("CART-C","UNRELATED",120)):
                argv=["preview50","--live","--auto-follow","--auto-search","--search-step",
                      "--mission","station","--mission-id",token,"--station-mode","visit",
                      "--map-name","lab","--command",goal]
                with patch.object(sys,"argv",argv),patch.dict(os.environ,{"DISPLAY":":0",env:token}):
                    self.assertEqual(preview50.parse().seconds,seconds)

    def test_meeting_binding_follows_station_not_unrelated_edits(self):
        from as2_agent.inspection import lab85 as lab
        import place47
        with tempfile.TemporaryDirectory() as tmp,patch.object(lab.sem,"LAB",Path(tmp)),patch.object(lab,"REPORTS",Path(tmp)):
            root=Path(tmp)
            rows=np.array([[x,y,8,0,0] for x in range(-20,21) for y in range(-20,21)],np.int32)
            place47.atomic(root/"current.npz",rows)
            data=lab.sem.load(root)
            edges=np.zeros((5,8)).tolist()
            wall=np.full((5,8),55).tolist()
            lab.save_profile(root/"ambient85.json",{"snapshot":lab.dataset_id(data),
                             "MEETING-C":{"door_edges":[edges,edges,wall,wall]}})
            with self.assertRaisesRegex(ValueError,"不能作为规划终点"):
                lab.save_teaching(data,"MEETING-C",dict(pose=[1.,0.,0.],teach_view={"edges":wall}))
            self.assertFalse(lab.sem.load(root)["stations"])
            lab.save_teaching(data,"MEETING-C",dict(pose=[0.,0.,0.],teach_view={"edges":wall}))
            self.assertTrue((root/"stations.html").exists())
            data=lab.sem.teach(root,"CART-C",[.3,0.,0.])
            self.assertIn("MEETING-C",lab.room_config(data))
            self.assertFalse(lab.room_config(dict(data,revision="changed")))
            data=lab.sem.teach(root,"MEETING-C",[.3,0.,0.])
            self.assertFalse(lab.room_config(data))

    def test_narrow_permission_and_pilot_scope(self):
        from tests_pose85 import trials
        from as2_agent.inspection.lab85 import authorize
        data=dict(revision="a"*64,stations={"CART-C":[1,0,0],"CART-R":[1,1,0]},
                  zones={"CART":dict(polygon=[[0,1],[1,1],[0,2]])})
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            (base/"validation-cart.json").write_text(json.dumps(trials()))
            self.assertEqual(authorize(data,base,"CART-C"),"cart")
            with self.assertRaises(ValueError):authorize(data,base,"CART-R")
            (base/"validation-full.json").write_text(json.dumps(trials(True)))
            self.assertEqual(authorize(data,base,"CART-R"),"full")
            data["revision"]="b"*64
            with self.assertRaises(ValueError):authorize(data,base,"CART-C")

    def test_photos_no_kinematic_inference(self):
        import cv2
        from as2_agent.inspection.lab85 import photos
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"小车左视图"
            f.write_bytes(cv2.imencode(".jpg",np.full((100,180,3),120,np.uint8))[1].tobytes())
            m=Mock()
            m.reply.side_effect=['{"objects":[{"bbox_2d":[50,100,950,900]}]"}',
                                 '{"view":"FULL","whole":[true]}']
            folder=f.parent/"output"
            row=photos(folder,[f],m)[0]
            self.assertEqual(row["visible_candidates"],1)
            self.assertFalse(row["covered"])
            self.assertIsNone(json.loads((folder/"result.json").read_text())["count"])

    def test_negative_movement_rejected(self):
        from as2_agent.inspection import lab85 as lab
        agent=Mock(allow_motion=True)
        with patch.object(lab,"agent_inspect") as visit:
            for bad in ("不动，只检查小车","不检查小车","检查小车但不要动","演示检查实验室"):
                agent.model.reply.side_effect=['{"tool":"inspect_lab","zones":["CART"]}']
                self.assertEqual(lab.agent_task(agent,bad)["status"],"stopped")
                self.assertEqual(agent.model.reply.call_args.args[0][-1]["content"],bad)
            visit.assert_not_called()

    def test_no_follow_without_interlocks(self):
        from as2_agent.app import preview50
        import os
        args=["preview50","--live","--auto-follow","--local-qwen","--confirm-person","--map-name","lab",
              "--max-forward","0.30","--seconds","120","--no-qwen-recover","--command","穿蓝色上衣的人"]
        with patch.object(sys,"argv",args),patch.object(sys.stdin,"isatty",return_value=True),patch.dict(os.environ,DISPLAY=":0"):
            self.assertTrue(preview50.parse().confirm_person)
            args.remove("--confirm-person")
            with patch("sys.stderr"),self.assertRaises(SystemExit):preview50.parse()
    def test_request(self):
        from as2_agent.inspection import lab85 as lab
        agent=Mock(allow_motion=True)
        examples=[
            ("笨笨，帮我巡检实验室并生成报告",list(lab.ZONE_NAMES)),
            ("检查小车和灭火器的数量",["CART","EXT-A","EXT-B","EXT-C"]),
            ("检查灭火器 C",["EXT-C"]), ("原地检查第三处灭火器",["EXT-C"]),
            ("检查A点和C点的灭火器",["EXT-A","EXT-C"]), ("检查灭火器 A、B",["EXT-A","EXT-B"]),
            ("检查实验室的小车和机器人",["CART","ROBOT"]), ("请检查会议室还有没有人，灯开没开",["MEETING"])]
        with patch.object(lab,"agent_inspect",return_value=dict(status="PARTIAL",report="log")) as visit:
            for text,zones in examples:
                raw=json.dumps(dict(tool="inspect_lab",zones=zones))
                agent.model.reply.side_effect=[raw]
                lab.agent_task(agent,text)
                self.assertEqual(visit.call_args.args[1:],(text,zones))
                self.assertEqual(visit.call_args.kwargs.get("manual",False),text=="原地检查第三处灭火器")
            visit.reset_mock()
            for bad in ("上次巡检小车是什么时候","检查一下小车，然后跟随穿蓝衣服的人","不要巡检实验室","如果巡检实验室就好了","能不能巡检实验室"):
                agent.model.reply.side_effect=['{"tool":"inspect_lab","zones":["CART"]}']
                self.assertEqual(lab.agent_task(agent,bad)["status"],"stopped")
            visit.assert_not_called()
        with self.assertRaises(ValueError):lab._check_plan(dict(tool="inspect_lab",zones=["EXT-D"]))

    def test_no_station_round_no_process(self):
        from as2_agent.inspection import lab85 as lab
        video=Mock(capture=True)
        data=dict(revision="a"*64,stations={})
        with tempfile.TemporaryDirectory() as d,patch.object(lab,"REPORTS",Path(d)),patch.object(
                lab.sem,"load",return_value=data),patch.object(lab,"station_session") as start:
            folder,result=lab.inspection(list(lab.ZONE_NAMES),Mock(),video,move=True)
            start.assert_not_called()
            self.assertEqual((result["pending"],result["completed"]),(6,[]))
            self.assertEqual(result["status"],"PARTIAL")
            self.assertTrue((folder/"index.html").is_file())

    def test_meeting_supplement_requires_open_door(self):
        from as2_agent.inspection import lab85 as lab
        stations={"MEETING-C":[-1,0,0],"MEETING-L":[1,0,0]}
        room=dict(polygon=[[0,-1],[2,-1],[2,1],[0,1]],door=[[0,-.5],[0,.5]])
        data=dict(revision="a"*64,stations=stations,zones={"MEETING":room})
        for state,source,n in (("CLOSED","LIDAR",1),("UNKNOWN","LIDAR",1),("OPEN","LIDAR",2),("OPEN","CAMERA",1)):
            with tempfile.TemporaryDirectory() as d,patch.object(lab,"REPORTS",Path(d)),patch.object(
                    lab.sem,"load",return_value=data),patch.object(lab,"station_session") as visit,patch.object(
                    lab,"decide",return_value=dict(door=state,door_source=source,status="UNKNOWN",people="UNKNOWN",light="UNKNOWN")):
                visit.side_effect=lambda data,station,*a,**kw:([dict(station=station)],dict(outcome="OBSERVED"))
                lab.inspection(["MEETING"],Mock(),Mock(capture=True))
                self.assertEqual(visit.call_count,n)

    def test_here_with_paired_frames_and_no_map(self):
        from as2_agent.inspection import lab85 as lab
        from depth43 import TL,ROT
        from tests_inspect85 import image,Reply
        base=np.array([[2,y,z] for y in np.linspace(-.8,.8,61) for z in np.linspace(-.12,.42,18)])
        points=(base-TL)@ROT["CAD_Z90"]
        video=Mock(capture=True)
        im=np.tile(image(),(11,10,1))[:1080,:1920]
        video.frames.return_value=[(i,im+i,dict(pair_gap_ms=10,lidar_ns=i+1,
                                  received_at=f"2026-12-24T09:00:0{i}+08:00"),None) for i in range(3)]
        video.detect.return_value=[]
        model=Reply(covered=True,occluded=False,objects=[
            dict(bbox_2d=[320,315,487,650],whole=True),dict(bbox_2d=[505,315,680,650],whole=True)])
        with tempfile.TemporaryDirectory() as d,patch.object(lab,"REPORTS",Path(d)),patch.object(
                lab.sem,"load",side_effect=ValueError("no map")),patch.object(lab,"station_session") as start,patch(
                "link43.xyz",return_value=points):
            folder,result=lab.inspection(["CART"],model,video,manual=True,preview=False)
            start.assert_not_called()
            self.assertEqual(result["zones"]["CART"]["count"],2)
            self.assertEqual(len(result["zones"]["CART"]["evidence"]),3)
            self.assertEqual(result["pending"],0)
            self.assertFalse((folder.parent/"originals"/folder.name).exists())
            self.assertFalse((folder/"report.pdf").exists())
            self.assertTrue(Path(result["daily_csv"][0]).is_file())

    def test_room_keeps_untouched_jpeg_outside_report_with_opt_out(self):
        import cv2
        from as2_agent.inspection import lab85 as lab
        from tests_inspect85 import image,Reply
        im=np.tile(image(),(11,10,1))[:1080,:1920]
        jpeg=cv2.imencode(".jpg",im)[1].tobytes()
        video=Mock(capture=True)
        video.detect.return_value=[]
        rows=[dict(station="MEETING-C",image=im+i,jpeg=jpeg,points=None,pair=dict(seq=i),
                   captured_at=f"2026-12-24T09:00:0{i}",sensor_time=i+1) for i in range(3)]
        model=Reply(covered=True,occluded=False,door_closed=False,objects=[])
        with tempfile.TemporaryDirectory() as d,patch.object(lab,"REPORTS",Path(d)),patch(
                'as2_agent.inspection.finder85.capture',return_value=rows):
            folder,out=lab.inspection(["MEETING"],model,video,manual=True)
            originals=folder.parent/"originals"/folder.name
            files=sorted(originals.glob("*.jpg"))
            self.assertEqual([p.read_bytes() for p in files],[jpeg]*3)
            self.assertEqual(files[0].stat().st_mode & 0o077,0)
            self.assertFalse(list(folder.rglob("*.jpg")))
            self.assertNotIn("jpeg",(folder/"result.json").read_text())
            self.assertEqual(len(out["zones"]["MEETING"]["room_samples"]),3)
            folder,_=lab.inspection(["MEETING"],model,video,manual=True,save_originals=False)
            self.assertFalse((folder.parent/"originals"/folder.name).exists())

    def test_room_calibrate_from_originals_without_station_or_lamp_boxes(self):
        import cv2
        from as2_agent.inspection import lab85 as lab
        from tests_inspect85 import Reply,Room
        with tempfile.TemporaryDirectory() as directory,patch.object(lab.sem,"LAB",Path(directory)):
            root=Path(directory)
            for name,level in (("off",85),("on",125)):
                (root/name).mkdir()
                for i,f in enumerate(Room.burst([level]*3)):
                    im=cv2.resize(f["image"],(1920,1080))
                    cv2.imwrite(str(root/name/f"MEETING-C_{i}.jpg"),im)
            self.assertEqual(lab.main(["lamp","--off",str(root/"off"),"--on",str(root/"on")]),0)
            model=Reply(covered=True,occluded=False,door_closed=False,objects=[])
            for level,expected in ((85,"OFF"),(125,"ON"),(105,"UNKNOWN")):
                r=lab.decide("MEETING",Room.burst([level]*3),model,lambda im:[])
                self.assertEqual(r["light"],expected)
                if expected!="UNKNOWN":
                    self.assertEqual(r["light_source"],"AMBIENT_CALIBRATED")

    def test_lamp_closed_profile_and_local_preview(self):
        import cv2
        from as2_agent.inspection import lab85 as lab
        from as2_agent.inspection.finder85 import render
        with tempfile.TemporaryDirectory() as directory,patch.object(lab.sem,"LAB",Path(directory)):
            args=["lamp"]
            for name,level in (("off",52),("on",207),("closed",101)):
                image=np.full((1080,1920,3),175,np.uint8)
                image[154:617,800:1280]=level
                path=Path(directory)/(name+".png")
                cv2.imwrite(str(path),image)
                args.extend(["--"+name,str(path)])
            self.assertEqual(lab.main(args),0)
            ref=lab.room_config()["MEETING-C"]
            self.assertIn("closed",ref)
            self.assertEqual(len(ref["cells"]),9)
            original=image.copy()
            screen,_=render("会议室",image,np.array([[2.,0.,0.]]),1,20,False,"准备",ref)
            self.assertTrue(np.array_equal(image,original))
            self.assertEqual(screen.shape,(672,1280,3))

    def test_camera_bytes_only_attached_for_requested_captures(self):
        from as2_agent.agent.capture import Capture
        import cv2
        cap=Capture("lo",0,Path("."))
        jpg=cv2.imencode(".jpg",np.full((1080,1920,3),98,np.uint8))[1].tobytes()
        cap.sample=Mock(return_value=((1,1.,1.,100,jpg,b"cloud"),"2026-12-24T10:00:00"))
        self.assertNotIn("jpeg",next(cap.frames(1,0))[2])
        self.assertEqual(next(cap.frames(1,0,True))[2]["jpeg"],jpg)

    def test_ext_batch_is_read_only_and_cancellation_keeps_completed_stops(self):
        from as2_agent.inspection import lab85 as lab
        video=Mock(capture=True)
        zones=["EXT-A","EXT-B","EXT-C"]
        def sample(video,zone,name):
            if zone=="EXT-C":raise KeyboardInterrupt
            return [dict(station=zone+"-C",pair=dict(seq=i),captured_at=f"2026-12-24T09:00:0{i}") for i in range(3)]
        with tempfile.TemporaryDirectory() as d,patch.object(lab,"REPORTS",Path(d)),patch.object(
                lab,"station_session") as motion,patch('as2_agent.inspection.finder85.capture',side_effect=sample),patch.object(
                lab,"decide",return_value=dict(status="OK",count=1)):
            folder,result=lab.inspection(zones,Mock(),video,manual=True)
            motion.assert_not_called()
            self.assertEqual(result["status"],"CANCELLED")
            self.assertEqual(result["completed"],zones[:2])
            self.assertIsNone(result["extinguishers"]["count"])
            self.assertFalse((folder/"report.pdf").exists())
            self.assertTrue(Path(result["daily_csv"][0]).is_file())
            with self.assertRaises(ValueError):
                lab.inspection(zones,Mock(),video,manual=True,preview=False)

    def test_meeting_people_never_trigger_follow(self):
        from as2_agent.inspection import lab85 as lab
        agent=Mock(allow_motion=True)
        agent.model.reply.side_effect=['{"tool":"inspect_lab","zones":["MEETING"]}']
        with patch('as2_agent.skills.follow_skill85.run_follow') as follow,patch.object(lab,"agent_inspect",
                return_value=dict(status="COMPLETE",report="r",completed=["MEETING"],pending=0,
                                  items={"MEETING":{"people":"PRESENT"}})):
            result=lab.agent_task(agent,"检查会议室有没有人")
            follow.assert_not_called()
            self.assertEqual(result["status"],"done")

    def test_three_extinguisher_sites_each_take_three_fresh_views(self):
        from as2_agent.inspection import lab85 as lab
        from depth43 import TL, ROT
        from tests_inspect85 import image,Reply
        video=Mock(capture=True)
        video.detect.return_value=[]
        zones=["EXT-A","EXT-B","EXT-C"]
        im=np.tile(image(),(11,10,1))[:1080,:1920]
        base=np.array([[2,y,z] for y in np.linspace(-.15,.15,15) for z in np.linspace(-.16,.4,18)])
        points=(base-TL)@ROT["CAD_Z90"]
        model=Reply(covered=True,occluded=False,cabinet_closed=False,
                    objects=[dict(bbox_2d=[480,315,570,630],whole=True)])
        def sample(video,zone,name):
            return [dict(station=zone+"-C",image=im+i,points=points,sensor_time=i+1,
                         pair=dict(seq=i),captured_at=f"2026-12-24T09:00:0{i}") for i in
                    range(zones.index(zone)*3,zones.index(zone)*3+3)]
        with tempfile.TemporaryDirectory() as d,patch.object(lab,"REPORTS",Path(d)),patch.object(
                lab,"station_session") as motion,patch('as2_agent.inspection.finder85.capture',side_effect=sample):
            folder,result=lab.inspection(zones,model,video,manual=True)
            motion.assert_not_called()
            self.assertEqual(result["extinguishers"]["count"],3)
            self.assertEqual(result["extinguishers"]["unverified"],[])
            self.assertIn("人工指定",result["extinguishers"]["note"])
            self.assertEqual(result["completed"],zones)
            self.assertEqual([len(result["zones"][z]["evidence"]) for z in zones],[3,3,3])
            self.assertFalse((folder/"report.pdf").exists())
            self.assertTrue(Path(result["daily_csv"][0]).is_file())

    def test_invalid_zone_cannot_be_added_to_a_valid_inspection(self):
        from as2_agent.inspection import lab85 as lab
        agent=Mock(allow_motion=True)
        agent.model.reply.side_effect=['{"tool":"inspect_lab","zones":["UNKNOWN","MEETING"]}']
        with patch.object(lab,"agent_inspect") as action:
            result=lab.agent_task(agent,"检查会议室有没有人")
            action.assert_not_called()
            self.assertEqual(result["status"],"stopped")

    def test_viewfinder_requires_operator_and_new_pairs(self):
        from as2_agent.inspection.finder85 import Burst
        b=Burst()
        b.key(32,10.)
        self.assertFalse(b.armed)
        b.feed(10.,1,True,"preview",10.)
        b.key(32,10.1)
        for t,stamp in [(10.15,2),(10.25,3),(10.65,4),(10.88,5),(11.17,6)]:
            b.feed(t,stamp,True,stamp,t+.01)
        self.assertEqual(b.frames,[2,4,6])

    def test_stale_invalid_or_cancelled_pairs_never_send_report_images(self):
        from as2_agent.inspection.finder85 import Burst
        b=Burst()
        b.feed(10.,1,True,0,10.)
        b.key(32,11.)
        self.assertFalse(b.armed)
        b.feed(11.,2,True,0,11.)
        b.key(32,11.01)
        b.feed(11.1,3,True,1,11.11)
        b.feed(11.2,4,False,2,11.21)
        self.assertFalse(b.armed)
        self.assertEqual(b.frames,[])
        b.key(ord("q"),11.3)
        self.assertTrue(b.cancelled)

    def test_projection_keeps_raw_image_unchanged(self):
        from as2_agent.inspection.finder85 import render
        from depth43 import TL,ROT
        im=np.full((1080,1920,3),54,np.uint8)
        points=(np.array([[2,0,0],[1,0,.15],[0,0,.05],[np.nan,0,0]])-TL)@ROT["CAD_Z90"]
        screen,n=render("小车区",im,points,12,20.,True,"准备")
        self.assertEqual(n,2)
        self.assertTrue(np.all(im==54))
        self.assertEqual(screen.shape,(672,1280,3))
        screen,_=render("会议室",im,points,12,20.,True,"准备")
        self.assertTrue(np.all(im==54))

    def test_manual_inventory_without_projected_points(self):
        self._manual_preview(projected=0)

    def test_manual_preview_from_keyboard_to_burst(self):
        self._manual_preview(projected=2)

    def _manual_preview(self,projected):
        from as2_agent.inspection import finder85
        import os
        from depth43 import TL,ROT
        im=np.full((1080,1920,3),54,np.uint8)
        points=(np.array([[2,0,0],[1,0,.15]])-TL)@ROT["CAD_Z90"]
        video=Mock()
        now=[10.]
        def feed(*args):
            for seq in range(1,30):
                t=10.+seq/10
                now[0]=t+.03
                yield t,im,dict(seq=seq,received_at="2026-12-24T09:01:02",lidar_ns=seq,
                                pair_monotonic=t,pair_gap_ms=15.),b"fake"
        video.capture.frames.side_effect=feed
        with patch.dict(os.environ,DISPLAY=":0"),patch('as2_agent.inspection.finder85.time.monotonic',side_effect=lambda:now[0]),patch(
                'as2_agent.inspection.finder85.xyz',return_value=points[:projected]),patch.multiple('as2_agent.inspection.finder85.cv2',namedWindow=Mock(),
                resizeWindow=Mock(),destroyWindow=Mock(),imshow=Mock(),getWindowProperty=Mock(return_value=1),
                waitKey=Mock(side_effect=[ord("l"),32,-1,ord("r"),32]+[-1]*30)):
            rows=finder85.capture(video,"CART","小车区")
            self.assertEqual([f["sensor_time"] for f in rows],[6,11,16])
            self.assertEqual([f["pair"]["projected"] for f in rows],[projected]*3)
            self.assertIsNone(video.capture.pump)
            self.assertTrue(np.all(im==54))

    def test_cancelled_viewfinder_skips_classifier(self):
        from as2_agent.inspection import lab85 as lab
        video=Mock(capture=True)
        with tempfile.TemporaryDirectory() as d,patch.object(lab,"REPORTS",Path(d)),patch(
                'as2_agent.inspection.finder85.capture',side_effect=KeyboardInterrupt):
            folder,result=lab.inspection(["CART"],Mock(),video,manual=True)
            self.assertEqual(result["status"],"CANCELLED")
            self.assertFalse(result["completed"])
            video.close.assert_called_once()
            video.detect.assert_not_called()

    def test_no_station_no_implicit_motion(self):
        from as2_agent.inspection.lab85 import authorize
        data=dict(revision="test",stations={},zones={"CART":dict(polygon=[])})
        with self.assertRaises(ValueError):authorize(data,Path("/not-here"),"CART-C")
        data["stations"]["CART-C"]=[0,0,0]
        with self.assertRaises(ValueError):authorize(data,Path("/not-here"),"CART-C")

    def test_parser_station(self):
        from as2_agent.app import preview50
        import os
        for op in ("locate","teach","teach-turn","visit"):
            argv=["preview50","--preview","--auto-search","--search-step","--mission","station",
                  "--station-mode",op,"--map-name","lab","--command","CART-C"]
            with patch.object(sys,"argv",argv),patch.object(sys.stdin,"isatty",return_value=True):
                self.assertEqual(preview50.parse().command,"CART-C")
                if op!="visit":
                    argv[1:2]=["--live","--auto-follow"]
                    with patch("sys.stderr"),patch.dict(os.environ,DISPLAY=":0"),self.assertRaises(SystemExit):
                        preview50.parse()

    def test_round_interrupted_then_restored(self):
        from as2_agent.inspection.lab85 import run_round
        samples=[dict(image=np.ones((40,50,3),np.uint8),station="CART-C")]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rec=Mock(side_effect=[(samples,{}),([],dict(outcome="CANCELLED"))])
            judge=Mock(return_value=dict(count=2,status="OK",reason="测试"))
            args=(root,["CART","ROBOT"],"revision")
            out=run_round(*args,rec,judge)
            self.assertEqual(out["status"],"CANCELLED")
            self.assertEqual(out["completed"],["CART"])
            self.assertIsNone(out["zones"]["ROBOT"]["count"])
            rec=Mock(return_value=([dict(samples[0],station="ROBOT-C")],{}))
            judge.return_value=dict(count=3,status="OK")
            out=run_round(*args,rec,judge)
            self.assertEqual(out["completed"],["CART","ROBOT"])
            rec.assert_called_once_with("ROBOT")
            self.assertTrue((root/"index.html").is_file())
            self.assertFalse((root/"report.pdf").exists())
            self.assertNotIn("daily_csv",out)

    def test_agent_forwards_inspection_only(self):
        from as2_agent.agent.runner import Agent
        with tempfile.TemporaryDirectory() as d:
            a=Agent(Mock(),d,"as2",allow_motion=True)
            plan='{"tool":"inspect_lab","zones":["CART"]}'
            a.model.reply.return_value=plan
            with patch('as2_agent.inspection.lab85.agent_inspect',return_value=dict(report="test",status="PARTIAL")) as run:
                a.ask("检查小车数量")
                run.assert_called_once()
                run.reset_mock()
                a.ask("不要检查小车数量")
                run.assert_not_called()

class References(unittest.TestCase):
    def test_station_label_and_retention(self):
        from as2_agent.localization import references95 as ref
        self.assertEqual(ref.split_station("EXT-A-L"), ("EXT-A","L"))
        with self.assertRaises(ValueError):
            ref.split_station("EXT-A")
        meta = dict(revision="map", places91=dict(sha256="places"), fusion92=dict(sha256="fusion"))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out/"query_test"
            source.mkdir()
            for i in range(3):
                np.savez(source/f"pair_{i}.npz",jpeg=np.array([i],np.uint8))
            frames = [dict(captured_at="now")]*3
            report = dict(pose=None,fusion92=dict(reason="NO_CONSENSUS"))
            with patch.object(ref.map86,"capture_query",return_value=(source,frames)), \
                 patch.object(ref.map86,"estimate_frames",return_value=(None,report)):
                ref.collect(None,None,meta,None,out,"EXT-A-L","测试")
            rows = list(ref.collected(out,meta))
            self.assertEqual(len(rows),1)
            self.assertEqual(len(rows[0]["images"]),3)
            self.assertIsNone(rows[0]["pose"])
            self.assertEqual(rows[0]["zone"],"EXT-A")
            self.assertEqual(list(ref.collected(out,dict(meta,places91=dict(sha256="new")))),[])
            ref.publish(out,meta,{}, {})
            self.assertTrue(ref.read(out/"catalog.json")["candidate_only"])
            self.assertNotIn("stations",ref.read(out/"catalog.json"))
            with self.assertRaises(ValueError):
                ref.publish(out,meta,{},dict(atlas={}))
            self.assertNotIn("</script>",ref.encode({"name":"</script>"}))


if __name__=="__main__":unittest.main()
