"""Offline meeting entry checks. No robot or model is required."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'core'),str(root)]
import tests_clearance85 as fixtures
Fixture=fixtures.DoorObservation()
from as2_agent.inspection.doorway85 import DoorView
from path6 import MID
from as2_agent.navigation.grid50 import M
from as2_agent.inspection.station85 import PointVisit
from tests_lab85 import _VisitFixture


class Entrance(unittest.TestCase):
    def test_blocked_door_reports_why_left_alignment_could_not_start(self):
        from as2_agent.inspection.meeting85 import describe
        item={}
        retry=dict(side_distances_m={"LEFT":.04},adjustment=dict(checks={"LEFT":"ALREADY_TRIED"}))
        describe(item,dict(state="BLOCKED",scans=[dict(forward_check="COLLISION")],retries=[retry]))
        self.assertIn("历史边界",item["reason"])
        self.assertIn("左移 4 厘米",item["reason"])
        self.assertIn("ALREADY_TRIED",item["reason"])
        self.assertEqual((item["status"],item["door"]),("UNREACHED","UNKNOWN"))

    def test_no_outside_start_is_assumed_after_indoor_visit(self):
        from tempfile import TemporaryDirectory
        from as2_agent.inspection.lab85 import _run_round
        from as2_agent.inspection.report85 import Journal
        def acquire(zone):
            room=dict(state="OPEN",view="MEETING-R")
            return [dict(station="MEETING-R")],dict(outcome="OBSERVED",visits=[dict(room85=room)])
        with TemporaryDirectory() as tmp:
            journal=Journal(Path(tmp)/"door",["MEETING"],"map")
            report=_run_round(journal,acquire,lambda *_:dict(status="OK",people="NOT_SEEN",light="ON"),
                              go_home=lambda:self.fail("indoor pose is not an outdoor visit start"))
            self.assertEqual(report["return_home"]["outcome"],"EXIT_UNVERIFIED")
            self.assertEqual(report["completed"],["MEETING"])
            atlas=Journal(Path(tmp)/"atlas",["MEETING"],"map")
            report=_run_round(atlas,acquire,lambda *_:dict(status="OK",people="NOT_SEEN",light="ON"),
                              go_home=lambda:dict(outcome="RETURNED"),exit_capable=True)
            self.assertEqual(report["return_home"]["outcome"],"RETURNED")

    def setUp(self):
        self.door=DoorView(Fixture.door,Fixture.goal)
        self.pose=np.array([.1,0.,0.])
        self.scan=Fixture.scan

    def test_gap_is_different_from_a_clear_strip(self):
        from as2_agent.inspection.meeting85 import threshold
        live=self.scan(.1)
        centre=np.array([.1,.8])
        def check():
            return threshold(self.door,centre,live,self.pose)["state"]
        self.assertEqual(check(),"OPEN")
        live.occupied63[MID,MID+15]=True
        self.assertEqual(check(),"BLOCKED")
        live.occupied63[MID,MID+15]=False
        live.observed63[:]=False
        self.assertEqual(check(),"NO_THROUGH_FLOOR")
        live=self.scan(.1,closed=True)
        self.assertEqual(check(),"SPAN")

    def test_do_not_open_the_rest_of_the_room_or_carve_obstacles(self):
        room=[[-1.,1.05],[2.,1.05],[2.,3.],[-1.,3.]]
        point=PointVisit(room)
        p=np.zeros(3)
        point.bind(p,p,1,1,Fixture.goal)
        live=self.scan(0.)
        self.assertTrue(point.planning_scene(live,p).occ[M+10,M+25])
        point.set_portal(Fixture.door)
        opened=point.planning_scene(live,p)
        self.assertFalse(opened.occ[M+10,M+25])
        self.assertTrue(opened.occ[M-3,M+21])
        live.occ[M+10,M+21]=True
        self.assertTrue(point.planning_scene(live,p).occ[M+10,M+21])
        point.bind(p,p,2,2,Fixture.goal)
        self.assertTrue(point.planning_scene(live,p).occ[M+10,M+25])

    def test_reanchor_requires_support_away_from_jambs(self):
        from as2_agent.inspection.meeting85 import registration
        x=np.linspace(-1.,1.,41)
        points=np.array([[u,1.05] for u in x if u<.1 or u>.90])
        side=np.column_stack([x*0-1.,x])
        fixed=np.vstack([points,side])
        shift=np.array([.38,-.28])
        for current,ok in [(points,False),(fixed,True)]:
            result=registration(self.door,fixed,current+shift,shift)
            self.assertEqual(result["accepted"],ok)

    def test_already_aligned_outline_uses_surveyed_door_without_shifting_pose(self):
        from as2_agent.inspection.meeting85 import MeetingVisit,staging
        door=self.door
        door.restore(dict(along_m=.017,depth_m=.093,width_m=.79,frames=3))
        pose=np.array([.48,.2,1.4])
        current=np.array([[x,y] for x in (-.3,1.3) for y in np.arange(-.4,1.3,.05)])
        live=SimpleNamespace(relative=lambda xy:xy,boundary=lambda:(current-pose[:2])@fixtures.rot(pose[2]))
        data={"zones":{"MEETING":{"polygon":[[-1.,1.05],[2.,1.05],[2.,2.],[-1.,2.]]}}}
        room=MeetingVisit(data,np.zeros((300,300),np.int8),np.array([-150,-150]),[])
        self.assertIsNone(room.anchor_pose(door,live,pose,current+[.5,.5]))
        np.testing.assert_allclose(room.anchor_pose(door,live,pose,current),pose)
        self.assertEqual(room.anchor["method"],"ATLAS")
        np.testing.assert_allclose(door.centre,door.mid)
        np.testing.assert_allclose(door.target,staging(door))

    def test_door_lock_does_not_substitute_for_fresh_visibility(self):
        from as2_agent.inspection.meeting85 import MeetingVisit
        door=self.door
        door.restore(dict(along_m=.017,depth_m=.093,width_m=.79,frames=3))
        room=MeetingVisit({},None,None,[])
        live=self.scan(.1,closed=True)
        self.assertIsNone(room.anchor_pose(door,live,self.pose,np.empty((0,2))))
        self.assertIsNone(room.anchor)

    def test_new_scans_confirm_jambs_without_flattening_the_approach_wall(self):
        from as2_agent.inspection.meeting85 import threshold
        # Surveyed jambs are at x=.1 and .9, y=1.05. A corner 35 cm
        # outside the room hides the gap in a broad projection.
        pose=np.array([.5,0.,0.])
        live=self.scan(.1)
        live.occupied63[:]=False
        live.occ[:]=False
        for side in (-8,8):
            live.occ[M+side,M+19:M+24]=True
        live.occ[M-5:M+6,M+14]=True
        live.refresh70()
        self.assertIsNone(self.door.candidate(live,pose))
        pending=[[side,j,1] for j in range(19,24) for side in (-8,8)]
        def observe(i,points):
            evidence=dict(registered=True,scan_ns=i,evidence19=dict(pending=points))
            return self.door.observe(live,pose,i,evidence)
        for i in range(1,4):
            self.assertFalse(observe(i,pending[::2]*3))
        for i in range(4,7):
            self.assertEqual(observe(i,pending),i==6)
        np.testing.assert_allclose(self.door.centre,self.door.mid,atol=1.e-6)
        scan=threshold(self.door,self.door.mid,live,pose,
                       dict(evidence19=dict(pending=pending+[[0,21,1]])))
        self.assertTrue(scan["jambs_verified"])
        self.assertEqual((scan["state"],scan["strip_hits"]),("OPEN",0))

    def test_unconfirmed_band_cannot_close_door_or_erase_measured_floor(self):
        from as2_agent.inspection.meeting85 import threshold
        pose=np.array([.5,0.,0.])
        live=self.scan(.1)
        live.occupied63[:]=False
        live.occupied63[[MID-8,MID+8],MID+21]=True
        before=threshold(self.door,self.door.mid,live,pose)
        self.assertEqual(before["state"],"OPEN")
        band=[[i,j,9] for i in range(-8,9) for j in range(21,40)]
        evidence=dict(evidence19=dict(pending=band))
        after=threshold(self.door,self.door.mid,live,pose,evidence)
        self.assertEqual(after,before)
        live.observed63[:]=False
        self.assertEqual(threshold(self.door,self.door.mid,live,pose,evidence)["state"],
                         "NO_THROUGH_FLOOR")


class CommonRegistration(unittest.TestCase):
    def test_partial_floor_improvement_requires_independent_evidence_and_three_votes(self):
        from concurrent.futures import ThreadPoolExecutor
        from as2_agent.inspection.route_review85 import RouteReview
        route=SimpleNamespace(fixed=np.zeros((50,2)))
        live=SimpleNamespace(relative=lambda xy:xy,boundary=lambda:route.fixed)
        for strong,worse in ((True,False),(True,True),(False,False)):
            review=RouteReview()
            scene=dict(reason="MATCH",held_out=700,fine_margin=.1064,coarse_gain=.0713,
                       structure_gain=.2644,fine_support=.8686,scale_gap_m=.049)
            if not strong:
                scene["fine_margin"]=.02
            def fit(fix,raw,seed,*args):
                k=int(raw[0,0])//2
                return seed+[[0,.2635,.001],[0,.2347,.003],[0,.25,.002]][k],dict(
                    support=.9986,wide=True,scene=scene)
            def cells(route,live,pose):
                return (51 if worse else [37,38,38][i//2]) if pose[1]>.1 else [46,50,48][i//2]
            with ThreadPoolExecutor(1) as pool,patch("as2_agent.inspection.route_review85.register",fit), \
                    patch("as2_agent.inspection.route_review85.conflicts",cells):
                for i in range(6):
                    diag={}
                    q=review.update(pool,None,route,live,np.zeros(3),(10+i)*10**8,np.full((1,3),i),diag)
                    pool.submit(lambda:None).result(timeout=2)
                    if i<5 or worse or not strong:
                        self.assertIsNone(q)
                    else:
                        self.assertIsNotNone(q)
                        self.assertEqual(diag["alignment85"]["votes"],3)

    def test_moving_pnp_uses_two_distinct_motion_compensated_frames(self):
        from as2_agent.inspection.route_evidence85 import repeated_hint
        from as2_agent.localization.map86 import compose
        a=np.array([0.,0.,3.13])
        b=np.array([-.24,0.,-3.13])
        offset=np.array([.32,.02,.01])
        history=dict(seed=a.tolist(),stamp=10**9,pose=compose(offset,a).tolist(),image=3)
        now=dict(seed=b.tolist(),stamp=1_400_000_000,pose=compose(offset,b).tolist(),image=4)
        self.assertIsNone(repeated_hint(None,now))
        np.testing.assert_allclose(repeated_hint(history,now),now["pose"])
        for fields in (dict(stamp=10**9),dict(stamp=4*10**9),dict(image=3),dict(pose=b.tolist())):
            self.assertIsNone(repeated_hint(history,dict(now,**fields)))

    def test_corner_uses_both_finite_walls_never_a_single_or_repeated_edge(self):
        from as2_agent.inspection.route_evidence85 import corner_hint
        def plane(a,b):
            return dict(span_mm=1000,support=140,ends_mm=[[*a,0],[*b,0]])
        faces=[plane([1000,-1000],[1000,0]),plane([1100,0],[2100,0])]
        poly=np.array([[1.3,.1],[4.3,.1],[4.3,4.],[1.3,4.]])
        info={}
        q=corner_hint(faces,poly,np.zeros(3),.68,info)
        np.testing.assert_allclose(q,[.3,.1,0.],atol=.001)
        for bad in (faces[:1],[faces[0],faces[0]],[faces[0],plane([3000,0],[4000,0])]):
            self.assertIsNone(corner_hint(bad,poly,np.zeros(3),.68,{}))
        self.assertIsNone(corner_hint(faces,poly*.25+[.4,0],np.zeros(3),.68,{}))

    def test_fake_strip_between_measured_wall_and_atlas_requires_localization_loss(self):
        from as2_agent.inspection.route_evidence85 import false_corridor
        room=np.array([[0.,2.],[5.,2.],[5.,5.],[0.,5.]])
        pose=np.array([2.,0.,0.])
        hit=np.column_stack((np.linspace(-.85,.85,30),np.full(30,.65)))
        detour=[[0.,0.],[1.3,.5],[1.3,1.3],[-1.1,1.3],[-1.2,0.]]
        self.assertTrue(false_corridor(room,pose,detour,hit))
        self.assertFalse(false_corridor(room,pose,detour,hit[:5]))
        self.assertFalse(false_corridor(room,pose,detour,hit+[0,1.34]))
        self.assertFalse(false_corridor(room,pose,[[0.,0.],[-1.,0.]],hit))

    def test_low_confidence_expands_then_requests_stationary_recovery(self):
        from as2_agent.inspection.route_review85 import RouteReview
        review=RouteReview()
        self.assertEqual(review.radius,.68)
        for i in range(12):
            review.failure(i*400_000_000,np.array([i*.3,0.,0.]),"OUT_OF_RANGE")
            if i==2:
                self.assertGreater(review.radius,.68)
                self.assertIsNone(review.relocate)
        self.assertGreaterEqual(review.radius,1.5)
        self.assertEqual(review.relocate,"MAP_DRIFT")
        review.restart()
        self.assertIsNone(review.relocate)
        self.assertEqual(review.radius,.68)
        for i in range(25):
            review.failure(i*400_000_000,np.zeros(3),"AMBIGUOUS_SHIFT")
        self.assertIsNone(review.relocate)

    def test_manoeuvre_collects_fixes_and_requires_fresh_scan_on_exit(self):
        from concurrent.futures import ThreadPoolExecutor
        from as2_agent.inspection.route_review85 import RouteReview
        review=RouteReview()
        def match(fix,raw,seed,*args):
            return seed+[.05,0.,0.],dict(support=.98,wide=False)
        with ThreadPoolExecutor(1) as pool,patch("as2_agent.inspection.route_review85.register",match):
            steps=[]
            for i in range(10):
                pose=np.array([-.03*i,0.,.01*i])
                diag={}
                q=review.update(pool,None,None,None,pose,(10+i)*10**8,
                                np.zeros((1,3)),diag,guard="BACK" if i<6 else None)
                pool.submit(lambda:None).result(timeout=2)
                if i<=6:
                    self.assertIsNone(q)
                if i==3:
                    row=diag["alignment85"]
                    self.assertEqual(row["status"],"TRACKED")
                    np.testing.assert_allclose(row["estimate"],pose+[.05,0.,0.],atol=1e-10)
                if i==6:
                    self.assertEqual(diag["alignment85"]["trigger"],"AFTER_MANOEUVRE")
                if q is not None:
                    steps.append(i)
            self.assertEqual(steps,[9])

    def test_expanded_fit_requests_new_global_fix_without_committing_a_jump(self):
        from concurrent.futures import ThreadPoolExecutor
        from as2_agent.inspection.route_review85 import RouteReview
        review=RouteReview()
        review.misses=5
        def match(fix,raw,seed,*args):
            return seed+[1.25,0.,0.],dict(support=.98,wide=True,scene=dict(reason="MATCH"))
        with ThreadPoolExecutor(1) as pool,patch("as2_agent.inspection.route_review85.register",match):
            for i in range(6):
                q=review.update(pool,None,None,None,np.zeros(3),(10+i)*10**8,np.zeros((1,3)),{})
                pool.submit(lambda:None).result(timeout=2)
                self.assertIsNone(q)
        self.assertEqual(review.relocate,"MAP_DRIFT")

    def test_ambiguous_translation_freezes_position_and_discards_votes(self):
        from concurrent.futures import ThreadPoolExecutor
        from as2_agent.inspection.route_review85 import RouteReview
        flags=[dict(scene=dict(reason="AMBIGUOUS_SHIFT",hint="PNP")),
               dict(local_reason="AMBIGUOUS_SHIFT",scene=dict(reason="MATCH")),
               dict(cause="AMBIGUOUS_SHIFT"),dict(held_axis_deg=105.),
               dict(status="AMBIGUOUS_SHIFT"),dict(local_reason="AMBIGUOUS"),
               dict(weak_axes_deg=[105,120])]
        for extra in flags:
            review=RouteReview()
            def match(fix,raw,seed,*args):
                return seed+[0.,.06,.01],dict(support=.99,wide=False,**extra)
            with ThreadPoolExecutor(1) as pool,patch("as2_agent.inspection.route_review85.register",match):
                for i in range(35):
                    pose=np.array([.08*i,0.,0.])
                    diag={}
                    q=review.update(pool,None,None,None,pose,(10+i)*100_000_000,
                                    np.zeros((1,3)),diag)
                    pool.submit(lambda:None).result(timeout=2)
                    self.assertIsNone(q)
                    self.assertFalse(review.votes)
                    self.assertIsNone(review.relocate)
                self.assertGreater(review.stats["rejected"]["AMBIGUOUS_SHIFT"],2)

    def test_clear_ambiguous_clear_starts_a_fresh_vote_sequence(self):
        from concurrent.futures import ThreadPoolExecutor
        from as2_agent.inspection.route_review85 import RouteReview
        review=RouteReview()
        def match(fix,raw,seed,*args):
            reason="AMBIGUOUS_SHIFT" if raw[0,0]==2 else "MATCH"
            return seed+[0.,.045,0.],dict(support=.99,scene=dict(reason=reason))
        with ThreadPoolExecutor(1) as pool,patch("as2_agent.inspection.route_review85.register",match):
            applied=[]
            for i in range(11):
                fit=review.update(pool,None,None,None,np.zeros(3),(10+i)*10**8,np.full((1,3),i),{})
                pool.submit(lambda:None).result(timeout=2)
                if fit is not None:
                    applied.append(i)
            self.assertEqual(applied,[10])

    def test_moving_confirmation_is_propagated_as_search_hint_only(self):
        from as2_agent.inspection.route_review85 import RouteReview
        review=RouteReview()
        review.tracked=(1_000_000_000,np.zeros(3),np.array([.055,0.,0.]))
        pose=np.array([-.15,0.,.30])
        np.testing.assert_allclose(review.projected(1_400_000_000,pose),[-.095,0.,.30])
        self.assertIsNone(review.projected(2_300_000_000,pose))
        review.restart()
        self.assertIsNone(review.projected(1_500_000_000,pose))

    def test_scene_recovers_a_drift_beyond_the_single_icp_gate(self):
        from as2_agent.inspection.route_review85 import register
        from as2_agent.localization.start99 import Structure
        from scipy.spatial import cKDTree
        from depth43 import ROT,TL
        from as2_agent.localization import lidar86
        rng=np.random.default_rng(620)
        # Different vertical surfaces with known correspondence, plus a
        # floor to level the LiDAR. The floor itself is never a match.
        cloud=rng.uniform([.8,-2.,.18],[3.,2.,2.17],(3200,3))
        cloud[:1200,0]=2.9
        cloud[1200:2300,1]=-1.8
        cloud[2300:,1]=1.25
        floor=rng.uniform([0.,-1.6,-.30],[2.2,1.6,-.30],(2000,3))
        raw=(np.vstack((cloud,floor))-TL)@ROT["CAD_Z90"]
        world=cloud+[0.,0.,.30]
        tree=cKDTree(world)
        grid=np.zeros((480,480),np.int8)
        bank=Structure(world,grid,np.array([-200,-240]))
        fix=SimpleNamespace(index=lidar86.Index([cloud,cloud]),route_tree=tree,
                route_structure=bank,clear_pose=lambda p:True,start_issue=lambda p:None,
                reference=(None,None,grid,None,dict(zones={"MEETING":dict(polygon=[])})))
        seed=np.array([.26,-.16,.032])
        fit,info=register(fix,raw,seed)
        self.assertIsNotNone(fit,info)
        self.assertEqual(info["scene"]["reason"],"MATCH")
        self.assertTrue(info["wide"])
        # The final pose uses the coarser keyframe coordinate convention.
        self.assertLess(np.linalg.norm(fit[:2]),.04)
        self.assertLess(abs(fit[2]),.01)
        from as2_agent.inspection.route_review85 import ReviewContext
        far,stats=register(fix,raw,np.array([.86,-.2,.032]),context=ReviewContext(1.10,1))
        self.assertIsNotNone(far,stats)
        self.assertLess(np.linalg.norm(far[:2]),.04)
        self.assertEqual(stats["scene"]["radius_m"],1.10)
        fix.clear_pose=lambda p:False
        self.assertIsNone(register(fix,raw,seed)[0])

    def test_background_retries_after_a_miss_and_uses_distinct_recent_scans(self):
        from concurrent.futures import ThreadPoolExecutor
        from as2_agent.inspection.route_review85 import RouteReview
        review=RouteReview()
        def match(fix,raw,seed,*args):
            if raw[0,0]==0:
                return None,dict(status="UNVERIFIED")
            return seed+[.04,0.,0.],dict(support=.98,wide=False)
        with ThreadPoolExecutor(1) as pool,patch("as2_agent.inspection.route_review85.register",match):
            outputs=[]
            for i in range(14):
                pose=np.array([i*.06,0.,0.])
                tick=(i+1)*100_000_000
                fit=review.update(pool,None,None,None,pose,tick,np.full((1,3),i),{})
                pool.submit(lambda:None).result(timeout=2)
                if fit is not None:
                    outputs.append(i)
                    np.testing.assert_allclose(fit,pose+[.04,0.,0.])
            self.assertEqual(len(outputs),1)
            self.assertLessEqual(outputs[0],10)

    def test_scene_needs_three_recent_votes_without_a_floor_conflict(self):
        from concurrent.futures import ThreadPoolExecutor
        from as2_agent.inspection.route_review85 import RouteReview
        with ThreadPoolExecutor(1) as pool:
            for bad in (False,True):
                review=RouteReview()
                def match(fix,raw,seed,*args):
                    return seed+[.25,0.,0.],dict(support=.98,wide=True,scene=dict(reason="MATCH"))
                with patch("as2_agent.inspection.route_review85.register",match):
                    accepted=[]
                    for i in range(9):
                        if bad and i%4==0:
                            review.reset()
                        pose=np.array([i*.04,0.,0.])
                        diag={}
                        fit=review.update(pool,None,None,None,pose,(10+i)*10**8,np.zeros((1,3)),diag)
                        pool.submit(lambda:None).result(timeout=2)
                        if fit is not None:
                            self.assertGreaterEqual(diag["alignment85"]["votes"],3)
                            accepted.append(i)
                    self.assertEqual(len(accepted),0 if bad else 1)

    def test_moving_scene_uses_capture_pose_and_discards_a_contradictory_vote(self):
        from concurrent.futures import ThreadPoolExecutor
        from as2_agent.inspection.route_review85 import RouteReview
        from as2_agent.localization.map86 import compose
        review=RouteReview()
        shift=np.array([.29,-.12,.04])
        def match(fix,raw,seed,*args):
            offset=shift if raw[0,0]!=2 else shift+[0.,.12,0.]
            return compose(offset,seed),dict(support=.96,wide=True,scene=dict(reason="MATCH"))
        with ThreadPoolExecutor(1) as pool,patch("as2_agent.inspection.route_review85.register",match):
            for i in range(10):
                pose=np.array([i*.055,i*.015,.3+i*.012])
                stamp=(10+i)*100_000_000
                raw=np.full((1,3),i)
                fit=review.update(pool,None,None,None,pose,stamp,raw,{})
                pool.submit(lambda:None).result(timeout=2)
                self.assertIsNone(review.update(pool,None,None,None,pose,stamp,raw,{}))
                if i<9:
                    self.assertIsNone(fit)
                else:
                    np.testing.assert_allclose(fit,compose(shift,pose),atol=1.e-6)

    def test_large_shift_requires_two_votes_with_fresh_scan_and_clearer_floor(self):
        from concurrent.futures import ThreadPoolExecutor
        from as2_agent.inspection.route_review85 import RouteReview
        route=SimpleNamespace(fixed=np.zeros((50,2)))
        live=SimpleNamespace(relative=lambda xy:xy,boundary=lambda:route.fixed)
        for remaining,delay,applied in [(0,100,True),(13,100,False),(0,600,False)]:
            review=RouteReview()
            def fit(fix,raw,seed,outline,fixed):
                return seed+[.22,.49,0.],dict(wide=True,support=.96)
            def counts(route,live,pose):
                return remaining if pose[1]>.4 else 20
            with ThreadPoolExecutor(1) as pool, patch("as2_agent.inspection.route_review85.register",fit), \
                    patch("as2_agent.inspection.route_review85.conflicts",counts):
                accepted=[]
                for i in range(7):
                    pose=np.array([.01*i,0.,0.])
                    q=review.update(pool,None,route,live,pose,(1000+delay*i)*10**6,np.zeros((1,3)),{})
                    pool.submit(lambda:None).result(timeout=1)
                    if q is not None:
                        self.assertGreaterEqual(i,3)
                        np.testing.assert_allclose(q,pose+[.22,.49,0.])
                        accepted.append(i)
                self.assertEqual(len(accepted),int(applied))

    def test_restarted_scan_clock_does_not_disable_updates(self):
        from as2_agent.inspection.route_review85 import RouteReview
        from concurrent.futures import ThreadPoolExecutor
        review=RouteReview()
        with ThreadPoolExecutor(1) as pool,patch('as2_agent.inspection.route_review85.register',return_value=(None,{})) as job:
            def submit(stamp):
                review.update(pool,None,None,None,np.zeros(3),stamp,np.zeros((1,3)),{})
                pool.submit(lambda:None).result(timeout=1)
            submit(500_000_000_000)
            review.reset()
            submit(1_000_000_000)
            self.assertEqual(job.call_count,2)

    def test_jamb_correction_is_bounded_even_for_perfect_matches(self):
        from as2_agent.inspection.meeting85 import registration
        door=DoorView(Fixture.door,Fixture.goal)
        pts=np.column_stack((np.linspace(-1.,1.,80),np.zeros(80)))
        shift=np.array([.4,.6])
        self.assertFalse(registration(door,pts,pts+shift,shift)["accepted"])

    def test_nearby_corner_is_an_initializer_but_parallel_walls_are_ambiguous(self):
        from as2_agent.inspection.route_review85 import outline_seed
        x=np.arange(-2.,2.,.05)
        line=np.column_stack([x,np.ones_like(x)])
        self.assertIsNone(outline_seed(line,line+[0.,.4],np.zeros(3),{}))
        corner=np.vstack((line,np.column_stack([np.zeros_like(x)-1.,x])))
        proposal=outline_seed(corner,corner+[.2,.5],np.zeros(3),{})
        np.testing.assert_allclose(proposal,[.2,.5,0.],atol=.001)

    def test_translation_must_be_confirmed_by_fresh_3d(self):
        from as2_agent.inspection.route_review85 import register
        from depth43 import ROT,TL
        from as2_agent.localization import lidar86
        rng=np.random.default_rng(61)
        cloud=rng.uniform([1.,-3.,.25],[6.,3.,2.15],(1400,3))
        raw=(cloud-TL)@ROT["CAD_Z90"]
        x=np.arange(-2.,2.,.05)
        live=np.vstack((np.column_stack([x,np.ones_like(x)]),
                        np.column_stack([np.zeros_like(x)-1.,x])))
        initial=np.array([.2,.5,0.])
        fix=SimpleNamespace(reference=(None,None,None,None,dict(zones={"MEETING":dict(polygon=[])})),
                            start_issue=lambda pose:None)
        for offset in (initial,np.zeros(3)):
            mapped=cloud+offset
            fix.index=lidar86.Index([mapped,mapped])
            fit,_=register(fix,raw,np.zeros(3),live,live+initial[:2])
            if offset.any():
                np.testing.assert_allclose(fit,initial,atol=.01)
            else:
                self.assertIsNone(fit)


class CommonVisits(_VisitFixture,unittest.TestCase):
    def test_manoeuvres_continue_to_request_observations_but_protect_bindings(self):
        self.point_mode([3.,0.,0.])
        m=self.m
        local=m.route80.local
        for holder,attr,phase in ((local,"back","BACK"),(local,"turn_start","TURN"),
                                  (local.passage,"narrow","NARROW"),(m.route80.side,"anchor","SIDE"),
                                  (m.turn_recovery,"active","RECOVERY")):
            with patch.object(holder,attr,object()):
                self.assertEqual(m.review_guard(.0),phase)
        self.assertEqual(m.review_guard(.30),"TURN")
        m.door_view=SimpleNamespace(lock=True)
        self.assertEqual(m.review_guard(.0),"DOOR")
        m.door_view=None
        self.assertIsNone(m.review_guard(.0))

    def test_ambiguous_scan_does_not_rebind_destination_or_start_recovery(self):
        fix=self.point_mode([3.,0.,0.])
        for _ in range(14):
            self.point_tick()
        point=self.m.point_visit
        fix.reference=(None,None,None,None,dict(zones={"MEETING":dict(polygon=[])}))
        start,goal=point.start.copy(),point.destination.copy()
        def fit(fix,raw,seed,*args):
            return seed+[.03,.05,.01],dict(wide=False,support=.99,held_axis_deg=127.5)
        with patch("as2_agent.inspection.route_review85.register",fit):
            for _ in range(16):
                self.xy[0]+=.015
                self.point_tick()
                self.m.review_pool.submit(lambda:None).result(timeout=2)
        self.assertFalse(self.m.corrections)
        self.assertFalse(self.m.recovery_log)
        self.assertGreater(point.registration.stats["rejected"]["AMBIGUOUS_SHIFT"],1)
        np.testing.assert_array_equal(point.start,start)
        np.testing.assert_array_equal(point.destination,goal)
        np.testing.assert_allclose(self.m.last_pose,self.xy)

    def test_drift_stops_before_using_old_plan_then_restores_same_destination(self):
        fix=self.point_mode([3.,0.,0.])
        for _ in range(16):p=self.point_tick()
        self.assertTrue(p["valid"])
        self.m.point_visit.registration.relocate="MAP_DRIFT"
        self.assertFalse(self.point_tick()["valid"])
        self.assertEqual(self.m.phase,"RELOCALIZING")
        self.assertIsNone(self.m.route)
        self.assertIsNone(self.m.point_visit.origin)
        self.assertIsNotNone(fix.review)
        for _ in range(20):p=self.point_tick()
        self.assertTrue(p["valid"])
        self.assertEqual(fix.register.call_count,2)
        self.assertIsNone(self.m.point_visit.registration.relocate)
        self.assertEqual(self.m.recovery_log[-1]["status"],"RESTORED")
        np.testing.assert_allclose(self.m.point_visit.destination,[3.,0.])

    def test_all_fixed_goals_use_the_same_background_correction(self):
        from as2_agent.inspection.assets85 import POINT_GOALS
        from as2_agent.inspection.station85 import Station
        from tests_lab85 import settings
        for name in sorted(POINT_GOALS):
            with self.subTest(name=name):
                self.m=Station(settings(),name,"visit",[2.,0.,0.],None)
                self.addCleanup(self.m.close)
                fix=self.point_mode([2.,0.,0.])
                for _ in range(12):
                    self.point_tick()
                fix.reference=(None,None,None,None,dict(zones={"MEETING":dict(polygon=[])}))
                def fit(fix,raw,seed,*args):
                    return seed+[0.,.055,0.],dict(wide=False,support=.95)
                with patch("as2_agent.inspection.route_review85.register",fit):
                    for _ in range(9):
                        self.point_tick()
                        self.m.review_pool.submit(lambda:None).result(timeout=2)
                self.assertIsNot(self.m.pool,self.m.review_pool)
                self.assertGreaterEqual(self.m.result()["alignment85"]["completed"],2)
                self.assertEqual([c["method"] for c in self.m.corrections],["SCAN_3D"])
                np.testing.assert_allclose(self.m.last_pose,[0.,.055,0.])
                np.testing.assert_allclose(self.m.point_visit.destination,[2.,-.055])
                self.assertEqual(fix.register.call_count,1)


class Mission(_VisitFixture,unittest.TestCase):
    def setUp(self):
        super().setUp()
        from as2_agent.inspection.meeting85 import MeetingVisit,staging
        from as2_agent.inspection.turn_recovery85 import TurnRecovery
        self.ends=[[.67,.4],[.67,-.4]]
        polygon=[[.67,.9],[.67,-.9],[3.,-.9],[3.,.9]]
        self.data=dict(revision="test",zones={"MEETING":dict(polygon=polygon,door=self.ends)},
                       stations={"MEETING-C":[0.,0.,0.],"MEETING-L":[1.64,0.,.22],
                                 "MEETING-R":[1.64,0.,-.24]})
        m=self.m
        m.revision="test"
        m.label="MEETING-C"
        fix=self.point_mode(self.data["stations"]["MEETING-C"])
        fix.index=None
        grid=np.zeros((310,310),np.int8)
        lo=np.array([-150,-150])
        fix.reference=(None,None,grid,lo,self.data)
        m.turn_recovery=TurnRecovery(fix.reference)
        m.point_visit=PointVisit(polygon)
        m.reset_door_view()
        door=m.door_view
        self.assertTrue(door.restore(dict(along_m=0.,depth_m=0.,width_m=.8,frames=3)))
        door.target=staging(door)
        path=[[0.,0.,0.],[.1,0.,0.],[.8,0.,0.],[1.64,0.,.22],[1.64,0.,-.24]]
        self.closed=False
        self.leaf=True
        self.scan_yaw=0.
        m.meeting=MeetingVisit(self.data,grid,lo,path)
        m.meeting.anchor=dict(accepted=True,shift_m=[0.,0.])
        self.harness,self.step=self.point_actuator()
        self.block=False

    def door_returns(self,ends):
        if self.closed:
            return np.linspace(ends[0],ends[1],17)
        if self.leaf:
            return np.vstack((ends,ends[0]+np.c_[np.linspace(.15,.55,9),np.full(9,-.05)]))
        return np.array(ends)

    def configure(self,r,g):
        h=self.harness
        h.recovery_scan(r,g)
        from as2_agent.navigation.grid50 import rot
        pts=np.rint(((self.door_returns(self.ends)-h.xy)@rot(h.yaw+self.scan_yaw))/.05).astype(int)+MID
        g.occupied[tuple(pts.T)]=True
        if self.block:
            cell=np.rint(((np.array([.67,0.])-h.xy)@rot(h.yaw))/.05).astype(int)+MID
            g.occupied[tuple(cell)]=True
        g.floor[:]=~g.occupied

    def run_until(self,stop,count):
        for _ in range(count):
            self.step(configure=self.configure)
            if stop():
                return
        self.fail(self.harness.row["seek57"])

    def test_rescan_after_entering_photo_radius_before_taking_pictures(self):
        m=self.m
        m.meeting.anchor=None
        m.reset_door_view()
        m.door_view.candidate=lambda *args:None
        self.run_until(lambda:m.entry_m is not None,45)
        m.door_view.candidate=lambda *args:np.array([0.,0.,.8])
        with patch.object(m.meeting,"anchor_pose",return_value=None) as verify:
            for _ in range(3):
                self.step(configure=self.configure)
        self.assertTrue(verify.called)
        self.assertIsNone(m.meeting.anchor)
        self.assertEqual(m.meeting.index,0)
        # A weak first observation cannot freeze a photo-only lock.
        self.assertIsNone(m.door_view.lock)
        with patch.object(m.meeting,"anchor_pose",return_value=None) as retry:
            for _ in range(3):
                self.step(configure=self.configure)
        self.assertTrue(retry.called)

    def test_right_patrol_follows_shifted_goal_and_saves_two_bursts(self):
        from as2_agent.inspection import lab85
        from as2_agent.agent.memory import room_evidence
        import tempfile
        m=self.m
        original=m.meeting
        self.leaf=False
        m.meeting=type(original)(self.data,original.grid,original.lo,original.path,patrol=True)
        m.meeting.anchor=original.anchor
        expected=[1.64,-.20,-.24]
        np.testing.assert_allclose(m.meeting.entry_plan[-1],expected)
        self.assertEqual(self.data["stations"]["MEETING-R"],[1.64,0.,-.24])
        self.run_until(lambda:m.meeting.index or m.outcome,70)
        self.assertEqual(m.meeting.station,"MEETING-R")
        np.testing.assert_allclose(m.point_visit.goal_xy,expected[:2])
        self.run_until(lambda:m.outcome,240)
        self.assertEqual((m.outcome,len(m.samples)),("OBSERVED",6))
        out=m.result()
        self.assertEqual(out["room85"]["views"],["MEETING-C","MEETING-R"])
        np.testing.assert_allclose(out["room85"]["indoor_goal"],expected)
        self.assertEqual(room_evidence(out),"INDOOR_SAMPLES")
        with tempfile.TemporaryDirectory() as tmp:
            m.sample_dir=Path(tmp)
            m.save_samples(m.sample_dir)
            batch=[]
            for f in sorted(m.sample_dir.glob("*.npz")):
                with np.load(f,allow_pickle=False) as s:
                    batch.append(dict(station=str(s["view"]),pose=s["pose"].tolist(),sensor_time=int(s["stamp_ns"]),
                                      captured_at="test",jpeg=s["jpeg"].tobytes()))
        self.assertEqual([f["station"] for f in batch],["MEETING-C"]*3+["MEETING-R"]*3)
        def valid():
            return lab85.station_arrival(batch,out,m.goal_pose,m.label,data=self.data)
        self.assertIsNotNone(valid())
        batch[-1]["pose"]=[1.64,.24,-.24]
        self.assertIsNone(valid())
        batch[-1]["pose"]=expected
        batch[3]["station"]="MEETING-L"
        self.assertIsNone(valid())
        batch[3]["station"]="MEETING-R"
        batch[3]["sensor_time"]=batch[2]["sensor_time"]
        self.assertIsNone(valid())

    def setup_patrol_room(self):
        # Real station transformed into the test door frame.
        from as2_agent.inspection.meeting85 import MeetingVisit
        polygon=[[.67,.525],[.67,-5.725],[6.72,-5.725],[6.72,.525]]
        self.data["zones"]["MEETING"]["polygon"]=polygon
        self.m.point_visit.room=np.array(polygon)
        self.data["stations"]["MEETING-R"]=[.67+1.2166,-.4502,-.9988]
        m=self.m
        old=m.meeting
        m.meeting=MeetingVisit(self.data,old.grid,old.lo,old.path,patrol=True)
        m.meeting.anchor=old.anchor

    def test_right_patrol_map_bends_at_the_sill(self):
        self.setup_patrol_room()
        path=self.m.meeting.entry_plan
        near=path[(path[:,0]>.72)&(path[:,0]<.87)]
        self.assertTrue(len(near))
        self.assertLess(near[-1,2],-.10)

    def test_right_patrol_steers_before_the_rear_clears_without_unlocking_recovery(self):
        self.leaf=False
        self.setup_patrol_room()
        m,h=self.m,self.harness
        self.run_until(lambda:h.xy[0]>=.67,130)
        turns=[]
        for _ in range(50):
            self.step(configure=self.configure)
            if h.xy[0]>.98 or m.outcome:
                break
            if h.row["nav50"].get("result")=="ENTRY_ARC" and h.guard.last[0]>0:
                self.assertLess(h.guard.last[2],-.03)
                self.assertTrue(m.motion_scene.protected_door85)
                self.assertFalse(getattr(m.motion_scene,"past_sill85",False))
                self.assertIsNone(m.route80.local.passage.narrow)
                turns.append(h.xy[0]-.67)
        self.assertTrue(turns)
        self.assertLess(turns[0],.12)
        self.assertLess(h.yaw,-.13)
        self.run_until(lambda:m.outcome,220)
        self.assertEqual((m.outcome,len(m.samples)),("OBSERVED",6))

    def test_entry_steering_waits_for_both_sills_and_regular_crossing_proof(self):
        self.setup_patrol_room()
        room,door=self.m.meeting,self.m.door_view
        room.index=1
        room.state="OPEN"
        door.centre=door.mid-.06*door.out
        scan=dict(state="PARTIAL_FRAME",through_cells=20,through_span_m=.25)
        pose=np.array([.78,0.,0.])
        self.assertIsNotNone(room.entry_jambs(door,pose,scan))
        self.assertIsNone(room.entry_jambs(door,np.array([.70,0.,0.]),scan))
        for update in (dict(panel=True),dict(state="NO_SCAN"),dict(state="BLOCKED"),
                       dict(through_cells=0),dict(through_span_m=.1)):
            self.assertIsNone(room.entry_jambs(door,pose,dict(scan,**update)))
        room.forward=dict(envelope_m=.38)
        self.assertIsNone(room.entry_jambs(door,pose,scan))

    def test_entry_arc_rechecks_rear_corner_current_hits_and_ground(self):
        from as2_agent.inspection.door_arc85 import entry_bend
        from tests65 import scene
        from path6 import MID,N
        live=scene([])
        live.occupied63=np.zeros((N,N),bool)
        live.warning63=np.zeros_like(live.occupied63)
        posts=np.array([[0.,.4],[0.,-.4]])
        target=np.array([1.2,-.65])
        self.assertLess(entry_bend(live,target,posts,1.),0.)
        self.assertIsNone(entry_bend(live,target,np.array([[-.3,.22]]),1.))
        for mask in (live.occupied63,live.warning63):
            mask[MID+12,MID]=True
            self.assertIsNone(entry_bend(live,target,posts,1.))
            mask.fill(False)
        live.unknown=np.array([[.62,0.]])
        self.assertIsNone(entry_bend(live,target,posts,1.))

    def test_patrol_follows_right_turn_until_reaching_the_camera_area(self):
        self.leaf=False
        self.setup_patrol_room()
        m=self.m
        self.run_until(lambda:m.outcome,240)
        self.assertEqual((m.outcome,len(m.samples)),("OBSERVED",6))
        self.assertLess(self.harness.xy[1],-.35)
        self.assertLess(abs(self.harness.yaw+.9988),.18)

    def test_right_patrol_checks_near_and_far_sweeps_with_open_leaf(self):
        from path6 import MID
        self.setup_patrol_room()
        m=self.m
        def confirmed(r,g):
            self.configure(r,g)
            cells=(np.argwhere(g.occupied)-MID).tolist()
            r["map17"].update(occ=cells,weak=[],drops=[])
            g.diag["evidence19"].update(confirmed=cells,clusters=[
                dict(decision="CONFIRMED",points=350,count=10,cells=cells,
                     centre_mm=[0,0,300],kind42="BULK",sign=1)])
        streak=0
        for _ in range(320):
            self.step(configure=confirmed)
            if m.outcome:
                break
            r=self.harness.row
            rejected=(r["seek57"]["phase"]=="ROUTE_BLOCKED" and r["nav50"].get("result")=="INDOOR_ARC")
            streak=streak+1 if rejected else 0
            self.assertLess(streak,5)
        self.assertEqual((m.outcome,len(m.samples)),("OBSERVED",6))

    def test_door_and_right_photos_both_inform_the_room_result(self):
        from tests_inspect85 import frame,item
        from as2_agent.inspection import lab85
        def sample(site,i,*objects):
            image=np.full((108,192,3),i,np.uint8)
            image[:,::2]+=12
            return frame(*objects,station=site,image=image,sensor_time=i,
                         lidar_door="OPEN" if site=="MEETING-C" else "UNKNOWN")
        def check(door,inside,task="both"):
            with patch.object(lab85,"room_config",return_value={}),patch("as2_agent.agent.meeting_skill.active",return_value=""):
                return lab85.decide("MEETING",door+inside,None,None,self.data,entered=True,room_check=task)
        c=[sample("MEETING-C",k) for k in (180,181,182)]
        r=[sample("MEETING-R",k) for k in (183,184,185)]
        result=check(c,r)
        self.assertEqual((result["door"],result["people"],result["light"]),("OPEN","NOT_SEEN","ON"))
        self.assertEqual(len(result["room_samples"]),6)
        self.assertEqual(check(c[:1],r)["people"],"UNKNOWN")
        self.assertEqual(check(c,r[:1])["people"],"UNKNOWN")
        dark=[sample("MEETING-C",k) for k in (50,51,52)]
        self.assertEqual(check(dark,r,"light")["light"],"UNKNOWN")
        c[0]=sample("MEETING-C",180,item(4,"person",inside=False))
        self.assertEqual(check(c,r)["people"],"NOT_SEEN")
        c[0]=sample("MEETING-C",180,item(4,"person",inside=True))
        self.assertEqual(check(c,r,"people")["people"],"PRESENT")
        r[0]=sample("MEETING-R",183,item(4,"person",inside=True))
        self.assertEqual(check(dark,r)["people"],"PRESENT")

    def test_room_stops_at_three_views_and_checks_their_timestamps(self):
        from as2_agent.inspection import lab85
        from as2_agent.inspection.meeting85 import ROOM
        m=self.m
        self.run_until(lambda:m.outcome,240)
        self.assertEqual(m.outcome,"OBSERVED")
        self.assertEqual(len(m.samples),9)
        out=m.result()
        batch=[dict(jpeg=b,station=ROOM[i//3],pose=q,captured_at=a,sensor_time=stamp)
               for i,(_,q,b,_,a,stamp) in enumerate(m.samples)]
        def validate():
            return lab85.station_arrival(batch,out,m.goal_pose,m.label,data=self.data)
        self.assertIsNotNone(validate())
        batch[3]["station"]="MEETING-C"
        self.assertIsNone(validate())
        batch[3]["station"]="MEETING-L"
        batch[6]["sensor_time"]=batch[5]["sensor_time"]
        self.assertIsNone(validate())

    def test_closed_glass_with_floor_beyond_never_enters(self):
        self.closed=True
        self.run_until(lambda:self.m.outcome,30)
        self.assertEqual(self.m.meeting.state,"CLOSED")
        self.assertIsNone(self.m.point_visit.portal)
        self.assertEqual(len(self.m.samples),3)
        np.testing.assert_allclose(self.harness.xy,[0.,0.])

    def start_outside(self,x,y=0.,yaw=0.):
        pose=np.array([x,y,yaw])
        self.m.cart_fix.register.return_value=(pose,"VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        self.m.cart_fix.correct.return_value=pose
        self.harness.xy=pose[:2].copy()
        self.harness.yaw=yaw
        self.leaf=False

    def start_inside(self,*,enabled=True):
        m=self.m
        m.exit_template=m.meeting if enabled else None
        m.meeting=m.door_view=None
        m.label="HOME"
        m.goal_pose=[-.6,0.,np.pi]
        self.start_outside(1.27,0.,np.pi)

    def lock_exit(self):
        m=self.m
        self.run_until(lambda:m.point_visit.origin is not None,20)
        self.assertIsNotNone(m.door_view)
        self.assertIsNone(m.point_visit.portal)
        self.assertTrue(m.door_view.restore(dict(along_m=0.,depth_m=0.,width_m=.8,frames=3)))
        m.meeting.anchor=dict(accepted=True,shift_m=[0.,0.])

    def test_turn_translation_uses_observed_odometry_not_model_speed(self):
        from as2_agent.inspection.turn_recovery85 import PivotTravel
        from as2_agent.navigation.grid50 import rot
        tracker=PivotTravel()
        pose=np.array([2.,3.,-2.95])
        for i in range(16):
            pose[2]=np.arctan2(np.sin(pose[2]-.035),np.cos(pose[2]-.035))
            note=tracker.update(pose,(i+1)*100_000_000,-.18)
        self.assertEqual(note["forward_m"],0.)
        start=pose.copy()
        for i in range(20):
            pose[:2]+=.005*rot(pose[2])[:,0]
            pose[2]-=.015
            note=tracker.update(pose,(i+17)*100_000_000,-.18)
        self.assertAlmostEqual(note["forward_m"],(pose[:2]-start[:2])@rot(pose[2])[:,0],places=4)
        self.assertIsNone(tracker.update(pose,4_700_000_000,None))
        self.assertEqual(tracker.forward,0.)

    def test_pivot_counts_coasting_without_starting_a_new_turn(self):
        from as2_agent.inspection.turn_recovery85 import PivotTravel
        tracker=PivotTravel()
        tracker.update(np.zeros(3),100_000_000,.18)
        tracker.update(np.array([.13,0.,0.]),200_000_000,.18)
        # No fresh turn acknowledgement. Count 3 cm of coast against
        # the clearance step, but do not authorize a new reverse request.
        self.assertIsNone(tracker.update(np.array([.16,0.,0.]),300_000_000,None))
        self.assertAlmostEqual(tracker.forward,.16)
        self.assertIsNone(tracker.update(np.array([.19,0.,0.]),800_000_000,None))
        self.assertEqual(tracker.forward,0.)

    def drift_inside(self,*,veto=False,missing=False,rear_from=None,recoil=0.):
        from as2_agent.navigation.grid50 import rot
        self.start_inside()
        self.start_outside(2.08,.12,.25)
        h=self.harness
        def configure(row,world):
            self.configure(row,world)
            if rear_from is not None:
                world.floor[:MID]=False
                row["map17"]["floor"]=[v for v in row["map17"]["floor"] if v[0]>0]
                row["path"]["map47"].update(rear=[[x,y] for x in range(rear_from,-7)
                                                   for y in range(-5,6)],rear_brake63=[])
            if not missing:
                row["map17"].update(occ=(np.argwhere(world.occupied)-MID).tolist(),weak=[],drops=[])
            if h.guard.last[2] and not any(h.guard.last[:2]):
                row["applied_turn61"]=h.guard.last[2]
            if veto:
                row["strips57"]["rear"]["raw_ok58"]=False
        records=[]
        for i in range(100):
            yaw=h.yaw
            self.step(configure=configure)
            turn=h.guard.last[2]
            if turn and not any(h.guard.last[:2]):
                h.xy+=.0052*rot(yaw)[:,0]
            diag=h.row["seek57"]
            records.append((diag,h.row["nav50"].copy(),h.row.get("rear58",{}),h.guard.last[:]))
            status=diag.get("exit_drift85",{}).get("status")
            if status=="BRAKE" and recoil:
                h.xy-=recoil*rot(h.yaw)[:,0]
                recoil=0.
            if status in ("VETO","COMPLETE","CANCELLED"):
                break
        return records

    def test_exit_after_drifting_turn_brakes_before_one_checked_correction(self):
        records=self.drift_inside()
        checks=[d["exit_drift85"]["status"] for d,*_ in records if "exit_drift85" in d]
        self.assertEqual(checks,["BRAKE","BACKUP","COMPLETE"])
        self.assertTrue(all(not any(cmd) for d,_,_,cmd in records
                            if d.get("exit_drift85",{}).get("status")=="BRAKE"))
        moves=[(n,rear) for _,n,rear,cmd in records if cmd[0]<0]
        self.assertTrue(moves)
        self.assertTrue(all(rear["reason"]=="SUPPORTED" for _,rear in moves))
        self.assertLessEqual(max(a["limit_m"] for _,a in moves),.15)
        self.assertEqual(len({n["leg_seq"] for n,_ in moves}),1)
        self.assertIsNone(self.m.point_visit.portal)
        self.assertEqual(self.m.meeting.station,"EXIT_APPROACH")

    def test_exit_drift_rechecks_offset_after_braking(self):
        records=self.drift_inside(recoil=.025)
        self.assertTrue(any("exit_drift85" in d for d,*_ in records))
        self.assertFalse(any(cmd[0]<0 for *_,cmd in records))
        self.assertEqual(records[-1][0]["exit_drift85"]["status"],"CANCELLED")

    def test_exit_drift_rejects_shortened_retreat_without_enough_goal_progress(self):
        # The 7 cm ground probe leaves only 5 cm to travel. At this
        # oblique angle the distance to the staging point shrinks by less.
        records=self.drift_inside(rear_from=-9)
        self.assertFalse(any(cmd[0]<0 for *_,cmd in records))
        self.assertEqual(records[-1][0]["exit_drift85"]["reason"],"INSUFFICIENT_PROGRESS")
        self.assertAlmostEqual(records[-1][2]["limit_m"],.05)
        self.assertIsNone(self.m.route80.local.back)

    def test_exit_drift_shorter_verified_retreat_still_makes_progress(self):
        from as2_agent.navigation.field56 import cue
        records=self.drift_inside(rear_from=-10)
        self.assertEqual(records[-1][0]["exit_drift85"]["status"],"COMPLETE")
        approved=[(d,n) for d,n,_,_ in records if d.get("exit_drift85",{}).get("status")=="BACKUP"]
        self.assertEqual(len(approved),1)
        diag,nav=approved[0]
        self.assertEqual(nav["attempt60"]["trigger"],"PIVOT_DRIFT")
        self.assertAlmostEqual(diag["exit_drift85"]["planned_m"],.10)
        self.assertGreaterEqual(nav["attempt60"]["gain_m"],.05)
        row=dict(follow6=dict(why="BACKUP57"),seek57=diag,
                 mission78=dict(kind="station",target="HOME"),nav50=nav)
        message=cue(row,{})[1]
        self.assertIn("转向",message)
        self.assertIn("10",message)

    def test_exit_drift_veto_does_not_restore_the_full_forward_step(self):
        from as2_agent.navigation.grid50 import Scene,N
        records=self.drift_inside(veto=True)
        self.assertEqual(records[-1][0]["exit_drift85"]["status"],"VETO")
        # After a long stop there is no fresh turn feedback or new displacement.
        local=self.m.route80.local
        local.cancel()
        occ=np.zeros((N,N),bool)
        check=local.check_advance(Scene(occ,~occ),self.m.point_visit.last_odom,-1.2)
        self.assertLessEqual(check["probe_m"],.05)

    def test_exit_drift_never_reverses_through_a_rear_veto(self):
        records=self.drift_inside(veto=True)
        self.assertTrue(any(d.get("exit_drift85",{}).get("status")=="VETO" for d,*_ in records))
        self.assertFalse(any(cmd[0]<0 for *_,cmd in records))
        self.assertIsNone(self.m.point_visit.portal)

    def test_exit_drift_incomplete_live_grid_vetoes_even_with_ground(self):
        records=self.drift_inside(missing=True)
        veto=records[-1][0]["exit_drift85"]
        self.assertEqual(veto["status"],"VETO")
        self.assertEqual(veto["reason"],"SWEEP_VETO")
        self.assertEqual(veto["rear"],"SUPPORTED")
        self.assertFalse(any(cmd[0]<0 for *_,cmd in records))

    def side_exit(self):
        self.start_inside()
        self.start_outside(1.60,.42,np.pi+.83)
        self.lock_exit()

    def test_exit_from_side_checks_arc_before_moving_and_resumes_home(self):
        self.side_exit()
        m,h=self.m,self.harness
        self.run_until(lambda:m.point_visit.portal is not None or any(h.guard.last),35)
        self.assertIsNotNone(m.point_visit.portal,h.row["seek57"])
        self.assertEqual(len(m.meeting.scans),3)
        self.assertGreater(h.xy[1],.40)
        self.assertFalse(any(h.guard.last))
        self.run_until(lambda:any(h.guard.last),8)
        self.assertGreater(h.guard.last[0],0.)
        self.assertLess(h.guard.last[2],0.)
        self.run_until(lambda:m.meeting is None or m.outcome,180)
        self.assertIsNone(m.outcome)
        self.assertIsNone(m.meeting)
        self.assertIsNone(m.point_visit.portal)
        np.testing.assert_allclose(m.point_visit.goal_xy,[-.6,0.])

    def test_off_axis_start_can_turn_into_a_checked_curve_without_chasing_a_stop(self):
        self.start_inside()
        self.start_outside(1.53,-.68,np.pi-.78)
        # The wide side of the room, with both doorposts present.
        polygon=[[.67,.525],[.67,-5.725],[6.72,-5.725],[6.72,.525]]
        self.data["zones"]["MEETING"]["polygon"]=polygon
        m,h=self.m,self.harness
        m.point_visit.room=np.asarray(polygon)
        self.lock_exit()
        self.run_until(lambda:m.meeting.index or m.outcome,80)
        self.assertTrue(m.meeting.index)
        self.assertGreater(abs(h.xy[1]),.40)
        self.run_until(lambda:m.meeting is None or m.outcome,200)
        self.assertIsNone(m.outcome)
        self.assertIsNone(m.meeting)
        np.testing.assert_allclose(m.point_visit.goal_xy,[-.6,0.])

    def test_grazing_approach_turns_further_when_no_outgoing_arc_fits(self):
        self.start_inside()
        self.start_outside(1.37,-.48,np.pi-np.deg2rad(69.))
        polygon=[[.67,.525],[.67,-5.725],[6.72,-5.725],[6.72,.525]]
        self.data["zones"]["MEETING"]["polygon"]=polygon
        self.m.point_visit.room=np.asarray(polygon)
        self.lock_exit()
        # No curve fits with the nose nearly parallel to the wall.
        with patch("as2_agent.inspection.door_arc85.exit_arc",return_value=None):
            self.run_until(lambda:"exit_arc85" in self.harness.row["seek57"],8)
        detail=self.harness.row["seek57"]["exit_arc85"]
        self.assertEqual(detail["state"],"TURN_TO_ARC")
        self.assertGreater(detail["turn_rad"],0.)
        self.assertIsNone(self.m.point_visit.portal)
        self.assertLess(self.m.point_visit.goal_xy[0],.67)

    def test_new_obstacle_during_side_exit_revokes_clearance(self):
        self.side_exit()
        m=self.m
        self.run_until(lambda:m.point_visit.portal is not None or any(self.harness.guard.last),35)
        self.assertIsNotNone(m.point_visit.portal)
        self.block=True
        self.step(configure=self.configure)
        self.assertIsNone(m.point_visit.portal)
        self.assertEqual(m.outcome,"EXIT_BLOCKED")
        self.assertFalse(any(self.harness.guard.last))

    def test_exit_has_only_an_outdoor_goal_even_if_the_old_indoor_point_is_blocked(self):
        from as2_agent.inspection.meeting85 import MeetingExit
        from as2_agent.mapping.navigation99 import CELL
        from as2_agent.mapping.passage99 import clear
        room=self.m.meeting
        cell=np.floor(np.array([1.27,.18])/CELL).astype(int)-room.lo
        room.grid[tuple(cell)]=100
        self.assertFalse(clear(room.grid,room.lo,[[1.27,0.,np.pi]],.42))
        exit_visit=MeetingExit(room)
        self.assertEqual(exit_visit.entry_plan.shape,(1,3))
        self.assertLess(exit_visit.entry_plan[0,0],.67)
        self.assertTrue(clear(room.grid,room.lo,exit_visit.entry_plan,.42))
        np.testing.assert_allclose(exit_visit.door.target,exit_visit.entry_plan[0])
        self.assertIsNone(exit_visit.door.lock)
        self.assertEqual(exit_visit.index,0)

    def test_side_preview_does_not_open_the_room_on_one_visible_jamb(self):
        self.side_exit()
        self.door_returns=lambda ends:np.asarray(ends[:1])
        m=self.m
        self.run_until(lambda:any(self.harness.guard.last),30)
        self.assertEqual(self.harness.row["seek57"]["exit_arc85"]["state"],"SEALED_APPROACH")
        self.assertGreater(self.harness.guard.last[0],0.)
        self.assertIsNone(m.point_visit.portal)
        self.assertEqual(m.meeting.index,0)
        self.assertFalse(m.samples)

    def test_live_obstacle_cannot_retarget_the_robot_to_an_indoor_pose(self):
        self.start_inside()
        self.start_outside(1.76,.03,np.pi)
        self.lock_exit()
        m=self.m
        previous=m.point_visit.goal_xy.copy()
        for _ in range(9):
            self.step([1.27,.17],configure=self.configure)
            self.assertLess(m.point_visit.goal_xy[0],.67)
            np.testing.assert_allclose(m.point_visit.goal_xy,previous)
        self.assertIsNone(m.point_visit.portal)

    def test_exit_can_verify_a_clear_line_before_the_former_stop(self):
        self.start_inside()
        self.start_outside(1.76,.03,np.pi)
        self.lock_exit()
        m,h=self.m,self.harness
        self.run_until(lambda:m.meeting.index or any(h.guard.last),35)
        self.assertEqual(m.meeting.index,1)
        self.assertAlmostEqual(h.xy[0],1.76)
        self.assertEqual(len(m.meeting.scans),3)
        self.assertLess(m.point_visit.goal_xy[0],.67)

    def test_off_axis_exit_curves_to_outside_with_the_whole_door_still_sealed(self):
        self.start_inside()
        self.start_outside(1.53,.68,np.pi+.78)
        self.lock_exit()
        m=self.m
        leg=m.meeting
        route=leg.plan_approach(lambda *_:self.fail("coarse door disconnected"),m.last_pose,
                                leg.entry_plan[0],m.turn_recovery.fixed)
        self.assertLess(route[-1][0],.67)
        self.assertGreater(len(route),3)
        np.testing.assert_allclose(route[-1],m.point_visit.goal_xy)
        self.assertIsNone(m.point_visit.portal)
        self.assertEqual(leg.index,0)

    def test_side_approach_never_authorizes_missing_jamb_or_floor(self):
        self.side_exit()
        m=self.m
        def incomplete(r,g):
            self.configure(r,g)
            g.occupied[:]=False
            g.floor[:]=False
        for _ in range(16):
            self.step(configure=incomplete)
            self.assertIsNone(m.point_visit.portal)
            self.assertFalse(m.meeting.index)

    def test_side_exit_must_not_mix_clear_scans_across_a_blockage(self):
        self.side_exit()
        m=self.m
        self.run_until(lambda:len(m.samples)==2,24)
        self.block=True
        self.step(configure=self.configure)
        self.assertFalse(m.samples)
        self.assertIsNone(m.point_visit.portal)
        self.block=False
        for _ in range(4):
            self.step(configure=self.configure)
            self.assertIsNone(m.point_visit.portal)

    def test_closed_door_never_allows_side_exit(self):
        self.side_exit()
        self.closed=True
        for _ in range(25):
            self.step(configure=self.configure)
            self.assertIsNone(self.m.point_visit.portal)
            if self.m.outcome:break

    def test_regular_entry_steers_to_camera_as_soon_as_tail_clears(self):
        m,h=self.m,self.harness
        self.leaf=False
        self.data["stations"]["MEETING-L"]=[1.90,-.42,-.50]
        self.data["stations"]["MEETING-R"]=[1.90,-.42,-.90]
        m.meeting.path[-2:]=[self.data["stations"][key] for key in ("MEETING-L","MEETING-R")]
        m.meeting.entry_plan[-1]=m.meeting.path[-2]
        self.run_until(lambda:m.meeting.index==1,55)
        self.assertFalse(m.meeting.rolling_entry)
        turns=[]
        for _ in range(150):
            self.step(configure=self.configure)
            # Ordinary steering corrections within the passage are allowed.
            # The actual camera handoff requires both planes behind the tail.
            if h.row["nav50"].get("result")=="INDOOR_ARC" and h.guard.last[0]>0:
                self.assertLess(h.guard.last[2],-.015)
                turns.append(m.last_pose[0]-.67)
            if h.xy[0]>1.31 or m.outcome:break
        self.assertTrue(turns,h.row["seek57"])
        self.assertGreaterEqual(min(turns),.45)
        self.assertLess(min(turns),.58)

    def test_indoor_home_waits_for_fresh_exit_then_resumes_home(self):
        self.start_inside()
        self.lock_exit()
        m=self.m
        self.run_until(lambda:m.point_visit.portal is not None or m.outcome,40)
        self.assertIsNone(m.outcome)
        self.assertEqual(len(m.meeting.scans),3)
        self.assertIsNotNone(m.point_visit.portal)
        self.run_until(lambda:m.meeting is None or m.outcome,150)
        self.assertLess(self.harness.xy[0],.22)
        self.assertIsNone(m.point_visit.portal)
        self.assertIsNone(m.outcome)
        np.testing.assert_allclose(m.point_visit.goal_xy,[-.6,0.])
        self.run_until(lambda:m.outcome,100)
        self.assertEqual(m.outcome,"RETURNED")
        self.assertEqual(m.samples,[])
        self.assertEqual(m.result()["exit85"]["status"],"CLEARED")

    def test_exit_approach_is_callable_away_from_pose_and_checks_static_sweep(self):
        self.start_inside()
        self.start_outside(1.76,.03,np.pi)
        self.lock_exit()
        leg=self.m.meeting
        goal=leg.entry_plan[0]
        route=leg.plan_approach(lambda *_:self.fail("clear short segment"),[1.76,.03,np.pi],goal,None)
        np.testing.assert_allclose(route[-1],goal[:2])
        self.run_until(lambda:leg.index or self.m.outcome,100)
        self.assertEqual(leg.index,1)
        self.assertAlmostEqual(self.harness.xy[0],1.76)

    def test_disconnected_outbound_goal_can_change_without_opening_the_door(self):
        self.start_inside()
        self.start_outside(2.06,.02,np.pi)
        m=self.m
        self.run_until(lambda:m.meeting is not None,20)
        # The old target can become unreachable after a correction.
        old=m.meeting.selected
        with patch.object(m.meeting,"plan_approach",side_effect=ValueError("disconnected")):
            self.run_until(lambda:m.outcome or m.meeting.selected!=old,16)
        self.assertIsNone(m.outcome)
        self.assertNotEqual(m.meeting.selected,old)
        self.assertLess(m.point_visit.goal_xy[0],.67)
        self.assertIsNone(m.point_visit.portal)
        self.assertFalse(any(self.harness.guard.last))

    def test_disconnected_indoor_return_replans_after_one_measured_step(self):
        from as2_agent.inspection.semantic85 import NoRoute
        from unittest.mock import Mock
        self.start_inside()
        self.start_outside(2.08,.12,.25)
        m,h=self.m,self.harness
        self.run_until(lambda:m.meeting is not None,20)
        m.wall_map=Mock(reconcile=lambda scene,*args:scene)
        def configure(row,world):
            self.configure(row,world)
            row["map17"].update(occ=(np.argwhere(world.occupied)-MID).tolist(),weak=[],drops=[])
        # Simulate no connected exit at the present pose. Leave the synthetic
        # LiDAR, controller, odometry, completion and replanning gates intact.
        forecast={"BACKUP":dict(leg_m=.05,opened=["EXIT_LEFT"])}
        moves=[]
        with patch.object(m.meeting,"plan_approach",side_effect=NoRoute("disconnected")), \
             patch("as2_agent.inspection.route_recovery85.forecast",return_value=forecast):
            for _ in range(40):
                self.step(configure=configure)
                self.assertIsNone(m.point_visit.portal)
                if h.guard.last[0]<0:
                    moves.append(h.row["nav50"]["leg_seq"])
                    self.assertEqual(h.row["rear58"]["reason"],"SUPPORTED")
                status=h.row["seek57"].get("route_recovery85",{}).get("status")
                if status=="REPLAN_FROM_MEASUREMENT":
                    break
        self.assertEqual(status,"REPLAN_FROM_MEASUREMENT")
        self.assertFalse(any(h.guard.last))
        self.assertEqual(len(set(moves)),1)
        self.assertIsNone(m.outcome)
        self.assertFalse(m.exit_unroutable)
        self.assertIsNone(m.route_retry)
        self.assertEqual(m.phase,"STATION_REPLAN")

    def test_initial_exit_choice_is_bound_once_and_never_unlocks_the_portal(self):
        import json,tempfile
        from pathlib import Path
        from as2_agent.agent.task_loop import TaskLoop
        from as2_agent.inspection.recovery_advice85 import RecoveryAdvice,answer_stall
        from test_task_loop import Replies
        self.start_inside()
        self.start_outside(2.06,.02,np.pi)
        m,h=self.m,self.harness
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"stall.enabled").write_text("fixed")
            m.advice=RecoveryAdvice(folder,"HOME",None)
            loop=TaskLoop(Replies('{"choice":"EXIT_LEFT"}'),"检查会议室并返回",["MEETING"],True)
            self.run_until(lambda:(folder/"stall_request.json").exists() or any(h.guard.last),25)
            self.assertFalse(any(h.guard.last))
            answer_stall(folder,loop)
            request=json.loads(loop.model.inputs[0])
            self.assertEqual(request["goal"],"检查会议室并返回")
            self.assertEqual(request["event"],"EXIT_GOAL")
            self.assertEqual(set(request["options"]),{"EXIT_LEFT","EXIT_CENTER","EXIT_RIGHT"})
            self.assertNotIn("REPLAN",request["options"])
            self.step(configure=self.configure)
            self.assertEqual(m.meeting.selected,"EXIT_LEFT")
            self.assertLess(m.point_visit.goal_xy[1],0)
            np.testing.assert_allclose(m.point_visit.goal_xy,m.meeting.entry_plan[-1,:2])
            self.assertIsNone(m.point_visit.portal)
            self.assertFalse(any(h.guard.last))
            self.run_until(lambda:m.route is not None,10)
            np.testing.assert_allclose(m.route[-1],m.point_visit.goal_xy)
            self.assertFalse((folder/"stall_request.json").exists())

    def test_stalled_indoor_return_can_replan_and_relocate_before_door(self):
        from as2_agent.inspection.recovery_advice85 import StallReview
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        self.start_inside()
        self.start_outside(2.06,.02,np.pi)
        m=self.m
        self.run_until(lambda:m.point_visit.origin is not None,20)
        self.assertTrue(m.point_visit.inside)
        self.assertFalse(m.meeting.index)
        with tempfile.TemporaryDirectory() as tmp:
            stall=StallReview(Path(tmp),"HOME",can_defer=True)
            m.advice=SimpleNamespace(stall=stall,pending=None,active=None,reset=lambda:None)
            def tick(t):
                m.review_stall(dict(t_s=t,seek57=dict(exit85="EXIT_APPROACH",advice_gate85="RETRY_PAUSE"),
                                    path=dict(twist=[0.,0.,0.])),dict(valid=False),"ROUTE_NO_ROUTE")
            tick(1)
            tick(8)
            choices=set(stall.events[-1]["options"])
            self.assertTrue({"WAIT","REPLAN","RELOCALIZE","EXIT_RIGHT"}<=choices)
            from as2_agent.inspection.recovery_advice85 import answer_stall
            from as2_agent.agent.task_loop import TaskLoop
            from test_task_loop import Replies
            loop=TaskLoop(Replies('{"choice":"EXIT_RIGHT"}'),"离开会议室并返回",[],True)
            answer_stall(Path(tmp),loop)
            previous=m.point_visit.goal_xy.copy()
            tick(8.1)
            self.assertFalse(np.allclose(previous,m.point_visit.goal_xy))
            self.assertLess(m.point_visit.goal_xy[0],.67)
            self.assertGreater(m.point_visit.goal_xy[1],0)
            self.assertIsNone(m.point_visit.portal)
            np.testing.assert_allclose(m.point_visit.goal_xy,m.meeting.entry_plan[0,:2])
            m.reset_door_view()
            np.testing.assert_allclose(m.point_visit.goal_xy,m.meeting.entry_plan[0,:2])
            m.meeting.index=1
            tick(9)
            self.assertIsNone(stall.pending)
            tick(16)
            self.assertEqual(stall.events[-1]["options"],["WAIT","STOP"])
            m.advice=None

    def test_indoor_relocalization_cannot_jump_across_the_closed_boundary(self):
        self.start_inside()
        self.start_outside(2.06,.02,np.pi)
        m=self.m
        self.run_until(lambda:m.point_visit.origin is not None,20)
        m.request_fix=True
        self.step(configure=self.configure)
        self.assertTrue(m.recovery["must_be_inside"])
        self.run_until(lambda:m.point_visit.origin is not None,25)
        self.assertTrue(m.meeting.exiting)
        self.assertIsNone(m.point_visit.portal)
        self.assertFalse(m.meeting.index)
        self.assertIsNone(m.meeting.anchor)
        m.request_fix=True
        self.step(configure=self.configure)
        self.start_outside(-.6)
        self.run_until(lambda:m.outcome,25)
        self.assertEqual(m.outcome,"EXIT_UNVERIFIED")
        self.assertFalse(any(self.harness.guard.last))

    def test_exit_requires_new_anchor_after_alignment_and_aborts_on_reset(self):
        self.start_inside()
        self.lock_exit()
        m=self.m
        m.reset_door_view()
        self.assertIs(m.door_view,m.meeting.door)
        self.assertIsNone(m.meeting.anchor)
        self.assertIsNone(m.door_view.lock)
        np.testing.assert_allclose(m.door_view.goal[:2],m.point_visit.goal_xy)
        self.lock_exit()
        self.run_until(lambda:m.point_visit.portal is not None,40)
        def restart(r,g):
            self.configure(r,g)
            g.diag["map47"]["reset"]="TEST"
        self.step(configure=restart)
        self.assertEqual(m.outcome,"EXIT_UNVERIFIED")
        self.assertIsNone(m.point_visit.portal)
        self.assertFalse(any(self.harness.guard.last))

    def test_stale_exit_proof_is_revoked(self):
        self.start_inside()
        self.lock_exit()
        self.run_until(lambda:self.m.point_visit.portal is not None,40)
        saved=self.m.meeting.saved
        saved[-1]=(*saved[-1][:-1],saved[-1][-1]-2_000_000_000)
        self.step(configure=self.configure)
        self.assertEqual(self.m.outcome,"EXIT_UNVERIFIED")
        self.assertIsNone(self.m.point_visit.portal)
        self.assertFalse(any(self.harness.guard.last))

    def test_indoor_closed_door_cannot_count_as_home(self):
        self.start_inside()
        self.closed=True
        self.lock_exit()
        self.run_until(lambda:self.m.outcome,50)
        self.assertEqual(self.m.outcome,"EXIT_BLOCKED")
        self.assertIsNone(self.m.point_visit.portal)
        self.assertFalse(any(self.harness.guard.last))

    def test_no_verified_door_keeps_localization_and_stops(self):
        self.start_inside(enabled=False)
        self.run_until(lambda:self.m.outcome,30)
        self.assertEqual(self.m.outcome,"EXIT_UNVERIFIED")
        self.assertIsNotNone(self.m.first_fix)
        self.assertIsNone(self.m.point_visit.portal)

    def test_exit_obstacle_revokes_passage_and_stops(self):
        self.start_inside()
        self.lock_exit()
        self.run_until(lambda:self.m.point_visit.portal is not None,40)
        self.block=True
        self.step(configure=self.configure)
        self.assertIsNone(self.m.point_visit.portal)
        self.assertFalse(any(self.harness.guard.last))

    def test_approach_checks_door_in_motion_and_keeps_both_indoor_photos(self):
        from as2_agent.inspection.meeting85 import arrival,ROOM
        self.start_outside(-.82)
        m=self.m
        self.run_until(lambda:m.meeting.index or m.outcome,100)
        self.assertEqual(m.meeting.index,1)
        self.assertGreater(self.harness.guard.last[0],0.)
        self.assertLess(self.harness.xy[0],-.20)
        self.assertIsNotNone(m.point_visit.portal)
        np.testing.assert_allclose(m.point_visit.goal_xy,[1.64,0.])
        self.assertEqual(m.meeting.forward["envelope_m"],.42)
        self.assertNotIn("pending_entry85",self.harness.row["nav50"])
        self.run_until(lambda:m.outcome,230)
        self.assertEqual(len(m.samples),9)
        batch=[dict(jpeg=b,station=ROOM[i//3],pose=q,captured_at=a,sensor_time=t)
               for i,(_,q,b,_,a,t) in enumerate(m.samples)]
        self.assertIsNotNone(arrival(batch,m.result(),self.data))
        batch[0]["pose"]=[-2.,0.,0.]
        self.assertIsNone(arrival(batch,m.result(),self.data))

    def test_sill_start_waits_for_anchor_and_verifies_before_motion(self):
        from as2_agent.inspection.meeting85 import arrival,ROOM
        from as2_agent.inspection.semantic85 import StartBlocked
        self.start_outside(.59,.02)
        m=self.m
        m.planner.side_effect=StartBlocked("sealed entrance")
        m.meeting.anchor=None
        m.reset_door_view()
        for _ in range(16):
            self.step(configure=self.configure)
            self.assertIsNone(m.outcome)
            self.assertIsNone(m.point_visit.portal)
            self.assertFalse(any(self.harness.guard.last))
        self.assertEqual(m.phase,"WAIT_DOOR_ANCHOR")
        self.assertTrue(m.door_view.restore(dict(along_m=0.,depth_m=0.,width_m=.8,frames=3)))
        m.meeting.anchor=dict(accepted=True,shift_m=[0.,0.])
        self.run_until(lambda:m.meeting.index==1 or m.outcome,25)
        self.assertEqual(m.meeting.index,1,m.result())
        self.assertIsNotNone(m.meeting.forward)
        self.assertEqual(len(m.meeting.saved),3)
        self.assertFalse(m.planner.called)
        self.run_until(lambda:m.outcome,190)
        self.assertEqual(m.outcome,"OBSERVED")
        batch=[dict(jpeg=b,station=ROOM[i//3],pose=q,captured_at=a,sensor_time=t)
               for i,(_,q,b,_,a,t) in enumerate(m.samples)]
        self.assertIsNotNone(arrival(batch,m.result(),self.data))
        batch[0]["pose"]=[.59,.38,0.]
        self.assertIsNone(arrival(batch,m.result(),self.data))

    def test_sill_start_cannot_open_a_blocked_entrance(self):
        self.start_outside(.59)
        self.block=True
        self.run_until(lambda:self.m.outcome,45)
        self.assertEqual(self.m.outcome,"EXTERIOR_ONLY")
        self.assertIsNone(self.m.point_visit.portal)
        self.assertNotEqual(self.m.meeting.state,"OPEN")
        np.testing.assert_allclose(self.harness.xy,[.59,0.])

    def sill_scan(self,r,g):
        self.configure(r,g)
        r["map17"].update(occ=(np.argwhere(g.occupied)-MID).tolist(),weak=[],drops=[])

    def test_missing_jamb_at_sill_can_only_retreat_towards_exterior(self):
        self.start_outside(.59)
        m=self.m
        m.meeting.anchor=None
        m.reset_door_view()
        start=self.harness.xy.copy()
        for _ in range(90):
            self.step(configure=self.sill_scan)
            self.assertIsNone(m.point_visit.portal)
            vx,vy,w=self.harness.guard.last
            self.assertLessEqual(vx,0.)
            self.assertEqual((vy,w),(0.,0.))
            if self.harness.xy[0]<start[0]-.05:
                break
        self.assertLess(self.harness.xy[0],start[0]-.05,self.harness.row["seek57"])
        self.assertFalse(m.planner.called)
        for _ in range(40):
            self.step(configure=self.sill_scan)
            if m.meeting.withdrawals:break
        self.assertEqual(len(m.meeting.withdrawals),1,self.harness.row["seek57"])
        self.assertLessEqual(start[0]-self.harness.xy[0],.21)
        self.assertIsNone(m.point_visit.portal)
        self.assertFalse(m.meeting.scans)
        # Entering the normal exterior arrival radius mid-retreat must not
        # reset the measured origin or restart a 20 cm segment.
        for _ in range(130):
            self.step(configure=self.sill_scan)
            self.assertIsNone(m.point_visit.portal)
            if len(m.meeting.withdrawals)>=3 or m.outcome:break
        ends=[start]+[np.asarray(x["pose"][:2]) for x in m.meeting.withdrawals]
        self.assertGreaterEqual(len(ends),3)
        self.assertLessEqual(len(ends),4)
        self.assertTrue(np.all(np.linalg.norm(np.diff(ends,axis=0),axis=1)<=.21),ends)

    def test_no_reverse_without_support_at_unverified_sill(self):
        self.start_outside(.59)
        m=self.m
        m.meeting.anchor=None
        m.reset_door_view()
        def missing_rear(r,g):
            self.sill_scan(r,g)
            r["path"]["map47"].update(rear=[],rear_brake63=[])
            r["map17"]["floor"]=[v for v in r["map17"]["floor"] if v[0]>0]
            g.floor[:MID]=False
        for _ in range(100):
            self.step(configure=missing_rear)
            self.assertFalse(any(self.harness.guard.last))
            if m.outcome:break
        self.assertEqual(m.outcome,"DOOR_UNVERIFIED")
        self.assertIsNone(m.point_visit.portal)
        self.assertFalse(m.meeting.withdrawals)
        self.assertFalse(m.planner.called)

    def test_obstruction_after_moving_proof_closes_room_and_discards_burst(self):
        self.start_outside(-.82)
        self.run_until(lambda:self.m.meeting.index,100)
        self.assertLess(self.harness.xy[0],-.20)
        self.block=True
        self.step(configure=self.configure)
        self.assertIsNone(self.m.point_visit.portal)
        self.assertFalse(self.m.meeting.saved)
        self.assertFalse(any(self.harness.guard.last))

    def test_oblique_line_inside_photo_tolerance_is_corrected_and_checked_again(self):
        self.start_outside(-.08,.086,np.deg2rad(8.6))
        self.run_until(lambda:self.m.meeting.index or self.m.outcome,110)
        self.assertEqual(self.m.meeting.index,1,self.m.meeting.result())
        self.assertTrue(all(s.get("forward85") for s in self.m.meeting.scans.values()))
        # Starting 8.6 cm to the left calls for a small rightward yaw.
        for scan in self.m.meeting.scans.values():
            self.assertLess(abs(scan["forward85"]["offset_m"]),.04)

    def test_blocked_pivot_at_oblique_open_door_uses_existing_step_recovery(self):
        self.start_outside(-.08,.086,np.deg2rad(8.6))
        with patch.object(self.m.turn_recovery,"step",wraps=self.m.turn_recovery.step) as recover:
            for _ in range(40):
                self.step(obstacle=[.38,.23],configure=self.configure)
                if self.m.outcome or recover.called:break
            self.assertTrue(recover.called)
        self.assertIsNone(self.m.point_visit.portal)
        self.assertIsNone(self.m.outcome)
        self.assertLessEqual(self.harness.guard.last[0],0.)
        # Retraction places the body outside the old camera stop. Recheck
        # from there without returning to the point where the pivot failed.
        retreat=False
        for _ in range(120):
            self.step(obstacle=None if self.harness.xy[0]<-.27 else [.38,.23],configure=self.configure)
            if self.harness.guard.last[0]<0:
                retreat=True
            if self.m.meeting.index or self.m.outcome:break
        self.assertTrue(retreat)
        self.assertEqual(self.m.meeting.index,1)
        self.assertTrue(all(sample[1][0]<-.20 for sample in self.m.meeting.saved))

    def test_rejected_escape_rechecks_turn_when_obstruction_disappears(self):
        self.start_outside(-.08,.086,np.deg2rad(8.6))
        retreat=False
        for _ in range(125):
            self.step(obstacle=None if retreat else [.38,.23],configure=self.configure)
            if self.harness.guard.last[0]<0:
                retreat=True
            if self.m.meeting.index or self.m.outcome:break
        self.assertTrue(retreat)
        self.assertEqual(self.m.meeting.index,1)
        self.assertIsNone(self.m.turn_recovery.active)

    def test_motion_proof_cannot_mix_scans_on_either_side_of_an_obstruction(self):
        self.start_outside(-.82)
        room=self.m.meeting
        self.run_until(lambda:len(room.approach)==2,90)
        self.block=True
        self.step(configure=self.configure)
        self.assertFalse(room.approach)
        self.assertIsNone(self.m.point_visit.portal)
        self.block=False
        self.step(configure=self.configure)
        self.assertIsNone(self.m.point_visit.portal)

    def test_angled_rolling_route_steers_to_sill_before_exterior_radius(self):
        from as2_agent.inspection.semantic85 import StationRoute
        self.start_outside(-1.1,.25,-.19)
        grid=np.ones((168,168),float)
        def plan(p,q,**options):
            return StationRoute([p[:2],q[:2]],grid,np.array([-84,-84]),links={})
        self.m.planner.side_effect=plan
        self.run_until(lambda:self.m.meeting.index or self.m.outcome,125)
        np.testing.assert_allclose(self.m.planner.call_args_list[0].args[1],self.data["stations"]["MEETING-L"])
        self.assertTrue(self.m.meeting.rolling_entry)
        self.assertLess(self.harness.xy[0],-.20)
        self.assertLess(abs(self.harness.yaw),.19)

    def test_coarse_map_cannot_connect_room_but_fine_grid_join_can(self):
        from as2_agent.inspection.semantic85 import StationRoute
        self.start_outside(-.82)
        grid=np.ones((168,168),float)
        def plan(p,q,**options):
            if q[0]>.67:
                raise ValueError("已知地面上没有足够净空的路线")
            return StationRoute([p[:2],q[:2]],grid,np.array([-84,-84]),links={})
        self.m.planner.side_effect=plan
        self.run_until(lambda:self.m.meeting.index or self.m.outcome,100)
        self.assertTrue(self.m.meeting.rolling_entry)
        np.testing.assert_allclose(self.m.route[-1],self.data["stations"]["MEETING-L"][:2])

    def test_small_cross_track_error_does_not_turn_exit_into_a_stop(self):
        from as2_agent.inspection.meeting85 import DoorRoute
        path=DoorRoute([[0.,0.,0.],[1.17,0.,0.],[1.88,-.45,-.5]],None,exit_index=1)
        pose=np.array([.994,-.034,0.])
        point=self.m.point_visit
        point.bind(pose,pose,1,1,[1.88,-.45,-.5])
        self.assertTrue(point.guide(path,pose,pose))
        self.assertGreater(point.range_m,.4)
        self.assertAlmostEqual(point.target[1],0.)
        self.assertLessEqual(point.target[0],path[-1][0])

    def free_indoor_scan(self,row,world):
        self.harness.recovery_scan(row,world)
        row["map17"].update(occ=[],weak=[],drops=[])

    def indoor_pose(self,local,angle=0.,*,entered=None):
        """Use a verified visit but inject an indoor camera-to-goal offset in body axes."""
        from as2_agent.navigation.grid50 import rot
        m,h=self.m,self.harness
        self.leaf=False
        self.run_until(lambda:m.meeting.index==1,55)
        goal=np.array(self.data["stations"]["MEETING-L"])
        yaw=goal[2]-angle
        pose=np.r_[goal[:2]-rot(yaw)@local,yaw]
        point=m.point_visit
        point.bind(pose,np.r_[h.xy,h.yaw],point.epoch,point.stamp,goal,state_t=point.state_t)
        point.set_portal(self.ends)
        m.last_pose=pose.tolist()
        m.meeting.forward=dict(end=[1.17,0.,0.],envelope_m=.42)
        m.entry_m=entered
        return m,h

    def test_after_sill_passage_arcs_must_pick_up_the_indoor_bearing(self):
        from as2_agent.navigation.grid50 import Scene,N
        from as2_agent.navigation.nav50 import passage_curves
        # Frame 1213. A flank can make a straight probe look best even though
        # it would leave the camera goal almost abeam after 56 cm.
        occ=np.zeros((N,N),bool)
        occ[M-6,M+6]=True
        scene=Scene(occ,~occ)
        goal=np.array([.71,-.42])
        def curves():
            return passage_curves(scene,goal,[.12,0.],station=True)
        self.assertEqual(curves()[0][0],0.)
        scene.indoor_goal85=goal
        self.assertTrue(curves())
        self.assertTrue(all(k<0. for k,_ in curves()))
        # Changing the target side changes the desired bend.
        scene.indoor_goal85=goal*np.array([1.,-1.])
        mirrored=passage_curves(scene,scene.indoor_goal85,[.12,0.],station=True)
        self.assertTrue(mirrored)
        self.assertTrue(all(k>0. for k,_ in mirrored))

    def test_indoor_bend_can_begin_before_the_entire_pivot_fits(self):
        # Tail clear. A left rear corner permits the first turning interval
        # but not a continuous pivot all the way to the right-hand camera.
        m,h=self.indoor_pose([.46,-.32],.22)
        for _ in range(6):
            self.step(h.xy+[-.30,.30],configure=self.free_indoor_scan)
            if any(h.guard.last):
                break
        self.assertLess(h.guard.last[2],0.)
        self.assertEqual(list(h.guard.last[:2]),[0.,0.])
        diag=h.row["seek57"]
        self.assertEqual(diag["indoor_bend85"]["full"],"COLLISION")
        self.assertEqual(diag["indoor_bend85"]["step"],"CLEAR")
        self.assertLess(abs(diag["exit_turn85"]),.12)
        self.assertFalse(m.meeting.exit_aligned)
        self.assertIsNotNone(m.point_visit.portal)

    def test_indoor_no_route_replans_before_stopping_and_keeps_door_evidence(self):
        import json
        import tempfile
        from as2_agent.inspection.recovery_advice85 import RecoveryAdvice,StallReview
        m,h=self.indoor_pose([.46,-.32],.22)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            m.advice=RecoveryAdvice(folder,m.label,None)
            stall=m.advice.stall=StallReview(folder,m.label,can_defer=True)
            def tick(t):
                m.review_stall(dict(t_s=t,seek57=dict(room85="MEETING-L",advice_gate85="RETRY_PAUSE"),
                    path=dict(twist=[0.,0.,0.])),dict(valid=False),"ROUTE_NO_ROUTE")
            saved=len(m.meeting.saved)
            tick(0)
            tick(7)
            request=json.loads((folder/"stall_request.json").read_text())
            self.assertEqual(set(request["options"]),{"WAIT","REPLAN"})
            self.assertEqual(request["indoor_view"],"MEETING-L")
            (folder/"stall_reply.json").write_text(json.dumps(dict(id=request["id"],choice="REPLAN")))
            tick(8)
            self.assertEqual(stall.events[-1]["choice"],"REPLAN")
            self.assertIsNone(m.route)
            self.assertIsNotNone(m.point_visit.portal)
            self.assertEqual(len(m.meeting.saved),saved)
            self.assertEqual(m.meeting.station,"MEETING-L")
            self.assertFalse(m.outcome)
            tick(9)
            tick(16)
            self.assertEqual(stall.events[-1]["options"],["WAIT","STOP"])
            m.advice=None

    def test_indoor_bend_blocked_first_step_keeps_live_collision_veto(self):
        m,h=self.indoor_pose([.46,-.32],.22)
        # The left rear would hit this cell even on the short pivot.
        for _ in range(8):
            self.step(h.xy+[-.35,.25],configure=self.free_indoor_scan)
            diag=h.row["seek57"]
            if "indoor_bend85" in diag:
                break
        self.assertEqual(diag["indoor_bend85"]["step"],"COLLISION")
        self.assertNotIn("exit_turn85",diag)
        self.assertNotIn(h.row["nav50"].get("result"),("NARROW_STRAIGHT","NARROW_ARC"))
        np.testing.assert_allclose(m.motion_scene.indoor_goal85,[.46,-.32],atol=.01)

    def test_indoor_review_loses_replan_if_tail_is_back_in_door(self):
        import json
        import tempfile
        from as2_agent.inspection.recovery_advice85 import StallReview
        m,_=self.indoor_pose([.46,-.32],.22)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            stall=StallReview(folder,m.label,can_defer=True)
            m.advice=SimpleNamespace(stall=stall,pending=None,active=None)
            def tick(t):
                m.review_stall(dict(t_s=t,seek57=dict(room85="MEETING-L",advice_gate85="RETRY_PAUSE"),
                    path=dict(twist=[0.,0.,0.])),dict(valid=False),"ROUTE_NO_ROUTE")
            tick(0)
            tick(7)
            uid=stall.pending[0]
            self.assertIn("REPLAN",stall.pending[-1])
            (folder/"stall_reply.json").write_text(json.dumps(dict(id=uid,choice="REPLAN")))
            m.last_pose[0]-=.10
            tick(8)
            self.assertFalse(stall.used)
            tick(15)
            self.assertEqual(stall.pending[-1],["WAIT","STOP"])
            m.advice=None

    def finish_indoor_bend(self,offset):
        # Replay the relative camera goal from frame 1213 with a fixed rear
        # corner. Its cell changes as the body rotates. Keep both photo poses.
        for view in ("MEETING-L","MEETING-R"):
            self.data["stations"][view][0]=1.94
        self.m.meeting.entry_plan[-1,0]=1.94
        self.m.meeting.path[-2:,0]=1.94
        m,h=self.indoor_pose([.71,-.42],.22)
        obstacle=h.xy+[-.30,offset]
        for _ in range(360):
            self.step(obstacle,configure=h.recovery_scan)
            if m.outcome:
                break
        self.assertEqual((m.outcome,len(m.samples)),("OBSERVED",9),h.row["seek57"]["phase"])

    def test_short_pivot_does_not_renew_itself_until_start_overlap(self):
        self.finish_indoor_bend(.30)

    def test_rejected_indoor_pivot_yields_to_local_recovery(self):
        self.finish_indoor_bend(.25)

    def test_indoor_side_of_photo_point_does_not_chase_bearing(self):
        # Frame 1418. The camera is facing the seats, the goal is to the right.
        m,h=self.indoor_pose([-.057,-.341],np.deg2rad(2.1))
        shifted=False
        for _ in range(135):
            self.step(configure=self.free_indoor_scan)
            self.assertNotIn("exit_turn85",h.row["seek57"])
            if m.meeting.index==1:
                self.assertAlmostEqual(h.guard.last[2],0.)
            if h.guard.last[1]<0:
                shifted=True
            if m.outcome:break
        self.assertTrue(shifted)
        self.assertEqual((m.outcome,len(m.samples)),("OBSERVED",9))
        self.assertLessEqual(m.meeting.entries[1],.30)

    def test_indoor_turn_drift_uses_rear_before_bearing(self):
        # Frame 1803. Re-enter the area rather than turning 156 degrees to face its centre.
        m,h=self.indoor_pose([-.378,-.171],np.deg2rad(84.3),entered=.2999)
        for _ in range(30):
            plan=self.step(configure=self.free_indoor_scan)
            self.assertNotIn("exit_turn85",h.row["seek57"])
            if h.guard.last[0]<0:
                self.assertTrue(plan["proof57"]["trail58"])
                break
        self.assertLess(h.guard.last[0],0.,h.row["seek57"])
        self.assertIsNotNone(m.point_visit.portal)
        self.assertAlmostEqual(m.entry_m,.2999)

    def test_indoor_same_position_second_view_keeps_first_entry(self):
        m,h=self.indoor_pose([-.05,-.34],entered=.298)
        for _ in range(95):
            self.step(configure=self.free_indoor_scan)
            self.assertEqual(tuple(h.guard.last[:2]),(0.,0.))
            if m.meeting.index==2:
                self.assertEqual(m.entry_m,.298)
            if m.outcome:break
        self.assertEqual((m.outcome,len(m.samples)),("OBSERVED",9))
        from as2_agent.inspection.meeting85 import ROOM,arrival
        batch=[dict(jpeg=b,station=ROOM[i//3],pose=q,captured_at=a,sensor_time=stamp)
               for i,(_,q,b,_,a,stamp) in enumerate(m.samples)]
        self.assertIsNotNone(arrival(batch,m.result(),self.data))
        batch[-1]["pose"]=self.data["stations"]["MEETING-L"]
        self.assertIsNone(arrival(batch,m.result(),self.data))

    def test_indoor_forward_drift_rechecks_before_pictures(self):
        m,h=self.indoor_pose([.42,0.],entered=.29)
        advanced=False
        for _ in range(110):
            self.step(configure=self.free_indoor_scan)
            if h.guard.last[0]>0:
                advanced=True
                self.assertEqual(h.row["nav50"]["result"],"TURN_ADVANCE")
            if m.outcome:break
        self.assertTrue(advanced)
        self.assertEqual((m.outcome,len(m.samples)),("OBSERVED",9))

    def test_indoor_forward_adjustment_brakes_for_new_obstacle(self):
        from as2_agent.navigation.grid50 import rot
        m,h=self.indoor_pose([.42,0.],entered=.29)
        for _ in range(15):
            self.step(configure=self.free_indoor_scan)
            if h.guard.last[0]>0:break
        self.assertGreater(h.guard.last[0],0.)
        self.step(h.xy+rot(h.yaw)[:,0]*.43)
        self.assertFalse(any(h.guard.last))
        self.assertIsNone(m.turn_recovery.active)
        self.assertFalse(m.samples)

    def test_indoor_different_camera_position_needs_new_entry(self):
        m,h=self.indoor_pose([0.,0.],entered=.29)
        self.data["stations"]["MEETING-R"]=[1.95,0.,-.24]
        for _ in range(30):
            self.step(configure=self.free_indoor_scan)
            if m.meeting.index==2:break
        self.assertEqual(m.meeting.index,2)
        self.assertIsNone(m.entry_m)
        np.testing.assert_allclose(m.point_visit.goal_xy,[1.95,0.])
        self.assertFalse(m.samples)

    def missing_right_strip(self,row,world):
        self.free_indoor_scan(row,world)
        row["strips57"]["right"]["raw_ok58"]=False

    def test_indoor_unavailable_strip_does_not_retry_forever(self):
        m,h=self.indoor_pose([-.057,-.341],np.deg2rad(2.1))
        checks=[]
        for _ in range(30):
            self.step(configure=self.missing_right_strip)
            self.assertFalse(any(h.guard.last))
            detail=h.row["seek57"].get("turn_recovery85",{})
            if "failed_scans" in detail:
                checks.append(detail["failed_scans"])
            if m.outcome:break
        self.assertEqual(checks,[1,2,3])
        self.assertEqual(m.outcome,"BLOCKED")
        self.assertFalse(m.samples)

    def test_indoor_side_waits_for_fresh_strip_without_turning_away(self):
        m,h=self.indoor_pose([-.057,-.341],np.deg2rad(2.1))
        for _ in range(15):
            self.step(configure=self.missing_right_strip)
            if "turn_recovery85" in h.row["seek57"]:break
        self.assertEqual(h.row["seek57"]["turn_recovery85"]["checks"]["RIGHT"],"SIDE_SCAN")
        self.assertFalse(m.outcome)
        self.assertFalse(any(h.guard.last))
        for _ in range(20):
            self.step(configure=self.free_indoor_scan)
            self.assertAlmostEqual(h.guard.last[2],0.)
            if h.guard.last[1]<0:break
        self.assertLess(h.guard.last[1],0.)

    def test_sideways_indoor_goal_turns_once_tail_is_clear(self):
        from as2_agent.inspection.meeting85 import MeetingVisit
        m=self.m
        self.data["stations"]["MEETING-L"]=[1.88,-.45,-.45]
        self.data["stations"]["MEETING-R"]=[1.88,-.45,-.92]
        m.meeting=MeetingVisit(self.data,m.meeting.grid,m.meeting.lo,
                               [[0.,0.,0.],[.67,0.,0.],[1.18,0.,0.],
                                *[self.data["stations"][name] for name in ("MEETING-L","MEETING-R")]])
        m.meeting.anchor=dict(accepted=True,shift_m=[0.,0.])
        self.start_outside(-.82)
        turning=[]
        for _ in range(350):
            self.step(configure=self.configure)
            if "exit_turn85" in self.harness.row["seek57"]:
                diag=self.harness.row["seek57"]
                if not turning and diag.get("indoor_bend85",{}).get("step")=="ARC":
                    self.assertGreater(self.harness.guard.last[0],0.,diag["phase"])
                turning.append(self.harness.xy[0]-.67)
            if m.outcome:break
        self.assertTrue(turning)
        self.assertGreaterEqual(min(turning),.45)
        self.assertEqual((m.outcome,len(m.samples)),("OBSERVED",9))

    def test_moving_proof_never_opens_a_failed_join(self):
        self.start_outside(-.82)
        room=self.m.meeting
        # The first 50 cm beyond the sill are clear, but the indoor turn
        # now overlaps a mapped cell at the actual photo pose.
        room.grid[tuple(np.array([82,0])-room.lo)]=100
        self.run_until(lambda:self.harness.row["seek57"].get("entry_progress85",{}).get(
            "state")=="JOIN_BLOCKED",90)
        self.assertFalse(room.saved)
        self.assertEqual(room.index,0)
        self.assertIsNone(self.m.point_visit.portal)

    def test_closed_door_on_approach_is_not_an_invitation_to_recover(self):
        self.start_outside(-.82)
        self.closed=True
        self.run_until(lambda:self.m.outcome,135)
        self.assertEqual(self.m.meeting.state,"CLOSED")
        self.assertIsNone(self.m.point_visit.portal)
        self.assertFalse(self.m.meeting.rolling_entry)
        self.assertLess(self.harness.xy[0],.10)

    def test_exterior_sweep_at_13cm_turns_toward_room_without_creeping(self):
        from as2_agent.navigation.grid50 import rot
        from as2_agent.inspection.meeting85 import arrival
        # 78.5 cm outside, 6.1 cm off axis. Facing the stop would leave
        # the body oblique to the frame, with a live hit on the last step.
        start=np.array([-.115,.061,np.deg2rad(-26.65)])
        self.m.cart_fix.register.return_value=(start,"VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        self.m.cart_fix.correct.return_value=start
        h=self.harness
        hit=start[:2]+rot(start[2])@[.55,-.05]
        def scan(r,g):
            h.recovery_scan(r,g)
            ends=np.linspace(*self.ends,17)
            cells=(np.vstack((ends,hit))-start[:2])@rot(start[2]+h.yaw)
            g.occupied[tuple((np.rint(cells/.05).astype(int)+MID).T)]=True
            g.floor[:]=~g.occupied
        for _ in range(85):
            self.step(configure=scan)
            if self.m.outcome:break
        self.assertEqual(self.m.meeting.state,"CLOSED",self.harness.row["seek57"].get("phase"))
        self.assertIsNone(self.m.point_visit.portal)
        np.testing.assert_allclose(h.xy,[0.,0.])
        self.assertLess(abs(h.yaw+start[2]),np.deg2rad(5.1))
        batch=[dict(jpeg=b,station="MEETING-C",pose=q,captured_at=a,sensor_time=stamp)
               for _,q,b,_,a,stamp in self.m.samples]
        self.assertIsNotNone(arrival(batch,self.m.result(),self.data))
        for invalid in ([-.115,.14,0.],[.15,0.,0.],[-.22,0.,0.],[-.115,.061,-.30]):
            batch[-1]["pose"]=invalid
            self.assertIsNone(arrival(batch,self.m.result(),self.data))

    def test_far_meeting_intercept_still_allows_verified_detours(self):
        from unittest.mock import Mock
        m=self.m
        m.reset_door_view()
        m.meeting.reset()
        m.wall_map=Mock()
        m.wall_map.reconcile.side_effect=lambda live,*args:live
        m.advice=Mock(active=None,pending=None,directions={},feedback=[])
        start=np.array([-2.9,1.47,.95])
        m.cart_fix.register.return_value=(start,"VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        m.cart_fix.correct.return_value=start
        self.assertIsNotNone(m.meeting.run_in(m.door_view,start))
        m.route80.local.decide=Mock(side_effect=lambda *a,**kw:dict(
            mode="NO_ROUTE",cmd=[0.,0.,0.],attempt60=dict(phase="REAR_VETO")))
        for _ in range(18):
            self.step()
        self.assertIsNone(m.door_view.lock)
        self.assertTrue(m.advice.guide.called)
        self.assertIn("checks",self.harness.row["nav50"]["side63"])

    def indoor_block(self,x,configure=None):
        from unittest.mock import Mock
        self.leaf=False
        self.data["stations"]["MEETING-L"][0]=2.
        self.m.meeting.entry_plan[-1,0]=2.
        for _ in range(140):
            self.step(configure=configure or self.configure)
            if self.harness.xy[0]>=x:
                break
        self.assertGreaterEqual(self.harness.xy[0],x)
        self.assertEqual(self.m.meeting.index,1)
        self.assertIsNotNone(self.m.point_visit.portal)
        self.m.route80.local.decide=Mock(side_effect=lambda *a,**kw:dict(
            mode="NO_ROUTE",cmd=[0.,0.,0.],attempt60=dict(trigger="NO_ROUTE",phase="REAR_VETO")))

    def test_verified_crossing_releases_side_escape_only_after_tail_clears(self):
        self.indoor_block(1.40)
        m,h=self.m,self.harness
        obstacle=h.xy+[.40,.25]
        legs=set()
        for _ in range(41):
            plan=self.step(obstacle,configure=self.configure)
            if h.guard.last[1]:
                self.assertLess(h.guard.last[1],0.)
                self.assertEqual(plan["reach"],.12)
                legs.add(plan["proof57"]["leg_seq"])
        self.assertEqual(len(legs),1,h.row["seek57"])
        self.assertAlmostEqual(h.xy[1],-.08,delta=.012)
        self.assertEqual(m.meeting.station,"MEETING-L")
        np.testing.assert_allclose(m.point_visit.goal_xy,[2.,0.])

    def test_no_generic_side_escape_with_tail_in_door(self):
        self.indoor_block(.93)
        h=self.harness
        for _ in range(10):
            self.step([1.35,.25],configure=self.configure)
            self.assertFalse(any(h.guard.last))
            self.assertIsNone(self.m.route80.side.anchor)
        self.assertEqual(h.row["seek57"]["phase"],"ROUTE_NO_ROUTE")
        self.assertEqual(h.row["seek57"]["local_recovery85"]["side"],"DOOR_CROSSING")

    def test_indoor_probes_respect_shifted_door_across_frames(self):
        from as2_agent.inspection.recovery_advice85 import _check
        from as2_agent.navigation.side63 import side_strip
        from as2_agent.navigation.grid50 import Scene,N,rot
        room,door=self.m.meeting,self.m.door_view
        room.index,room.state,room.anchor=1,"OPEN",dict(accepted=True)
        self.assertTrue(door.restore(dict(along_m=0.,depth_m=-.12,width_m=.8,frames=3)))
        scene=Scene(np.zeros((N,N),bool),np.ones((N,N),bool),.31,R=rot(np.pi/2-.31))
        # The atlas alone would already allow the tail to turn here.
        pose=np.r_[door.mid-door.out*.53,np.pi/2]
        self.assertFalse(room.recovery_space(door,pose,scene))
        pose[:2]-=.10*door.out
        self.assertTrue(room.recovery_space(door,pose,scene))
        row=dict(path=dict(scan_ns=18),strips57=dict(
            left=dict(raw_ok58=True,stamp58=18,sign=1,points=32)))
        self.assertEqual(side_strip(row,scene,1,[0.,.05,0.])[1],"DOOR_PLANE")
        self.assertIsNone(_check(scene,pose,pose[:2]+door.out*.10))
        self.assertIsNotNone(_check(scene,pose,pose[:2]-door.out*.10))

    def test_verified_crossing_still_rejects_missing_side_ground(self):
        h=self.harness
        def missing(row,g):
            self.configure(row,g)
            g.floor[:,:MID-4]=False
            row["map17"]["floor"]=[c for c in row["map17"]["floor"] if c[1]>=-4]
            row["path"]["map47"]["side63"]=[]
        # The approach must not have already provided recent right-hand floor.
        self.indoor_block(1.40,missing)
        for _ in range(10):
            self.step([1.8,.25],configure=missing)
            self.assertFalse(any(h.guard.last))
        self.assertIn(h.row["nav50"].get("side63",{}).get("checks",{}).get("right"),
                      ("SIDE_GROUND","SIDE_SWEEP"))

    def test_door_plan_previews_indoor_destination_before_unlocking(self):
        from as2_agent.inspection.meeting85 import MeetingVisit
        # The earlier survey photo and the normal crossing do not coincide.
        m=self.m
        self.data["stations"]["MEETING-C"]=[-.28,.05,0.]
        m.goal_pose=self.data["stations"]["MEETING-C"]
        m.reset_door_view()
        room=m.meeting=MeetingVisit(self.data,m.meeting.grid,m.meeting.lo,
                                   [m.goal_pose,*m.meeting.path[1:]])
        start=np.array([-1.,0.,0.])
        m.cart_fix.register.return_value=(start,"VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        m.cart_fix.correct.return_value=start
        for _ in range(25):
            self.step(configure=self.configure)
            nav=self.harness.row["nav50"]
            if nav.get("station_route85"):break
        self.assertIsNone(room.anchor)
        self.assertIsNone(m.point_visit.portal)
        np.testing.assert_allclose(m.point_visit.goal_xy,[0.,0.],atol=.001)
        self.assertAlmostEqual(nav["station_route85"][-1][0],1.,places=2)
        preview=nav["pending_entry85"]
        np.testing.assert_allclose(preview[0],nav["station_route85"][-1],atol=.001)
        np.testing.assert_allclose(preview[1],[1.67,0.],atol=.001)
        np.testing.assert_allclose(preview[-1],[2.64,0.],atol=.001)
        with self.assertRaises(ValueError):
            room.route(start,self.data["stations"]["MEETING-L"],None)

    def aperture(self,side=.25):
        from tests65 import scene
        from path6 import N
        s=scene([(.65,side,.75,1.1),(.65,-1.1,.75,-side)])
        s.occupied63=np.zeros((N,N),bool)
        pts=np.rint(self.door_returns(self.ends)/.05).astype(int)+MID
        s.occupied63[tuple(pts.T)]=True
        s.warning63=np.zeros_like(s.occupied63)
        s.observed63=~s.occupied63
        return s

    def confirm_aperture(self,s):
        room=self.m.meeting
        for stamp in (1,2,3):
            room.sample(self.m.door_view,s,np.zeros(3),stamp,
                        evidence=dict(registered=True,scan_ns=stamp),project=lambda:s)
        return room.advance([(1,),(2,),(3,)],1.)

    def test_bottleneck_controls_all_three_frames_and_narrow_proof(self):
        from as2_agent.navigation.nav50 import Local
        from as2_agent.navigation.tune63 import narrow_proof
        room=self.m.meeting
        live=self.aperture(.35)
        pose=np.zeros(3)
        for stamp in (1,2,3):
            scene=self.aperture(.35)
            if stamp<3:
                # A rolling square centred 22.2 cm to the right leaves
                # 39.4 cm centred width, despite a 65 cm measured throat.
                scene.hits=np.vstack((scene.hits,[.47,-.222]))
            room.sample(self.m.door_view,live,pose,stamp,project=lambda:scene,
                        evidence=dict(registered=True,scan_ns=stamp))
        goal=room.advance([(1,),(2,),(3,)],1.)
        self.assertIsNotNone(goal)
        self.assertAlmostEqual(room.scans[1]["entry85"]["opening_m"],.65)
        self.assertAlmostEqual(room.scans[1]["path_width_m"],.394,places=3)
        self.assertEqual(room.scans[3]["forward85"]["envelope_m"],.42)
        self.assertEqual(room.forward["envelope_m"],.38)
        self.assertEqual(room.forward["opening_m"],room.scans[1]["path_width_m"])
        scene=room.route(pose,goal,None).local_scene(live,pose)
        nav=Local(front=-.36,point_goal=True).decide(scene,pose,1.,goal[:2],
                                     np.zeros(2),np.empty((0,2)),np.zeros(3))
        self.assertTrue(narrow_proof(nav,nav["cmd"],tracking=True),nav.get("mode"))

    def test_bottleneck_requires_ground_and_clear_body(self):
        room=self.m.meeting
        for stamp,kind in enumerate(("occupied","warning","floor","unassociated"),1):
            live=self.aperture(.35)
            scene=self.aperture(.35)
            scene.hits=np.vstack((scene.hits,[.47,-(.21 if kind=="occupied" else .222)]))
            if kind=="warning":
                live.warning63[MID+11,MID]=True
            if kind=="floor":
                scene.known[:]=False
                scene.refresh70()
                scene.hits=np.vstack((scene.hits,[.47,-.222]))
            measurement=(dict(status="NO_OPENING",opening_m=None,envelope_m=.42)
                         if kind=="unassociated" else None)
            scan=room.sample(self.m.door_view,live,np.zeros(3),stamp,project=lambda:scene,
                             measurement=measurement,evidence=dict(registered=True,scan_ns=stamp))
            self.assertNotIn("forward85",scan,kind)

    def test_recent_clear_gets_one_new_burst_after_two_adjustments(self):
        room=self.m.meeting
        live=self.aperture(.35)
        pose=np.zeros(3)
        room.realign=True
        room.retries=[dict(stamp_ns=i,choices={"TURN":.05}) for i in (1,2)]
        def burst(start):
            for stamp in range(start,start+3):
                scene=self.aperture(.35)
                if stamp!=start+2:
                    scene.hits=np.vstack((scene.hits,[.47,-.16]))
                room.sample(self.m.door_view,live,pose,stamp,project=lambda:scene,
                            evidence=dict(registered=True,scan_ns=stamp))
            self.assertIsNone(room.advance([(start,),(start+1,),(start+2,)],1.))
            self.assertEqual(room.state,"BLOCKED")
            return room.retry_entry(self.m.door_view,live,pose,lambda:live)
        self.assertTrue(burst(3))
        self.assertFalse(room.scans or room.adjustments or room.saved)
        self.assertIsNone(room.aim_yaw)
        self.assertEqual(room.retries[-1]["reason"],"RECHECK_CLEAR")
        self.assertFalse(burst(6))

    def test_recheck_stays_stopped_until_three_new_clear_scans(self):
        room=self.m.meeting
        room.realign=True
        room.retries=[dict(stamp_ns=i,choices={"TURN":.05}) for i in (1,2)]
        original=self.m.door_projector
        def project(*args):
            make=original(*args)
            def with_history():
                s=make()
                if not room.rechecking and len(room.scans)<2:
                    rolling,fixed,angle=s.atlas85
                    s.atlas85=(np.vstack((rolling,[.46,0.])),fixed,angle)
                return s
            return with_history
        with patch.object(self.m,"door_projector",side_effect=project):
            self.run_until(lambda:room.rechecking or self.m.outcome,35)
            self.assertTrue(room.rechecking)
            last=room.retries[-1]["stamp_ns"]
            self.assertEqual(room.retries[-1]["checks"],["COLLISION","COLLISION","CLEAR"])
            for _ in range(25):
                self.assertIsNone(self.m.point_visit.portal)
                self.step(configure=self.configure)
                self.assertFalse(any(self.harness.guard.last))
                if room.index:
                    break
        self.assertEqual(room.index,1)
        self.assertEqual(len(room.saved),3)
        self.assertTrue(all(stamp>last for stamp in room.scans))
        self.assertIsNotNone(self.m.point_visit.portal)

    def test_door_overlap_recheck_reaches_motion_proof_and_expires(self):
        from as2_agent.inspection.meeting85 import DoorRoute
        from unittest.mock import Mock
        m=self.m
        m.wall_map=Mock()
        m.wall_map.reconcile.side_effect=lambda live,*args:live
        m.route80.local.vmax=.12
        project=DoorRoute.local_scene
        def projected(route,scene,pose):
            s=project(route,scene,pose)
            if .80<pose[0]<.92:
                # Rounded cell in the lattice mask. The native 2 cm wall
                # and rolling returns are clear at the actual body pose.
                s.occ[M-6,M+4]=True
                s.refresh70()
                s.atlas85=(scene.hits,np.array([[-.30,.20]]),0.)
                s.native85=(np.empty((0,2)),np.array([[-.30,.24]]),.02)
            return s
        self.run_until(lambda:self.harness.xy[0]>.80,140)
        m.route80.local.cancel()
        with patch.object(DoorRoute,"local_scene",projected), \
                patch("as2_agent.navigation.nav50.passage_curves",return_value=[]), \
                patch("as2_agent.navigation.nav50.direct_clear",return_value=False):
            packet=self.step(configure=self.configure)
        self.assertEqual(self.harness.row["nav50"].get("result"),"DOOR_FORWARD")
        self.assertTrue(packet["valid"],packet.get("why"))
        self.assertEqual(packet["action57"],"APPROACH")
        self.assertLessEqual(packet["cmd"][0],.12)
        self.run_until(lambda:self.harness.xy[0]>1.14,70)
        self.assertFalse(getattr(m.motion_scene,"door_probe85",False))

    def test_real_pose_probe_only_in_verified_crossing(self):
        from as2_agent.navigation.nav50 import Local
        from tests65 import scene
        room=self.m.meeting
        live=self.aperture(.35)
        self.assertIsNotNone(self.confirm_aperture(live))
        pose=np.array([.86,0.,0.])
        check=dict(state="PARTIAL_FRAME",through_cells=30,through_span_m=.40,panel=False)
        self.assertTrue(room.can_probe(self.m.door_view,pose,check))
        self.assertFalse(room.can_probe(self.m.door_view,pose,dict(check,panel=True)))
        self.assertFalse(room.can_probe(self.m.door_view,pose+[.4,0.,0.],check))
        def trial(kind):
            # A coarse start hit at the rear corner. Query the original
            # 2 cm atlas squares and the rolling/live layers independently.
            s=scene([])
            s.occ[M-6,M+4]=True
            s.refresh70()
            empty=np.empty((0,2))
            s.atlas85=(empty,np.array([[-.30,.20]]),0.)
            s.native85=(empty,np.array([[-.30,.24]]),.02)
            s.door_probe85=kind!="ordinary"
            s.live60=True
            s.live_grid62=dict(occ=[],weak=[],drops=[])
            s.occupied63=np.zeros_like(live.occupied63)
            s.warning63=np.zeros_like(s.occupied63)
            if kind=="unverified":s.native85=None
            if kind=="wall":s.native85=(empty,np.array([[.52,0.]]),.02)
            if kind=="live":s.occupied63[MID+12,MID]=True
            if kind=="warning":s.warning63[MID+12,MID]=True
            if kind=="floor":s.unknown=np.array([[.50,0.]])
            if kind=="rolling":s.atlas85=(np.array([[.54,0.]]),s.atlas85[1],0.)
            return Local(front=-.36,point_goal=True).decide(s,pose,1.,np.array([1.08,-.34]),
                                            np.zeros(2),np.empty((0,2)),np.zeros(3))
        nav=trial("clear")
        self.assertEqual(nav["mode"],"DRIVE",nav.get("result"))
        self.assertEqual(nav.get("result"),"DOOR_FORWARD")
        self.assertGreater(nav["cmd"][0],0.)
        self.assertLessEqual(nav["cmd"][0],.12)
        self.assertEqual(nav["cmd"][1:],[0.,0.])
        for kind in ("ordinary","unverified","wall","live","warning","floor","rolling"):
            self.assertNotEqual(trial(kind).get("result"),"DOOR_FORWARD",kind)

    def test_registered_jamb_reuses_anchor_but_still_checks_current_trajectory(self):
        # Three distinct returns at the right lip, only one within 6.5 cm
        # of the surveyed plane. Both lips have local contour support.
        m=self.m
        live=self.aperture(.40)
        live.occupied63[:]=False
        live.observed63[:]=True
        pending=[[x,8,1] for x in (11,12,13,14)]+[[x,-8,1] for x in (10,11,13)]
        def scan(i):
            return m.meeting.sample(m.door_view,live,np.zeros(3),i,project=lambda:live,
                     evidence=dict(registered=True,scan_ns=i,evidence19=dict(pending=pending)))
        a=scan(1)
        self.assertFalse(a["jambs_verified"])
        self.assertIn("forward85",a)
        self.assertEqual(a["frame_source"],"ANCHOR")
        live.warning63[MID+12,MID]=True
        self.assertNotIn("forward85",scan(2))
        live.warning63[:]=False
        m.meeting.anchor=None
        self.assertNotIn("forward85",scan(3))

    def test_missing_jamb_does_not_hide_sweep_or_authorize_blind_entry(self):
        m=self.m
        live=self.aperture(.40)
        live.occupied63[:]=False
        for i in (1,2):
            if i==2:
                live.occ[M+10,M+3]=True
                live.refresh70()
            result=m.meeting.sample(m.door_view,live,np.zeros(3),i,project=lambda:live,
                                    evidence=dict(registered=True,scan_ns=i))
            self.assertNotIn("forward85",result)
            self.assertEqual(result.get("forward_check"),"CLEAR" if i==1 else "COLLISION")

    def test_blocked_history_reselects_measured_right_gap_after_realign(self):
        from tests65 import scene
        m=self.m
        live=self.aperture(.40)
        # An old extension on the left, while the actual scan is clear.
        live.occ=scene([(.60,.15,.75,1.),(.60,-1.,.75,-.30)]).occ
        live.refresh70()
        room=m.meeting
        room.realign=True
        self.assertIsNone(self.confirm_aperture(live))
        scan=room.scans[3]
        self.assertAlmostEqual(scan["entry85"]["center_xy_m"][1],-.075,places=3)
        self.assertTrue(room.retry_entry(m.door_view,live,np.zeros(3),lambda:live))
        self.assertIn("RIGHT",room.adjustments)
        self.assertNotIn("LEFT",room.adjustments)
        self.assertIsNone(m.point_visit.portal)
        self.assertFalse(room.scans)
        self.assertIsNone(room.forward)
        room.reset()
        self.assertFalse(room.adjustments)

    def test_strip_hits_on_old_bearing_do_not_veto_another_swept_line(self):
        # A right jamb return is in the 52 cm centre strip but outside
        # the swept 38 cm body. The old outline protrudes another 5 cm.
        live=self.aperture(.40)
        live.occ[M+13,M-4]=True
        live.refresh70()
        live.occupied63[MID+13,MID-5]=True
        pose=np.zeros(3)
        room=self.m.meeting
        door=self.m.door_view
        room.realign=True
        room.retries=[dict(state="BLOCKED")]
        measurement=dict(status="NARROW",envelope_m=.38,opening_m=.426,center_xy_m=[.66,.048])
        for stamp in range(1,4):
            scan=room.sample(door,live,pose,stamp,evidence=dict(registered=True,scan_ns=stamp),
                             project=lambda:live,measurement=measurement)
            self.assertGreater(scan["strip_hits"],0)
            self.assertEqual(scan["forward_check"],"COLLISION")
        self.assertIsNone(room.advance([(1,),(2,),(3,)],0.))
        self.assertTrue(room.retry_entry(door,live,pose,lambda:live))
        self.assertAlmostEqual(np.degrees(room.aim_yaw),4.16,delta=.1)
        self.assertFalse(room.scans)
        self.assertIsNone(room.forward)
        self.assertIsNone(self.m.point_visit.portal)
        self.assertTrue(live.occ[M+13,M-4])
        # A confirmed obstruction vetoes the next line too, even if
        # it has not yet been copied into rolling history.
        live.occupied63[MID+13,MID]=True
        for stamp in range(4,7):
            scan=room.sample(door,live,pose,stamp,evidence=dict(registered=True,scan_ns=stamp),
                             project=lambda:live,measurement=measurement)
            self.assertEqual(scan["forward_check"],"LIVE_OCCUPANCY")
        self.assertIsNone(room.advance([(4,),(5,),(6,)],0.))
        self.assertEqual(room.index,0)

    def test_retry_pivot_does_not_stop_two_degrees_short_of_swept_heading(self):
        # At +2.2 degrees the recorded outline still collides. The tested
        # bearing is +4.18 degrees. Do not spend the last burst too early.
        self.start_outside(0.,yaw=np.radians(2.2))
        room=self.m.meeting
        room.realign=True
        room.aim_yaw=np.radians(4.18)
        room.retries=[dict(turn_deg=4.18)]
        self.run_until(lambda:any(self.harness.guard.last) or self.m.phase=="STATION_SETTLE" or self.m.samples,30)
        self.assertEqual(self.m.phase,"STATION_FACE")
        self.assertGreater(self.harness.guard.last[2],0.)
        self.assertFalse(self.m.samples)
        self.assertIsNone(self.m.point_visit.portal)
        self.run_until(lambda:self.m.samples,25)
        self.assertAlmostEqual(np.degrees(self.harness.yaw),4.18,delta=1.)
        self.run_until(lambda:room.index or self.m.outcome,45)
        self.assertEqual(room.index,1)
        self.assertEqual(len(room.saved),3)

    def test_doorway_transient_obstruction_is_reobserved_before_exiting(self):
        self.block=True
        self.run_until(lambda:len(self.m.samples)==2,25)
        self.step(configure=self.configure)
        for _ in range(4):
            self.step(configure=self.configure)
        self.assertIsNone(self.m.outcome)
        self.assertIsNone(self.m.point_visit.portal)
        self.block=False
        self.run_until(lambda:self.m.meeting.index or self.m.outcome,45)
        self.assertEqual(self.m.meeting.index,1)
        self.assertEqual(len(self.m.meeting.saved),3)

    def test_exterior_only_is_not_a_completed_indoor_inspection(self):
        self.block=True
        self.run_until(lambda:self.m.outcome,40)
        self.assertEqual(self.m.outcome,"EXTERIOR_ONLY")
        self.assertIsNone(self.m.point_visit.portal)
        self.assertEqual(len(self.m.samples),3)
        self.assertTrue(self.m.meeting.result()["retries"])

    def test_arrival_marker_does_not_disable_moving_verification(self):
        self.start_outside(-.4)
        self.run_until(lambda:self.harness.guard.last[0]>.04,60)
        self.m.entry_m=.14
        self.step(configure=self.configure)
        self.assertEqual(self.harness.row["seek57"].get("entry_progress85",{}).get("count"),1)

    def test_small_offset_centres_door_step_in_measured_gap(self):
        from tests65 import scene
        live=self.aperture(.40)
        # The 5 cm boundary squares leave a 45 cm gap centred 5 cm right.
        live.occ=scene([(.60,.20,1.,1.),(.60,-1.,1.,-.30)]).occ
        live.refresh70()
        room=self.m.meeting
        room.realign=True
        self.assertIsNone(self.confirm_aperture(live))
        self.assertTrue(room.retry_entry(self.m.door_view,live,np.zeros(3),lambda:live))
        self.assertIn("RIGHT",room.adjustments)
        self.assertNotIn("LEFT",room.adjustments)
        self.assertAlmostEqual(room.retries[-1]["side_distances_m"]["RIGHT"],.05)
        self.assertIsNone(self.m.point_visit.portal)

    def test_door_remainder_never_rounds_up_or_changes_sides(self):
        from tests65 import scene
        live=self.aperture(.40)
        live.occ=scene([(.60,.20,1.,1.),(.60,-1.,1.,-.30)]).occ
        live.refresh70()
        room=self.m.meeting
        for mode,length in (("RIGHT",.039),("LEFT",.055),("RIGHT",.055)):
            rest=dict(mode=mode,remaining_m=length)
            _,distances=room._alternatives(self.m.door_view,np.zeros(3),live,np.array([.7,-.05]),
                                            .42,live,resume=rest)
            self.assertTrue(set(distances)<={mode})
            self.assertTrue(all(d<=length for d in distances.values()))
        self.assertEqual(distances,{"RIGHT":.05})

    def test_interrupted_entry_cannot_reuse_a_binding_or_replenish_distance(self):
        self.start_door_side(.07)
        m,h=self.m,self.harness
        side=m.route80.side
        binding,origin,sign,_,_=side.anchor
        h.xy[:]=[.036,-.015]
        self.step([.40,.30],configure=self.configure)
        self.assertLess(sign,0)
        pose=origin+np.array([.053,-.023,0.])
        self.assertAlmostEqual(side.entry_remainder(binding,pose)["remaining_m"],.047)
        self.assertIsNone(side.entry_remainder((binding[0],None,binding[2]+1),pose))
        for delta in ([.04,0.,0.],[.04,.02,0.],[.04,-.05,0.],[.04,-.02,.12]):
            self.assertIsNone(side.entry_remainder(binding,origin+delta))

    def test_offset_prefers_room_for_stopping_error_over_exact_gap_centre(self):
        live=self.aperture(.40)
        # The measured centre suggests 4 cm. Another 5 mm of travel would
        # hit the left outline further along the crossing. Mirror both sides.
        for sign,mode in ((1,"LEFT"),(-1,"RIGHT")):
            live.hits=np.array([[.65,sign*.278],[.65,-sign*.23]])
            centre=np.array([.67,sign*.04])
            headings,lengths=self.m.meeting._alternatives(
                self.m.door_view,np.zeros(3),live,centre,.42,live)
            self.assertAlmostEqual(lengths[mode],.03)
            self.assertAlmostEqual(headings[mode],0.)

    def alignment_after_pivot(self):
        # A right step freed the pivot. A new stopped burst found a clear
        # crossing 4 cm left, still within 20 cm of the first step's origin.
        self.leaf=False
        m,h=self.m,self.harness
        self.run_until(lambda:m.entry_m is not None,30)
        m.turn_recovery.used.add("SIDESTEP")
        binding=(h.row["task"],None,h.row["path"]["map47"]["epoch"])
        m.route80.side.used=(binding,h.xy+np.array([.106,.015]))
        room=m.meeting
        room.realign=True
        room.retries=[dict(state="BLOCKED",side_distances_m={"LEFT":.04})]
        room.adjustments={"LEFT":0.}
        room.side_distances={"LEFT":.04}

    def left_scan(self,row,g):
        from as2_agent.navigation.recovery57 import observe
        self.configure(row,g)
        strip=np.array([[.30,.32,-.40],[-.55,0.,-.40]])
        row["strips57"]=observe(g,strip,defer_rear=True,sides=True)
        cells=row["path"]["map47"]["side63"]
        row["path"]["map47"]["side63"]=[[x,-y] for x,y in cells]

    def test_door_alignment_after_pivot_keeps_full_probe_and_reobserves(self):
        self.alignment_after_pivot()
        m,h=self.m,self.harness
        legs=set()
        for _ in range(48):
            p=self.step([.40,-.30],configure=self.left_scan)
            if h.guard.last[1]:
                self.assertGreater(h.guard.last[1],0)
                self.assertEqual(p["reach"],.12)
                self.assertIsNone(m.point_visit.portal)
                legs.add(p["proof57"]["leg_seq"])
            if m.meeting.index or m.outcome:
                break
        detail=m.meeting.retries[0]["adjustment"]
        self.assertEqual(len(legs),1,detail)
        self.assertEqual(detail["side63"]["result"],"REACHED")
        self.assertAlmostEqual(h.xy[1],.04,delta=.006)
        self.assertEqual(m.meeting.index,1)
        self.assertEqual(len(m.meeting.saved),3)

    def test_door_alignment_after_pivot_still_requires_fresh_side_clearance(self):
        self.alignment_after_pivot()
        def blocked(row,g):
            self.left_scan(row,g)
            row["strips57"]["left"].update(sweep_hits=1,raw_ok58=False)
        self.step([.40,-.30],configure=blocked)
        self.assertFalse(any(self.harness.guard.last))
        self.assertIsNone(self.m.point_visit.portal)
        detail=self.m.meeting.retries[0]["adjustment"]
        self.assertEqual(detail["checks"]["LEFT"],"SIDE_SCAN")

    def start_door_side(self,distance=.08):
        self.leaf=False
        room=self.m.meeting
        room.realign=True
        room.retries=[dict(state="BLOCKED",side_distances_m={"RIGHT":distance})]
        room.adjustments={"RIGHT":0.}
        room.side_distances={"RIGHT":distance}
        for i in range(30):
            p=self.step([.40,.30],configure=self.configure)
            if self.harness.guard.last[1]<0:
                return p["proof57"]["leg_seq"]
        self.fail(self.harness.row["seek57"])

    def side_hit(self,row,g):
        self.configure(row,g)
        row["strips57"]["right"].update(sweep_hits=1,raw_ok58=False)

    def test_cancelled_door_alignment_cannot_restart_from_same_place(self):
        self.start_door_side(.04)
        self.assertIn("DOOR_SIDESTEP",self.m.turn_recovery.used)
        self.m.invalidate()
        self.m.turn_recovery.reset()
        self.step([.40,.30],configure=self.configure)
        self.assertIsNone(self.m.route80.side.anchor)
        self.assertFalse(any(self.harness.guard.last))
        self.assertFalse(self.m.meeting.adjustments)
        detail=self.m.meeting.retries[0]["adjustment"]
        self.assertEqual(detail["checks"]["RIGHT"],"ALREADY_TRIED")

    def test_deviation_replans_only_the_measured_remainder_after_three_new_scans(self):
        leg=self.start_door_side(.07)
        m,h=self.m,self.harness
        room=m.meeting
        room.retries.insert(0,dict(state="BLOCKED"))
        h.xy[:]=[.036,-.015]
        self.step([.40,.30],configure=self.configure)
        self.assertEqual(room.retries[-1]["adjustment"]["side63"]["result"],"DEVIATION")
        self.assertFalse(any(h.guard.last))
        # Coast while braking. The new preview must account for this too.
        h.xy[:]=[.053,-.023]
        with patch.object(room,"sample",side_effect=self.blocked_burst), \
                patch.object(room,"_alternatives",return_value=({"RIGHT":0.},{"RIGHT":.04})):
            for _ in range(35):
                self.step([.40,.30],configure=self.configure)
                if room.adjustments or m.outcome:break
                self.assertFalse(any(h.guard.last[:2]))
        self.assertEqual(len(room.retries),3,room.retries)
        self.assertEqual(room.retries[-1]["resume_seq"],leg)
        self.assertAlmostEqual(room.retries[-1]["remaining_m"],.047,delta=.001)
        self.assertEqual(room.side_distances,{"RIGHT":.04})
        for _ in range(30):
            p=self.step([.40,.30],configure=self.configure)
            if h.guard.last[1]:
                self.assertNotEqual(leg,p["proof57"]["leg_seq"])
                self.assertIsNone(m.point_visit.portal)
                self.assertEqual(p["reach"],.12)
            if m.meeting.index or m.outcome:break
        self.assertEqual(room.index,1,room.retries)
        self.assertAlmostEqual(-h.xy[1],.063,delta=.007)

    def blocked_burst(self,door,live,pose,stamp,**kw):
        room=self.m.meeting
        scan=dict(state="BLOCKED",frame_source="LIVE",through_cells=20,through_span_m=.45,
                  forward_check="COLLISION",stamp_ns=stamp,strip_hits=0,panel=False,
                  entry85=dict(center_xy_m=[.67,0.],envelope_m=.42))
        room.scans[stamp]=scan
        return scan

    def test_interrupted_door_step_brakes_resumes_original_leg_and_reobserves(self):
        leg=self.start_door_side(.05)
        h=self.harness
        for _ in range(8):
            if h.xy[1]<=-.018:
                break
            self.step([.40,.30],configure=self.configure)
            self.assertLess(h.guard.last[1],0)
        self.assertLessEqual(h.xy[1],-.018)
        p=self.step([.40,.30],configure=self.side_hit)
        self.assertFalse(p["valid"])
        self.assertFalse(any(h.guard.last))
        self.assertIsNone(self.m.point_visit.portal)
        self.assertEqual(self.m.turn_recovery.active,"RIGHT")
        self.assertNotIn("SIDESTEP",self.m.turn_recovery.used)
        p=self.step([.40,.30],configure=self.configure)
        self.assertFalse(p["valid"])
        resumed=False
        for i in range(48):
            p=self.step([.40,.30],configure=self.configure)
            if p.get("valid") and p.get("action57")=="SIDESTEP":
                self.assertEqual(p["proof57"]["leg_seq"],leg)
                self.assertEqual(p["reach"],.12)
                self.assertIsNone(self.m.point_visit.portal)
                resumed=True
            if self.m.meeting.index or self.m.outcome:
                break
        self.assertTrue(resumed)
        self.assertEqual(self.m.meeting.index,1)
        self.assertEqual(len(self.m.meeting.saved),3)
        self.assertAlmostEqual(-h.xy[1],.05,delta=.006)
        detail=self.m.meeting.retries[0]["adjustment"]
        self.assertEqual(detail["side63"]["result"],"REACHED")
        self.assertEqual(detail["side63"]["interruptions"],1)

    def test_persistent_veto_never_restarts_or_counts_as_reached(self):
        self.start_door_side()
        h=self.harness
        for i in range(32):
            p=self.step([.40,.30],configure=self.side_hit)
            self.assertFalse(p["valid"])
            self.assertFalse(any(h.guard.last))
            self.assertIsNone(self.m.point_visit.portal)
            if not self.m.meeting.adjustments:
                break
        self.assertGreater(i,0)
        self.assertIsNone(self.m.turn_recovery.active)
        self.assertFalse(self.m.meeting.adjustments)
        self.assertLess(-h.xy[1],.015)
        result=self.m.meeting.retries[0]["adjustment"]["side63"]
        self.assertEqual(result["result"],"TIMEOUT")
        self.assertEqual(result["reason"],"SIDE_SCAN")

    def test_repeated_scan_cannot_resume_paused_door_step(self):
        leg=self.start_door_side()
        self.step([.40,.30],configure=self.side_hit)
        self.step([.40,.30],configure=self.configure)
        stamp=self.harness.row["path"]["scan_ns"]
        def repeated(row,g):
            self.configure(row,g)
            row["path"]["scan_ns"]=stamp
            row["strips57"]["right"]["stamp58"]=stamp
        for configure in (repeated,self.configure):
            p=self.step([.40,.30],configure=configure)
            self.assertFalse(p["valid"])
            self.assertFalse(any(self.harness.guard.last))
            self.assertIsNone(self.m.point_visit.portal)
        p=self.step([.40,.30],configure=self.configure)
        self.assertEqual(p["proof57"]["leg_seq"],leg)

    def test_door_step_aborts_when_drifting_during_braking(self):
        self.start_door_side()
        self.step([.40,.30],configure=self.side_hit)
        self.harness.xy[0]+=.04
        p=self.step([.40,.30],configure=self.configure)
        self.assertFalse(p["valid"])
        self.assertFalse(any(self.harness.guard.last))
        self.assertIsNone(self.m.turn_recovery.active)
        self.assertIsNone(self.m.point_visit.portal)
        self.assertIsNone(self.m.meeting.aim_yaw)
        detail=self.m.meeting.retries[0]["adjustment"]
        self.assertEqual(detail["side63"]["result"],"DEVIATION")

    def test_recovery_rechecks_before_opening_portal_after_side_step(self):
        m=self.m
        self.leaf=False
        m.meeting.realign=True
        m.meeting.retries=[dict(state="BLOCKED")]
        m.meeting.adjustments={"RIGHT":0.}
        side=False
        for i in range(80):
            self.step([.40,.30],configure=self.configure)
            if self.harness.guard.last[1]<0:
                side=True
                self.assertIsNone(m.point_visit.portal)
            if m.meeting.index or m.outcome:
                break
        self.assertTrue(side)
        self.assertEqual(m.meeting.index,1)
        self.assertLess(self.harness.xy[1],-.05)
        self.assertEqual(len(m.meeting.saved),3)

    def test_registered_throat_uses_indoor_goal_and_scopes_proof_to_crossing(self):
        from as2_agent.navigation.nav50 import Local
        from as2_agent.navigation.tune63 import narrow_proof
        room=self.m.meeting
        s=self.aperture()
        pose=np.zeros(3)
        goal=self.confirm_aperture(s)
        np.testing.assert_allclose(goal,self.data["stations"]["MEETING-L"])
        self.assertIsNotNone(room.forward)
        self.assertEqual(room.forward["envelope_m"],.38)
        self.assertAlmostEqual(room.forward["opening_m"],.45)
        route=room.route(pose,goal,None)
        local=Local(front=-.36,point_goal=True)
        # A short local waypoint must not make the doorway disappear.
        nav=local.decide(route.local_scene(s,pose),pose,1.,np.array([.39,0.]),
                         np.zeros(2),np.empty((0,2)),np.zeros(3))
        self.assertTrue(narrow_proof(nav,nav["cmd"],tracking=True),nav.get("mode"))
        self.assertIsNone(local.passage.narrow)
        self.assertIsNone(getattr(route.local_scene(s,np.array([1.18,0.,0.])), "marked_entry85",None))
        s.warning63[MID+12,MID]=True
        self.assertTrue(room.obstructed(self.m.door_view,s,pose,{}))

    def test_registered_width_never_substitutes_for_live_clearance(self):
        from as2_agent.inspection.meeting85 import describe
        room=self.m.meeting
        for side in (.20,.15):
            self.assertIsNone(self.confirm_aperture(self.aperture(side)))
            self.assertEqual(room.state,"BLOCKED")
            self.assertIsNone(room.forward)
            self.assertEqual(room.scans[3]["entry85"]["status"],"TOO_NARROW")
            self.assertIsNone(room.scans[3]["entry85"]["envelope_m"])
            item={}
            describe(item,room.result())
            self.assertIn("不足 38 厘米",item["reason"])
            self.assertEqual(item["door"],"UNKNOWN")

    def test_through_measured_door_then_release_narrow_proof_for_both_photos(self):
        from as2_agent.navigation.grid50 import rot
        lips=np.array([[x,y] for x in (.65,.70,.75) for y in np.arange(-1.,1.01,.05)
                       if abs(y)>.24])
        h=self.harness
        def feed(row,g):
            self.configure(row,g)
            points=np.rint((lips-h.xy)@rot(h.yaw)/.05).astype(int)
            cells=points.tolist()
            row["map17"].update(occ=cells,weak=[],drops=[])
            g.diag["evidence19"].update(confirmed=cells,clusters=[
                dict(decision="CONFIRMED",points=1200,count=10,cells=cells,
                     centre_mm=[700,0,330],kind42="BULK",sign=1)])
            g.occupied[tuple((points+MID).T)]=True
            g.floor[:]=~g.occupied
        modes=[]
        for _ in range(240):
            packet=self.step(configure=feed)
            if packet["valid"] and packet["cmd"][0]>0:
                self.assertIsNotNone(self.m.point_visit.portal)
                modes.append(packet["proof57"].get("envelope68"))
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertEqual(len(self.m.samples),9)
        self.assertEqual(modes[0],.38)
        self.assertIsNone(modes[-1])

    def test_offline_plan_connects_at_staging_and_keeps_entry_conditional(self):
        from as2_agent.inspection import patrol99
        original=self.m.meeting
        self.data["stations"]["MEETING-C"]=[-.28,.05,0.]
        room=type(original)(self.data,original.grid,original.lo,original.path,patrol=True)
        snap=SimpleNamespace(data=self.data,revision="test")
        with patch.object(patrol99.sem,"plan",side_effect=lambda root,p,q,**kw:[p[:2],q[:2]]):
            plan=patrol99.plan(None,snap,["MEETING"],[-1.,0.,0.],entry_plan=room.entry_plan)
        pending=plan["pending_entry85"]
        self.assertEqual(plan["paths"][-1]["xy"][-1],pending[0])
        np.testing.assert_allclose(pending[-1],[1.64,-.20])
        self.assertEqual(plan["conditional"],["MEETING-R"])

    def test_regular_door_and_unrelated_opening_keep_ordinary_envelope(self):
        room=self.m.meeting
        s=self.aperture(.35)
        self.assertIsNotNone(self.confirm_aperture(s))
        self.assertIsNone(room.forward)
        self.assertEqual(room.scans[3]["entry85"]["envelope_m"],.42)
        # The same 45 cm gap half a metre in front of the sill is unrelated.
        probe=room.measure(self.m.door_view,self.aperture(),np.array([-.5,0.,0.]))
        self.assertIsNone(probe["opening_m"])

    def test_crossing_preview_stays_visible_during_alignment_only(self):
        start=np.array([0.,0.,-.45])
        self.m.cart_fix.register.return_value=(start,"VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        self.m.cart_fix.correct.return_value=start
        self.scan_yaw=start[2]
        self.run_until(lambda:self.m.phase=="STATION_FACE",35)
        nav=self.harness.row["nav50"]
        self.assertTrue(nav.get("pending_entry85"))
        self.assertEqual(self.harness.row["seek57"]["entry85"]["goal"],"MEETING-L")
        self.assertIsNone(self.m.point_visit.portal)
        self.run_until(lambda:self.m.meeting.index,75)
        self.step(configure=self.configure)
        self.assertNotIn("pending_entry85",self.harness.row["nav50"])
        self.assertIsNotNone(self.m.point_visit.portal)

    def test_exterior_view_at_ten_degrees_can_sample_and_pass_report_checks(self):
        from as2_agent.inspection.meeting85 import arrival
        self.closed=True
        self.scan_yaw=np.deg2rad(10.)
        self.m.cart_fix.register.return_value=(np.array([0.,0.,np.deg2rad(10.)]),
                                               "VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        self.m.cart_fix.correct.return_value=np.array([0.,0.,np.deg2rad(10.)])
        self.run_until(lambda:self.m.outcome,40)
        self.assertAlmostEqual(self.harness.yaw,0.,places=4)
        self.assertEqual(self.m.meeting.state,"CLOSED")
        batch=[dict(jpeg=b,station="MEETING-C",pose=q,captured_at=a,sensor_time=stamp)
               for _,q,b,_,a,stamp in self.m.samples]
        self.assertAlmostEqual(batch[0]["pose"][2],np.deg2rad(10.),places=4)
        self.assertIsNotNone(arrival(batch,self.m.result(),self.data))
        batch[-1]["pose"]=[0.,0.,np.deg2rad(15.1)]
        self.assertIsNone(arrival(batch,self.m.result(),self.data))

    def test_a_corridor_person_and_bright_light_do_not_override_indoor_views(self):
        from tests_inspect85 import frame,item
        from as2_agent.inspection.inspect85 import analyze
        def view(site,intensity,*objects):
            image=np.full((108,192,3),intensity,np.uint8)
            image[:,::2]+=12
            return frame(*objects,station=site,image=image,lidar_door="OPEN",sensor_time=intensity)
        req=("MEETING-L","MEETING-R")
        outside=[view("MEETING-C",k,item(5,"person",inside=True)) for k in (180,181,182)]
        inside=[view(req[i//3],55+i) for i in range(6)]
        out=analyze("MEETING",outside+inside,required_room_views=req,indoor_views=req,verified_entry=True)
        self.assertEqual((out["people"],out["door"],out["light"]),("NOT_SEEN","OPEN","OFF"))
        missing=analyze("MEETING",outside+inside[:3],required_room_views=req,indoor_views=req,verified_entry=True)
        self.assertEqual(missing["people"],"UNKNOWN")

    def test_person_sized_blockage_does_not_imply_closed(self):
        self.block=True
        self.run_until(lambda:self.m.outcome,30)
        self.assertEqual(self.m.meeting.state,"BLOCKED")
        self.assertIsNone(self.m.point_visit.portal)
        np.testing.assert_allclose(self.harness.xy,[0.,0.])

    def offset_scan(self,r,g):
        # Body 10 cm to the right of the surveyed centre, looking straight
        # into the room. The left leaf reaches 20 cm from the centre.
        from as2_agent.navigation.grid50 import rot
        h=self.harness
        h.recovery_scan(r,g)
        edges=np.vstack((self.door_returns([[.67,.5],[.67,-.3]]),[.67,.3]))
        cells=np.rint((edges-h.xy)@rot(h.yaw)/.05).astype(int)+MID
        g.occupied[tuple(cells.T)]=True
        if self.block:
            g.occupied[MID+13,MID]=True
        g.floor[:]=~g.occupied

    def offset_burst(self,configure=None):
        pose=np.array([0.,-.1,0.])
        self.m.cart_fix.register.return_value=(pose,"VERIFIED",dict(status="SUPPORT",votes=[0,1,2]))
        self.m.cart_fix.correct.return_value=pose
        for _ in range(35):
            self.step(configure=configure or self.offset_scan)
            if self.m.meeting.index or self.m.outcome:
                return
        self.fail(self.harness.row["seek57"])

    def test_clear_offset_entry_uses_checked_line_and_still_stops_for_a_new_hit(self):
        self.offset_burst()
        room=self.m.meeting
        self.assertEqual(room.state,"OPEN",room.scans)
        self.assertTrue(all(s["strip_hits"] and s["forward85"] for s in room.scans.values()))
        goal=self.data["stations"]["MEETING-L"]
        path=room.route([0.,-.1,0.],goal,self.m.turn_recovery.fixed)
        self.assertAlmostEqual(path[1][1],-.1)
        self.assertGreater(path[1][0],1.)
        self.step(configure=self.offset_scan)
        self.assertEqual(room.index,1)
        self.block=True
        self.step(configure=self.offset_scan)
        self.assertEqual(self.harness.row["seek57"]["phase"],"DOORWAY_BLOCKED")
        self.assertIsNone(self.m.point_visit.portal)
        self.assertFalse(any(self.harness.guard.last))

    def test_spent_reverse_joins_indoor_route_and_keeps_portal_guard(self):
        self.offset_burst()
        h=self.harness
        limit=dict(task=1,leg=1,after=h.i,back_m=.097,limit_m=.20,elapsed_s=5.01)
        def stopped(row,g):
            self.offset_scan(row,g)
            row.update(reverse_limit63=limit,reverse_hold63=True)
        self.step(configure=stopped)
        self.assertEqual(h.row["seek57"]["phase"],"STATION_REPLAN")
        self.assertIsNone(self.m.route)
        self.assertIsNotNone(self.m.point_visit.portal)
        for _ in range(15):
            self.step(configure=stopped)
            if h.guard.last[0]>0:
                break
        self.assertGreater(h.guard.last[0],0.,h.row["seek57"])
        self.assertEqual(self.m.meeting.station,"MEETING-L")
        self.assertEqual(len(self.m.reverse_limits),1)
        self.block=True
        self.step(configure=self.offset_scan)
        self.assertFalse(any(h.guard.last))
        self.assertIsNone(self.m.point_visit.portal)

    def test_door_limit_only_offers_verified_in_lane_adjustments(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from tests_lab85 import recovery_inputs
        from as2_agent.inspection.recovery_advice85 import RecoveryAdvice
        self.offset_burst()
        h=self.harness
        for _ in range(115):
            self.step(configure=self.offset_scan)
            if h.xy[0]>.60:
                break
        self.assertGreater(h.xy[0],.60)
        atlas,jpeg=recovery_inputs()
        m=self.m
        observe=m.observe
        m.observe=lambda r,b,j,**kw:observe(r,b,jpeg,**kw)
        m.wall_map=Mock()
        m.wall_map.reconcile.side_effect=lambda live,*args:live
        limit=dict(task=1,leg=1,after=h.i,back_m=.097,limit_m=.2,elapsed_s=5.01)
        def stopped(row,g):
            self.offset_scan(row,g)
            row.update(reverse_limit63=limit,reverse_hold63=True)
        m.route80.local.decide=Mock(side_effect=lambda *a,**kw:dict(mode="NO_ROUTE",cmd=[0.,0.,0.],
                                       attempt60=dict(trigger="NO_ROUTE",phase="NO_REVERSE_FEEDBACK")))
        with TemporaryDirectory() as folder:
            m.advice=RecoveryAdvice(Path(folder),"MEETING-C",atlas)
            m.meeting.forward["opening_m"]=None
            for _ in range(27):
                self.step(configure=stopped)
            self.assertIsNone(m.advice.pending)
            m.meeting.forward["opening_m"]=.54
            for _ in range(32):
                self.step(configure=stopped)
                if m.advice.pending:
                    break
            self.assertIsNotNone(m.advice.pending,h.row["seek57"])
            event=m.advice.events[-1]
            self.assertEqual(event["retreat"]["leg"],1)
            self.assertTrue(all(abs(v["turn_deg"])<6 for v in event["options"].values()))
            self.block=True
            self.step(configure=stopped)
            self.assertIsNone(m.advice.pending)
            self.assertFalse(any(h.guard.last))

    def test_offset_entry_still_needs_open_glass_and_clear_current_scan(self):
        self.closed=True
        self.offset_burst()
        self.assertEqual(self.m.meeting.state,"CLOSED")
        self.assertIsNone(self.m.point_visit.portal)

    def test_offset_entry_holds_line_through_sill_and_captures_both_indoor_views(self):
        from as2_agent.inspection.meeting85 import ROOM,arrival
        self.offset_burst()
        for _ in range(240):
            self.step(configure=self.offset_scan)
            if self.harness.xy[0]<1.:
                self.assertAlmostEqual(self.harness.yaw,0.,places=4)
            if self.m.outcome:
                break
        self.assertEqual((self.m.outcome,len(self.m.samples)),("OBSERVED",9))
        batch=[dict(jpeg=b,station=ROOM[i//3],pose=q,captured_at=a,sensor_time=stamp)
               for i,(_,q,b,_,a,stamp) in enumerate(self.m.samples)]
        self.assertIsNotNone(arrival(batch,self.m.result(),self.data))

    def test_door_decision_uses_only_registered_lidar(self):
        from as2_agent.inspection.meeting85 import classify
        self.offset_burst()
        scans=list(self.m.meeting.scans.values())
        self.assertTrue(all(s["source"]=="LIDAR" and "glass" not in s for s in scans))
        self.assertEqual(classify([dict(s,glass="CLOSED") for s in scans]),"OPEN")
        self.assertNotEqual(classify([scans[0]]*3),"OPEN")
        self.assertNotEqual(classify([dict(s,source="CAMERA") for s in scans]),"OPEN")

    def test_forward_pass_without_a_leaf_advances_to_indoor_views(self):
        self.leaf=False
        self.run_until(lambda:self.m.outcome or self.m.meeting.index,30)
        room=self.m.meeting
        self.assertTrue(all(s.get("forward85") for s in room.scans.values()))
        self.assertEqual((room.state,room.station),("OPEN","MEETING-L"))
        self.assertIsNotNone(self.m.point_visit.portal)
        self.run_until(lambda:self.m.outcome,240)
        self.assertEqual(len(self.m.samples),9)

    def test_narrow_forward_pass_needs_no_leaf_side(self):
        self.leaf=False
        room=self.m.meeting
        goal=self.confirm_aperture(self.aperture())
        self.assertEqual(room.state,"OPEN")
        np.testing.assert_allclose(goal,self.data["stations"]["MEETING-L"])
        self.assertEqual(room.forward["envelope_m"],.38)

    def test_visible_floor_and_leaf_cannot_replace_a_missing_forward_check(self):
        from as2_agent.inspection.meeting85 import classify
        self.run_until(lambda:self.m.meeting.index or self.m.outcome,30)
        scans=list(self.m.meeting.scans.values())
        self.assertEqual(classify(scans),"OPEN")
        scans[1].pop("forward85")
        self.assertEqual(classify(scans),"INSUFFICIENT_LIDAR")

    def test_single_panel_blocks_but_cannot_identify_a_closed_door(self):
        def changing(r,g):
            self.closed=not self.m.samples
            self.configure(r,g)
        for _ in range(30):
            self.step(configure=changing)
            if self.m.outcome:break
        self.assertEqual(self.m.meeting.state,"BLOCKED")
        self.assertIsNone(self.m.point_visit.portal)

    def test_wrong_scan_cannot_supply_an_open_door(self):
        room=self.m.meeting
        for stamp in (11,22,33):
            room.sample(self.m.door_view,None,np.zeros(3),stamp,
                        evidence={"registered":True,"scan_ns":stamp-1})
        self.assertEqual([r["state"] for r in room.scans.values()],["NO_SCAN"]*3)

    def test_unconfirmed_cell_does_not_veto_offset_route(self):
        def pending(r,g):
            self.offset_scan(r,g)
            g.diag["evidence19"]={"pending":[[12,0,1]]}
        self.offset_burst(pending)
        self.assertEqual(self.m.meeting.state,"OPEN")
        self.assertIsNotNone(self.m.point_visit.portal)
        self.assertAlmostEqual(self.m.meeting.forward["end"][1],-.1)

    def test_narrow_crossing_uses_confirmed_cells_before_and_during_entry(self):
        room=self.m.meeting
        live=self.aperture()
        door=self.m.door_view
        pose=np.zeros(3)
        # Left fringe from the stopped burst. These squares overlap a 38 cm body.
        for stamp,x,streak in [(1,11,1),(2,13,2),(3,12,5)]:
            evidence=dict(registered=True,scan_ns=stamp,evidence19=dict(pending=[[x,4,streak]]))
            room.sample(door,live,pose,stamp,evidence=evidence,project=lambda:live)
        goal=room.advance([(1,),(2,),(3,)],1.)
        self.assertEqual(room.state,"OPEN")
        np.testing.assert_allclose(goal,self.data["stations"]["MEETING-L"])
        self.assertEqual(room.forward["envelope_m"],.38)
        self.assertFalse(room.obstructed(door,live,pose,{},evidence))
        live.occupied63[MID+12,MID+4]=True
        self.assertTrue(room.obstructed(door,live,pose,{},evidence))

    def test_intermittent_edge_is_checked_on_same_line_for_all_samples(self):
        def flicker(r,g):
            self.offset_scan(r,g)
            if self.m.samples:
                g.occupied[MID+13,MID+6]=False
                g.floor[:]=~g.occupied
        self.offset_burst(flicker)
        room=self.m.meeting
        self.assertEqual(room.state,"OPEN",room.scans)
        self.assertIsNotNone(room.forward)
        self.assertEqual(sum(bool(s["strip_hits"]) for s in room.scans.values()),1)

    def test_no_entry_on_a_missing_jamb_without_recent_matching_contour(self):
        def missing(r,g):
            self.offset_scan(r,g)
            g.occupied[MID+13,MID-6]=False
            g.diag["evidence19"]={"pending":[[12,-6,1],[13,-6,1],[14,-6,1]]}
        self.offset_burst(missing)
        self.assertEqual(self.m.meeting.state,"BLOCKED")
        self.assertIsNone(self.m.point_visit.portal)

    def test_alternative_fails_without_ground(self):
        def no_ground(r,g):
            self.offset_scan(r,g)
            g.floor[:]=False
        self.offset_burst(no_ground)
        self.assertEqual(self.m.meeting.state,"BLOCKED")
        self.assertIsNone(self.m.point_visit.portal)

    def test_late_obstacle_interrupts_entry_and_reset_revokes_access(self):
        self.run_until(lambda:self.m.meeting.index==1,30)
        self.block=True
        self.step(configure=self.configure)
        self.assertEqual(self.harness.row["seek57"]["phase"],"DOORWAY_BLOCKED")
        self.assertFalse(any(self.harness.guard.last))
        def restart(r,g):
            self.configure(r,g)
            g.diag["map47"]["reset"]="TEST"
        self.step(configure=restart)
        self.assertIsNone(self.m.point_visit.portal)
        self.assertFalse(self.m.meeting.saved)
        self.assertIsNone(self.m.door_view.lock)


if __name__=="__main__":
    unittest.main()
