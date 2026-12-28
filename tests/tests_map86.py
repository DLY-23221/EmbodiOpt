"""Offline geometry tests. No camera, SDK or motion process."""
import sys
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"core"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from depth43 import K,D,RC,TC,TL,ROT
import place47
from as2_agent.localization import map86 as m


def synthetic():
    rng=np.random.default_rng(431)
    uv=np.array([(x,y) for y in range(250,850,50) for x in range(630,1360,50)],float)
    norm=cv2.undistortPoints(uv[:,None],K,D).reshape(-1,2)
    cam=np.column_stack((norm,np.ones(len(norm))))*rng.uniform(1.3,3.4,(len(norm),1))
    body=cam@RC.T+TC
    desc=rng.integers(0,256,(len(uv),32),dtype=np.uint8)
    return uv,body,desc


class Localization(unittest.TestCase):
    def test_repeatable_reference_survives_isolated_hit(self):
        from as2_agent.mapping import fusion92 as f
        poses=np.array([[0.,0,0],[1.,0,0],[2.,0,0]])
        stable=[(j,0,"RGB_XYZ",poses[0]) for j in range(3)]
        odd=(2,1,"RGB_ICP",poses[1])
        for rows in [stable+[odd], [odd]+stable,stable+[odd]*4]:
            pose,info=f.repeatable(rows,3,poses,{})
            np.testing.assert_allclose(pose,poses[0])
            self.assertEqual(info["viewpoints"],1)
            self.assertEqual(info["support_frames"],3)
        for rows in [stable+[odd,(0,1,"RGB_ICP",poses[1])],
                     stable+[odd,(0,2,"PNP",poses[1])],
                     stable[:2]+[odd],stable[:2]+[stable[0],odd]]:
            self.assertIsNone(f.repeatable(rows,3,poses,{})[0])

    def test_repeatable_requires_evidence_in_each_frame(self):
        from as2_agent.mapping import fusion92 as f
        poses=np.array([[0.,0,0],[1.,0,0]])
        fixes=[(j,0,"ICP",poses[0]) for j in range(3)]
        self.assertIsNone(f.repeatable(fixes,3,poses,{})[0])
        self.assertIsNone(f.repeatable(fixes+[(2,1,"PNP",poses[1])],3,poses,{})[0])

    def test_wide_registration_needs_separate_origins_and_three_frames(self):
        from as2_agent.mapping import fusion92 as f
        p=np.zeros(3)
        poses=np.array([p,[.7,.3,0.]])
        fixes=[(j,k,"WIDE_ICP",p) for j in range(3) for k in range(2)]
        self.assertIsNotNone(f.wide_agreement(fixes,poses,{})[0])
        for rows in [fixes[::2],fixes[:4],fixes[:4]+fixes[:2],fixes+[(1,1,"WIDE_ICP",poses[1])]]:
            self.assertIsNone(f.wide_agreement(rows,poses,{})[0])
        self.assertIsNone(f.wide_agreement(fixes,poses*.1,{})[0])

    def test_fusion_review_exposes_repeatable_disagreement(self):
        from as2_agent.mapping import fusion92 as f
        frames=[dict(reason="HEIGHT_CONFLICT",refined=[dict(pose=[.5,0.,0.])]) for _ in range(3)]
        report=f.evidence(np.zeros(3),dict(viewpoints=1),dict(frames=frames),None)
        self.assertEqual(report["kind"],"SINGLE_REFERENCE")
        self.assertAlmostEqual(report["rejected_delta_m"],.5)
        frames[0]["refined"][0]["pose"][0]=3.
        self.assertIsNone(f.evidence(np.zeros(3),{},dict(frames=frames),None)["rejected_delta_m"])

    def test_fusion_window_rejects_break_and_repeated_plane(self):
        from scipy.spatial import cKDTree
        from as2_agent.mapping import fusion92 as f
        rng=np.random.default_rng(2026)
        poses=np.zeros((4,3))
        poses[:,0]=np.arange(4)*.3
        cloud=rng.uniform([-1,-2,.15],[3,2,2.2],(800,3))
        views=[cloud.copy() for _ in range(4)]
        result=f.window_fit(cKDTree(cloud),views,poses,np.zeros(3))
        self.assertIsNotNone(result)
        self.assertIsNone(f.window_fit(cKDTree(cloud),views[:-1]+[cloud+4],poses,np.zeros(3)))
        wall=np.array([[x,1.,z] for x in np.arange(-3,3,.04) for z in np.arange(.1,2,.1)])
        self.assertIsNone(f.window_fit(cKDTree(wall),[wall]*4,poses,np.zeros(3)))

    def test_fusion_transfer_requires_near_verified_views(self):
        from as2_agent.mapping import fusion92 as f
        pose=np.zeros(3)
        rows=[dict(reason="ACCEPTED",pose=[x,0.,0.]) for x in (.05,.41)]
        report=dict(anchors=[dict(tf=[0.,0.,0.])],transfer=rows)
        np.testing.assert_allclose(f.local_transfer(pose,report),pose)
        self.assertIsNone(f.local_transfer(pose+2,report))
        rows[1].update(local=True)
        self.assertIsNone(f.local_transfer(pose,report))

    def test_fusion_conflict_overrides_image_retrieval(self):
        from as2_agent.mapping import fusion92 as f
        pose=np.zeros(3)
        result=[(None,dict(reason="SENSOR_CONFLICT",visual=dict(reason="MATCH"),
                           lidar=dict(reason="HEIGHT_CONFLICT")))]
        self.assertIsNone(f.combine(None,result,pose,dict(reason="MATCH"),None)[0])
        self.assertIsNone(f.combine(pose,[],pose+1,dict(reason="MATCH"),None)[0])

    def test_fusion_labels_are_bound_to_exact_capture(self):
        from as2_agent.mapping import fusion92 as f
        boxes=np.array([[12,20,180,210],[300,21,500,220]])
        labels={"known":[dict(box=boxes[0].tolist(),kind="humanoid_robot"),
                         dict(box=boxes[1].tolist(),kind="unknown")]}
        np.testing.assert_array_equal(f.masks(boxes,"known",labels),boxes[1:])
        np.testing.assert_array_equal(f.masks(boxes,"new",labels),boxes)
        np.testing.assert_array_equal(f.masks(boxes+1,"known",labels),boxes+1)

    def test_fusion_retrieves_image_even_with_no_scan_context(self):
        from as2_agent.mapping import fusion92 as f
        rng=np.random.default_rng(12)
        d=rng.random((45,128),dtype=np.float32)
        views=[dict(desc=d+2),dict(desc=d)]
        self.assertEqual(f.visual_rank(views,dict(desc=d))[0][0],1)
        self.assertEqual(f.visual_rank(views,dict(desc=d[:0])),[])

    def test_fusion_no_transfer_by_proximity_or_conflicting_transforms(self):
        from as2_agent.mapping import fusion92 as f
        p=np.zeros(3)
        self.assertIsNone(f.anchor_pose([],p))
        self.assertIsNone(f.anchor_pose([p,np.array([.7,0,0])],p))
        self.assertIsNone(f.anchor_pose([p,np.array([0,0,.08])],np.array([8,0,0])))
        np.testing.assert_allclose(f.anchor_pose([p,p],p),p)

    def test_fusion_weak_geometry_needs_independent_support(self):
        from as2_agent.mapping import fusion92 as f
        good=dict(support=.83,margin=.22,visible=600,total=750)
        self.assertTrue(f.supported([good,good],16,3))
        self.assertFalse(f.supported([good,dict(good,margin=0)],16,3))
        self.assertFalse(f.supported([good,dict(good,visible=60)],16,3))
        self.assertFalse(f.supported([good,good],16,1))
        self.assertFalse(f.supported([good,good],16,3,bands=1))

    def test_resume_latest_uses_dense_primary_reference(self):
        from as2_agent.mapping import survey87 as s
        from unittest.mock import patch
        with TemporaryDirectory() as tmp,patch.object(m,"HOME",Path(tmp)):
            root=Path(tmp)/"survey_abc"
            main=Path(tmp)/"atlas_test"
            for folder,n in [(root,1),(main/"reference",4)]:
                folder.mkdir(parents=True)
                s.store(folder/"session.json",dict(calibration=m.parameters()))
                for i in range(n):
                    np.savez(folder/f"sample_{i:04}.npz",pose4=np.zeros(3))
            s.store(main/"atlas.json",dict(primary="part_001"))
            s.store(main/"reference"/"survey.json",dict(calibration=m.parameters(),frames=[]))
            self.assertEqual(s.fork("latest",Path(tmp)/"dest"),4)
            self.assertEqual(s.fork(main,Path(tmp)/"explicit"),4)

    def test_history_requires_later_floor_baseline_and_passage(self):
        from as2_agent.localization import history89
        from as2_agent.mapping import submaps88 as a
        def trial(kind="BULK",drop=False,again=False,passed=True,move=True,struct=False):
            t=a.Track()
            for i,x in enumerate([0,0,.1,.2,.3,.4,1. if passed else .4],1):
                if not move and i<7:x=0
                pt=[round((1-x)/.05),0]
                hit=i==1 or (again and i==7)
                group=dict(kind42=kind,sign=1,decision="CONFIRMED",cells=[pt])
                t.add(dict(seq=i,t_s=i,survey86=dict(pose=[x,0.,0.],structure=[pt] if struct else []),
                    map17=dict(occ=[pt] if hit else [],floor50=[pt] if i<7 else [],
                               drops=[pt] if drop and hit else []),
                    path=dict(evidence19=dict(clusters=[group] if hit else []))))
            xy,val=t.cells()
            rows=np.column_stack([xy,val])
            report=history89.audit(rows,[t],[np.array(t.path)],a.project)
            return rows[0,4],report["layer"][0]
        self.assertEqual(trial(),(0,"HISTORY"))
        for params in (dict(again=True),dict(kind="WALL"),dict(drop=True),dict(passed=False),
                       dict(move=False),dict(struct=True),dict(kind="BRANCH")):
            with self.subTest(**params):
                self.assertGreater(trial(**params)[0],0)

    def test_rgb_lidar_rigid_rejects_local_or_inconsistent_matches(self):
        from as2_agent.localization import vision89 as v
        rng=np.random.default_rng(42)
        x=rng.normal(size=(50,3))
        pose=np.array([.3,.1,-.18])
        y=m.world_points(x,pose)
        y[:6]+=1.
        fit,keep=v.rigid(x,y)
        np.testing.assert_allclose(fit,pose,atol=1e-6)
        self.assertEqual(keep.sum(),44)
        self.assertIsNone(v.rigid(x*.01,m.world_points(x*.01,pose)))
        self.assertIsNone(v.rigid(x,y+[0,0,.5]))

    def test_shared_view_masks_and_support(self):
        from as2_agent.localization import vision89 as v
        rng=np.random.default_rng(888)
        cloud=rng.uniform([1,-1,-.2],[3,1,1.2],(1000,3))
        mask=[[0,0,1920,1080]]
        self.assertFalse(v.visible_mask(cloud,mask).any())
        self.assertFalse(v.overlap(cloud,cloud,np.zeros(3),mask))
        self.assertTrue(v.overlap(cloud,cloud,np.zeros(3)))
        self.assertFalse(v.overlap(cloud,cloud,np.array([3.,0,0])))

    def test_scan_context_rotation_and_archive_revision(self):
        from as2_agent.localization import place91 as a
        rng=np.random.default_rng(888)
        p=rng.uniform([.6,-2.,.2],[4.,2.,2.2],(150,3))
        yaw=4*math.pi/30
        d=a.context(p)
        ranks=a.retrieve([d],a.context(m.world_points(p,[0,0,-yaw])))
        self.assertAlmostEqual(ranks[0][2],yaw)
        self.assertFalse(a.retrieve([d],np.zeros_like(d)))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            arch=a.Archive()
            arch.add(0,dict(cloud=p,uv=p[:,:2],xyz=p,desc=p,excluded=np.empty((0,4))),True)
            note=arch.save(root,np.array([[12.,.1,0.,0.,0.]]),"test")
            self.assertEqual(a.load(root,dict(revision="test",places91=note)).seq[0],12)
            with self.assertRaises(ValueError):
                a.load(root,dict(revision="other",places91=note))

    def test_stationary_review_excludes_query_but_keeps_moving_views(self):
        from as2_agent.localization import place91 as a
        from unittest.mock import patch
        views=[dict(cloud=np.zeros((0,3)),seq=i) for i in (7,16,28)]
        bank=a.Places(views,np.zeros((3,3)),np.array([7,16,28]),np.array([False,True,False]))
        def query(subset,frames):
            self.assertEqual(set(subset.seq),{7,16,28}-{frames[0]["seq"]})
            return None,dict(reason="NO_MATCH")
        with patch.object(a.Places,"query",query):
            rows=bank.check_static()
        self.assertEqual([r["seq"] for r in rows],[7,28])
        self.assertFalse(any(r["consistent"] for r in rows))

    def test_burst_unique_frames_and_conflict(self):
        from as2_agent.localization import place91 as a
        poses=np.array([[0.,0,0],[1.,0,0]])
        good=[(j,0,"PNP",poses[0]) for j in range(3)]
        self.assertIsNotNone(a.agree(good,3,poses,{})[0])
        for bad in (good[:2]*2,good+[(2,1,"PNP",poses[1])],
                    [(j,0,"ICP",poses[0]) for j in range(3)]):
            self.assertIsNone(a.agree(bad,3,poses,{})[0])
        self.assertIsNone(a.combine(None,[(None,dict(visual=dict(reason="NO_MATCH"),
            reason="SENSOR_CONFLICT"))],poses[0],dict(reason="MATCH")))
        self.assertIsNone(a.combine(poses[1],[],poses[0],dict(reason="MATCH")))

    def test_3d_submap_translation_and_insufficient_views(self):
        from as2_agent.localization import loops91 as l
        rng=np.random.default_rng(912)
        cloud=rng.uniform([1.,-1.5,.2],[2.6,1.5,2.2],(1200,3))
        path=np.array([[i,i,x,0.,0.] for i,x in enumerate([0.,.4,0.,.4])])
        arc=np.array([0.,.4,6.,6.4])
        views={k:dict(cloud=cloud-[path[k,2]+(.16 if k>=2 else 0),0.,0.],
                      excluded=[]) for k in range(4)}
        self.assertIsNone(l.patch(views,path,arc,0,.2))
        a,b=(l.patch(views,path,arc,k,1.) for k in (0,2))
        result=l.verify(a,b,np.zeros(2),.3,{})
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result,[.16,0,0],atol=.04)

    def test_drift_limit_bounded_and_local(self):
        from as2_agent.localization.vision89 import drift_limit
        self.assertEqual(drift_limit(2.),.30)
        self.assertGreater(drift_limit(26.),.38)
        self.assertLessEqual(drift_limit(500.),.65)

    def test_motion_samples_preserve_native_bytes_and_holdout(self):
        from as2_agent.localization import record89 as r
        from as2_agent.localization import vision89 as v
        from types import SimpleNamespace
        from concurrent.futures import ThreadPoolExecutor
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as pool:
            folder=Path(tmp)
            survey=SimpleNamespace(active=folder,pool=pool,independent=True)
            arc=r.Archive()
            path=np.array([[i,i,i*.5,0.,0.] for i in range(8)])
            for seq,line in enumerate(path):
                row=dict(seq=seq,t_s=seq,gap_ms=25.,survey_rx=seq,stamp_ns=10+seq,
                    survey_boxes=[],detector_count=0,path=dict(registered=True),
                    survey86=dict(frame="SURVEY",pose=line[2:].tolist()))
                arc.offer(survey,row,b"jpg",b"cdr")
                arc.flush()
            np.savez(folder/"sample_0000.npz",pose4=path[2,2:])
            np.savez(folder/"sample_0001.npz",pose4=path[6,2:])
            self.assertEqual(set(v.sources(folder,path)),set(range(6)))
            with np.load(folder/"motion89/000000004.npz") as z:
                self.assertEqual(z["cdr"].tobytes(),b"cdr")
                self.assertEqual(z["stamp_ns"],14)

    def test_two_different_visits_can_close_without_heading_agreement(self):
        from as2_agent.mapping import submaps88 as a
        from unittest.mock import patch
        rng=np.random.default_rng(434)
        fixed=np.unique(rng.integers(-39,40,(300,2)),axis=0)
        t=a.Track()
        t.path=[[i,i,x,0.,0. if i<4 else math.pi] for i,x in enumerate([0,1,2,3,3,2,1,0])]
        with patch.object(t,"patch",return_value=fixed):
            loops=t.test_loops()
        self.assertEqual(loops[0]["reason"],"VERIFIED")
        self.assertEqual(loops[0]["angle_deg"],180)

    def test_dense_loop_moves_intermediate_scans_only_after_verification(self):
        from as2_agent.mapping import submaps88 as a
        path=np.array([[i,i,x,0.,0.] for i,x in enumerate([0.,1.,2.,3.,4.,3.,2.,1.,.16])])
        loop=dict(pair=[0,8],relative=[0.,0.,0.],reason="AMBIGUOUS_POSE")
        np.testing.assert_allclose(a.optimize(path,[loop]),path)
        loop["reason"]="VERIFIED"
        fixed=a.optimize(path,[loop])
        self.assertLess(abs(fixed[-1,2]),.10)
        np.testing.assert_allclose(fixed[0],path[0])
        self.assertLess(fixed[4,2],path[4,2])

    def test_segment_with_more_observations_wins_even_without_stops(self):
        from as2_agent.mapping import submaps88 as a
        first,second=a.Track(),a.Track()
        for i in range(6):
            row=dict(seq=i,t_s=i,path={},map17=dict(floor50=[[1,0]]),
                     survey86=dict(pose=[0.,0.,0.]))
            (first if i<2 else second).add(row)
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/"result"
            a.build(Path(tmp),out,{".":first,"part_001":second})
            import json
            report=json.loads((out/"atlas.json").read_text())
            self.assertEqual(report["primary"],"part_001")
            self.assertEqual(report["observations"],4)
            self.assertEqual(m.unpack(out/"current.npz")[0,2],4)
            self.assertEqual(cv2.imread(str(out/"current.png")).shape,
                             cv2.imread(str(out/"track.png")).shape)
            self.assertIn(report["revision"],(out/"zones.html").read_text())
            self.assertTrue((out/"segment_001/current.npz").is_file())

    def test_loop_cloud_masks_person_not_entire_scan(self):
        from as2_agent.mapping import survey87 as s
        from unittest.mock import patch
        points=np.array([[2.,1.,1.],[2.,-1.,1.],[3.,0.,1.]])
        uv=np.array([[901,400],[400,400],[1500,400]])
        alt=np.array([[901,400],[400,400],[905,400]])
        with patch.object(m,"project_pair",return_value=(np.arange(3),points,uv,alt)):
            frame={}
            s.scan(frame,np.zeros((3,3)),[[850,320,1000,510]])
            self.assertEqual(len(frame["cloud"]),1)
            np.testing.assert_allclose(frame["cloud"][0],points[1],atol=.061)

    def test_revisits_find_reverse_crossing_not_stationary_turn(self):
        from as2_agent.mapping import submaps88 as a
        path=[[i,i,x,0.,yaw] for i,(x,yaw) in enumerate(
              [(0,0),(1,0),(2,0),(3,0),(3,3),(2,3),(1,3),(0,3)])]
        self.assertTrue(a.revisits(np.array(path)))
        self.assertFalse(a.revisits(np.array(path)*[1,1,.1,1,1]))

    def test_fresh_survey_starts_an_independent_part_after_feedback_break(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from unittest.mock import patch
        from as2_agent.inspection.station85 import Station
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool, patch('as2_agent.mapping.survey_view87.Journal.add') as add:
            root=Path(tmp)/"new"
            s=m.Survey(root,pool,live_map=True)
            mission=SimpleNamespace(operation="survey",outcome=None,survey=s,
                                    pair=(b"jpeg",np.zeros((3,3)),None,1))
            g=SimpleNamespace(diag=dict(registered=True),twist=[0,0,0],place_features=m.EMPTY)
            def tick(i,x,epoch):
                g.diag.update(odom30=[x,0,0],state_t=i*.1,scan_ns=i*100000000,map47=dict(epoch=epoch))
                row=dict(gap_ms=10,map17=dict(floor50=[[1,2]],occ=[],weak=[],drops=[],distant63=[]))
                Station.sample_survey(mission,row,g,[])
                return row["survey86"]
            for i in range(1,6):
                tick(i,0,1)
            s.finish()
            self.assertEqual(tick(27,12,2)["phase"],"NEW_SUBMAP")
            self.assertFalse(s.relocating)
            self.assertIsNone(mission.outcome)
            for i in range(28,33):
                frame=tick(i,12,2)
            s.finish()
            self.assertEqual(frame["part"],1)
            np.testing.assert_allclose(s.walk.pose,[0.,0.,0.])
            self.assertEqual(s.count,2)
            self.assertEqual(add.call_count,2)
            self.assertTrue((root/"sample_0000.npz").is_file())
            with np.load(root/"part_001/sample_0000.npz") as sample:
                np.testing.assert_allclose(sample["pose4"],np.zeros(3))
            self.assertIsNone(s.align)
            s.stream_break()
            self.assertFalse(s.relocating)
            self.assertEqual(tick(100,99,3)["part"],2)

    def test_offline_join_requires_independent_consistent_stations(self):
        from as2_agent.mapping import submaps88 as a
        shift=np.array([3.,-2.,1.])
        views=[np.array([x,0.,0.]) for x in (0.,.4,.8)]
        matches=[(p,m.compose(shift,p),"LIDAR") for p in views]
        self.assertIsNone(a.consensus(matches[:1]))
        self.assertIsNone(a.consensus(matches[:2]))
        self.assertIsNone(a.consensus([matches[0]]*4))
        np.testing.assert_allclose(a.consensus(matches),shift)
        self.assertIsNone(a.consensus(matches+[(views[1],np.zeros(3),"BOTH")]))

    def test_dense_track_separates_origins_and_skips_stale_pose(self):
        from as2_agent.mapping import submaps88 as a
        import json
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            with (out/"trace.jsonl").open("w") as f:
                for i,(name,phase) in enumerate([("SURVEY","SAVED"),("LOCAL","WAIT_SCAN"),("LOCAL","MOVING_MATCH")]):
                    row=dict(seq=i,t_s=i,path=dict(registered=True),map17=dict(floor50=[[1,0],[1,0]]),
                             survey86=dict(frame=name,pose=[0,0,0],phase=phase,segment=1))
                    print(json.dumps(row),file=f)
            tracks=a.collect(out/"trace.jsonl")
            self.assertEqual(set(tracks),{".","local_001"})
            for track in tracks.values():
                self.assertEqual(len(track.path),1)
                xy,votes=track.cells()
                np.testing.assert_array_equal(xy,[[1,0]])
                self.assertEqual(votes.sum(),1)

    def test_walk_trend_keeps_survey_despite_short_velocity_reversal(self):
        from types import SimpleNamespace
        from as2_agent.mapping.survey87 import survey_link
        # Straight walking. Two 50 ms velocity samples disagree with otherwise
        # continuous positions, as in the lab approach to a turn.
        rows=[dict(t=i/20,source_ns=10**9+i*50000000,heading=0,
                   position=[.03*i,0.,0.],velocity=[v,0.,0.],speed=abs(v),mode=3,
                   error=0,vz=0.,yaw=0.,gyro=0.,roll=0.,pitch=0.,qnorm=1.)
              for i,v in enumerate([.6]*8+[1.15,-.53,.87])]
        start=np.array([.24,0.,0.])
        end=np.array([.30,0.,0.])
        self.assertEqual(survey_link(rows[-3:],start,end)["reason"],"VELOCITY_CONFLICT")
        with TemporaryDirectory() as tmp:
            survey=m.Survey(Path(tmp)/"new",None)
            survey.origin=np.zeros(3)
            g=SimpleNamespace(diag=dict(registered=True,map47=dict(epoch=2,reset="POSE_JUMP"),
                state_t=.5,scan_ns=1500000000,odom30=end.tolist()),twist=[.6,0,0])
            def run(history):
                survey.states=[]
                survey.last=(start,.4,1400000000,1)
                return survey.feed({},g,None,history)
            self.assertEqual(run(rows),"WAIT_STILL")
            self.assertEqual(survey.link["reason"],"WALK_TREND")
            np.testing.assert_allclose(survey.current,end)
            for bad in (rows[-3:],rows[:3]+rows[6:],rows[:3]+[dict(rows[3],position=[.8,0.,0.])]+rows[4:],
                        [dict(v,velocity=[-.6,0.,0.],speed=.6) for v in rows],
                        [dict(v,velocity=[.6,0.,0.],speed=.6,error=int(i==9)) for i,v in enumerate(rows)]):
                self.assertEqual(run(bad),"ODOM_BREAK")

    def test_survey_turn_across_five_skipped_scans(self):
        from as2_agent.mapping.survey87 import survey_continuity,survey_link
        # 13 consecutive 20 Hz states. Velocity undershoots by 4 cm over
        # the interval but follows the measured arc throughout the turn.
        rows=[]
        for i in range(13):
            t=i*.05
            rows.append(dict(t=t,source_ns=10**9+i*50000000,heading=-t,
                position=[.31*math.sin(t),.31*(math.cos(t)-1),0],
                velocity=[.24,0.,0.],speed=.24,mode=3,error=0,vz=0,yaw=0,
                gyro=-1.,roll=0,pitch=0,qnorm=1.))
        start=np.zeros(3)
        end=np.r_[rows[-1]["position"][:2],rows[-1]["heading"]]
        self.assertEqual(survey_link(rows,start,end)["reason"],"VELOCITY_CONFLICT")
        def test(entries):
            return survey_continuity(entries,0.,rows[-1]["t"],start,end)
        self.assertEqual(test(rows)["reason"],"WALK_TREND")
        for bad in (rows[:2]+rows[5:],rows[:1]+rows[2:],
                    [dict(r,gyro=0.) for r in rows],
                    [dict(r,velocity=[-.24,0,0]) for r in rows],
                    [dict(r,error=1) if i==1 else r for i,r in enumerate(rows)],
                    [dict(r,position=[.06,0,0]) if i==1 else r for i,r in enumerate(rows)]):
            self.assertFalse(test(bad)["ok"])

    def test_survey_trend_one_second_inclusive(self):
        from as2_agent.mapping.survey87 import survey_continuity
        for steps,expected in ((20,True),(21,False)):
            history=[dict(t=i/20,source_ns=10**9+i*50000000,heading=0.,
                position=[.015*i,0.,0.],velocity=[.26,0.,0.],speed=.26,mode=3,error=0,
                vz=0,yaw=0,gyro=0,roll=0,pitch=0,qnorm=1.) for i in range(steps+1)]
            result=survey_continuity(history,0.,steps/20,np.zeros(3),np.array(history[-1]["position"]))
            self.assertEqual(result["ok"],expected)
            self.assertEqual(result["reason"],"WALK_TREND" if expected else "VELOCITY_CONFLICT")

    def test_late_feedback_skips_pair_not_odometry_origin(self):
        from types import SimpleNamespace
        with TemporaryDirectory() as tmp:
            survey=m.Survey(Path(tmp)/"new",None)
            survey.origin=np.zeros(3)
            survey.last=(np.zeros(3),1.,1000000000,1)
            g=SimpleNamespace(diag=dict(registered=True,map47=dict(epoch=1),
                state_t=1.35,scan_ns=1100000000,odom30=[.05,0.,0.]),twist=[.4,0,0])
            self.assertEqual(survey.feed(dict(survey_rx=1.10),g,None,[]),"WAIT_STATE")
            self.assertEqual(survey.last[1],1.)
            self.assertIsNotNone(survey.origin)

    def test_moving_probe_is_preview_only_and_rate_limited(self):
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from unittest.mock import Mock
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            survey=m.Survey(Path(tmp)/"new",pool,live_map=True)
            survey.count=3
            survey.relocating=True
            survey.locate_moving=Mock(return_value=(1,1.,np.zeros(3),np.array([2.,3.,0.]),"MATCH"))
            g=SimpleNamespace(diag=dict(registered=True,map47=dict(epoch=1)),twist=[.2,0,0])
            pair=(b"img",np.zeros((50,3)),None,0)
            for i in range(6):
                g.diag.update(state_t=1.+.1*i,scan_ns=10**9+10**8*i,odom30=[.02*i,0.,0.])
                self.assertEqual(survey.feed(dict(gap_ms=12),g,pair,[]),"MOVING_MATCH")
                if i==0:
                    survey.moving_job.result()
            self.assertEqual(survey.locate_moving.call_count,1)
            np.testing.assert_allclose(survey.local.candidate,[2.1,3.,0.])
            self.assertIsNone(survey.origin)
            self.assertEqual(survey.count,3)
            self.assertFalse(list(survey.folder.rglob("*.npz")))

    def test_moving_match_requires_distinct_consistent_observations(self):
        from as2_agent.mapping.survey87 import MovingHints
        hints=MovingHints()
        first=np.array([3.,4.,math.pi/2])
        second=np.array([3.,4.4,math.pi/2])
        start=np.array([-1.,1.,0.])
        end=start+[.4,0,0]
        self.assertIsNone(hints.add(1,1.,start,first))
        self.assertIsNone(hints.add(1,2.,start,first))
        np.testing.assert_allclose(hints.add(1,3.,end,second),second)
        self.assertIsNone(hints.add(1,4.,start,first+[1,0,0]))
        self.assertIsNone(hints.add(2,5.,end,second))
        self.assertIsNone(hints.add(2,10.,start,first))
        self.assertIsNone(hints.add(2,11.,end,None))

    def test_survey_stream_resumes_without_using_pre_gap_fix(self):
        from concurrent.futures import Future
        from types import SimpleNamespace
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            monitor=m.StreamWatch(root)
            monitor.received(2.)
            self.assertIsNone(monitor.check(2.4,lambda:(1,35)))
            self.assertEqual(monitor.check(3.1,lambda:(1,35))[0],"PAIR_GAP")
            self.assertEqual(monitor.check(4.2,lambda:(1,35))[0],"NO_NETWORK_RX")
            self.assertEqual(monitor.check(5.3,lambda:(0,35))[0],"LINK_DOWN")
            self.assertEqual(monitor.check(6.4,lambda:(1,40))[0],"NO_LIDAR")
            (root/"cloud.jsonl").write_text("{}\n")
            self.assertEqual(monitor.check(7.5,lambda:(1,45))[0],"NO_RGB_PAIR")
            self.assertAlmostEqual(monitor.received(8.1),6.1)
            self.assertIsNone(monitor.check(8.2,lambda:(1,50)))
            survey=m.Survey(root/"new",None,live_map=True)
            survey.count=3
            survey.relocating=True
            survey.segment=2
            survey.align=Future()
            survey.anchor_segment=2
            survey.align.set_result((np.zeros(3),dict(reason="MATCH",source="LIDAR",anchor=1)))
            survey.stream_break()
            g=SimpleNamespace(diag=dict(registered=True,map47=dict(epoch=3),state_t=9.,
                              odom30=[0.,0.,0.],scan_ns=9000000000),twist=[.4,0,0])
            survey.feed({},g,None,[])
            self.assertTrue(survey.relocating)
            self.assertIsNone(survey.origin)
            self.assertEqual(survey.segment,3)
            self.assertEqual(survey.count,3)

    def test_result_while_walking_propagates_only_on_verified_feedback(self):
        from concurrent.futures import Future
        from types import SimpleNamespace
        for broken in (False,True):
            with TemporaryDirectory() as tmp:
                survey=m.Survey(Path(tmp)/"new",None,live_map=True)
                survey.relocating=True
                survey.count=3
                survey.segment=1
                from as2_agent.mapping.survey_view87 import LocalTrack
                survey.local=LocalTrack()
                survey.last=(np.array([.15,0,0]),1.3,1300000000,1)
                survey.anchor_segment=1
                survey.anchor_pose=np.zeros(3)
                survey.anchor_t=1.
                survey.align=Future()
                survey.align.set_result((np.array([3.,4.,math.pi/2]),dict(reason="MATCH",source="LIDAR",anchor=1)))
                rows=[dict(t=1.+i*.05,source_ns=10**9+i*50000000,heading=0,
                           position=[.025*i,0.,0.],velocity=[.5,0,0],speed=.5,mode=3,
                           error=0,vz=0,yaw=0,gyro=0,roll=0,pitch=0,qnorm=1) for i in range(9)]
                g=SimpleNamespace(diag=dict(registered=True,map47=dict(epoch=1),state_t=1.4,
                                  odom30=[.2,0.,0.],scan_ns=1400000000),twist=[.5,0,0])
                phase=survey.feed({},g,None,rows[4:] if broken else rows)
                if broken:
                    self.assertIsNone(survey.origin)
                    self.assertTrue(survey.relocating)
                else:
                    self.assertEqual(phase,"ALIGNED")
                    np.testing.assert_allclose(survey.current,[3.,4.2,math.pi/2])
                    self.assertEqual(survey.count,3)

    def test_unlocalized_preview_moves_without_mutating_reference(self):
        from as2_agent.mapping.survey_view87 import LocalTrack
        track=LocalTrack()
        grid=dict(floor50=[[3,2],[2,4]],occ=[[15,5]],weak=[],drops=[],distant63=[])
        track.update(np.array([2.,3.,np.pi/2]),grid,1.)
        np.testing.assert_allclose(track.pose,[0,0,0])
        img=track.draw()
        track.update(np.array([2.,4.,np.pi/2]),grid,2.)
        np.testing.assert_allclose(track.pose,[1,0,0],atol=1e-6)
        self.assertGreater(np.count_nonzero(img!=track.draw()),100)
        self.assertEqual(len(track.path),2)

    def test_multiview_distinct_stations_no_duplicate_votes(self):
        from as2_agent.mapping.survey87 import ViewHistory
        history=ViewHistory()
        scan=np.array([[1.,0.,.3]])
        history.push(0,np.zeros(3),scan)
        history.push(0,np.array([.01,0,0]),scan)
        self.assertEqual(len(history.views),1)
        history.push(0,np.array([.75,0.,0.]),scan)
        self.assertEqual(len(history.views),2)
        np.testing.assert_allclose(history.stack()[0],[.26,0,.3])
        history.push(1,np.zeros(3),scan)
        self.assertEqual(len(history.views),1)

    def test_distinct_views_resolve_repeated_structures_only_when_unique(self):
        from as2_agent.mapping import survey87 as s
        from as2_agent.localization import lidar86 as l
        rng=np.random.default_rng(88)
        def group():
            xy=np.repeat(rng.integers([20,-40],[80,40],(230,2))*.05,5,axis=0)
            return np.c_[xy,np.tile([.3,.55,1.,1.27,1.82],230)]
        a,b=group(),group()
        p=np.array([.57,-.58,.44])
        ref=m.world_points(b,p)
        h=s.ViewHistory()
        base=np.array([-4.,.12,-1.6])
        h.push(0,base,a)
        h.push(0,m.compose(base,p),b)
        for shift in (-10.,10.):
            world=np.vstack([a,ref,a+[10,0,0],ref+[shift,0,0]])
            idx=l.Index([world,world])
            for v in (a,b):
                self.assertEqual(idx.locate(v)[1]["reason"],"AMBIGUOUS_POSE")
            pose,info=h.match(idx,[b]*3)
            if shift<0:
                np.testing.assert_allclose(pose,p,atol=.02)
                self.assertIsNone(h.match(idx,[b,b,b+[0,0,1.2]])[0])
            else:
                self.assertIsNone(pose)
                self.assertEqual(info["reason"],"AMBIGUOUS_POSE")

    def test_flat_corridor_rejects_sliding_solution(self):
        from as2_agent.mapping.survey87 import ViewHistory,cKDTree
        wall=np.array([[x,1.,z] for x in np.arange(0.,5.,.05) for z in (.5,1.,1.5)])
        self.assertFalse(ViewHistory.distinct(cKDTree(wall),wall[20:-20],np.zeros(3),{}))

    def test_survey_startup_identifies_no_rx_before_relocalization(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(m.startup_status(root,0,0)[0],"LINK_DOWN")
            self.assertEqual(m.startup_status(root,0,1)[0],"NO_NETWORK_RX")
            self.assertEqual(m.startup_status(root,35,1)[0],"NO_LIDAR")
            (root/"cloud.jsonl").write_text("{}\n")
            self.assertEqual(m.startup_status(root,35,1)[0],"NO_RGB_REQUEST")
            (root/"camera.jsonl").write_text('{"state":"RPC_ERROR"}\n')
            self.assertEqual(m.startup_status(root,35,1)[0],"NO_RGB_PAIR")
            self.assertNotEqual(m.startup_status(root,None,None)[0],"NO_NETWORK_RX")

    def test_survey_repeated_state_and_long_turn_do_not_force_alignment(self):
        from types import SimpleNamespace
        from concurrent.futures import ThreadPoolExecutor
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            survey=m.Survey(Path(tmp)/"map",pool)
            survey.origin=np.zeros(3)
            survey.last=(np.zeros(3),1.,1000000000,1)
            g=SimpleNamespace(diag=dict(registered=True,map47=dict(epoch=1),state_t=1.,
                              odom30=[0.,0.,0.],scan_ns=1100000000),twist=[0,0,1.2])
            rows=[dict(t=1.+i*.05,source_ns=10**9+i*50000000,heading=.06*i,
                       position=[0.,0.,0.],velocity=[0.,0.,0.],speed=0.,mode=3,
                       error=0,vz=0,yaw=1.2,gyro=1.2,roll=0,pitch=0,qnorm=1) for i in range(25)]
            self.assertEqual(survey.feed({},g,None,rows[:1]),"WAIT_STATE")
            g.diag.update(state_t=2.2,odom30=[0.,0.,1.44],scan_ns=2200000000,map47=dict(epoch=2))
            self.assertEqual(survey.feed({},g,None,rows),"WAIT_STILL")
            self.assertEqual(survey.link["reason"],"TURN")
            survey.last=(np.zeros(3),1.,1000000000,1)
            survey.states=[]
            self.assertEqual(survey.feed({},g,None,rows[:5]+rows[10:]),"ODOM_BREAK")

    def test_search_all_survey_poses_and_reject_duplicate_rooms(self):
        from as2_agent.mapping import survey87 as s
        uv,xyz,desc=synthetic()
        frame=dict(uv=uv,xyz=xyz,desc=desc)
        start=np.array([1.,2.,.8])
        far=np.array([-4.,-2.,-.9])
        other=dict(frame,desc=255-desc)
        solver=s.SurveyLocator(None,[(start,frame),(far,other)])
        pose,diag=solver.visual_fix([frame,frame,frame])
        np.testing.assert_allclose(pose,start,atol=.001)
        self.assertEqual(diag["anchor"],0)
        self.assertIsNone(solver.visual_fix([frame,other,other])[0])
        self.assertIsNone(s.SurveyLocator(None,[(start,frame),(far,frame)]).visual_fix([frame]*3)[0])

    def test_survey_walk_151_and_inconsistent_motion(self):
        from as2_agent.mapping.survey87 import survey_link
        from as2_agent.inspection.station85 import continuous_turn
        # Recorded 150 -> 151. The first odometry update covers 65.72 mm.
        rows=[]
        for ms,x,y,yaw,vx,vy,gyro in [
            (0,-4.54825,2.9208,2.2725,.0042,.0614,.0149),
            (50,-4.59261,2.9693,2.2724,.9881,.0427,-.0011),
            (100,-4.62658,3.0054,2.2789,1.2403,.1262,.1246)]:
            rows.append(dict(t=5+ms*.001,source_ns=10**9+ms*10**6,heading=yaw,
                             position=[x,y,0],velocity=[vx,vy,0],speed=math.hypot(vx,vy),
                             mode=3,error=0,vz=0,yaw=0,gyro=gyro,roll=0,pitch=0,qnorm=1))
        start=np.r_[rows[0]["position"][:2],rows[0]["heading"]]
        end=np.r_[rows[-1]["position"][:2],rows[-1]["heading"]]
        self.assertFalse(continuous_turn(rows,start,end,start))
        self.assertEqual(survey_link(rows,start,end)["reason"],"WALK")
        for bad in ([dict(r,velocity=[0,0,0],speed=0) for r in rows],
                    [dict(r,velocity=np.negative(r["velocity"]).tolist()) for r in rows],
                    [rows[0],dict(rows[1],source_ns=rows[0]["source_ns"]),rows[2]],
                    [rows[0],dict(rows[1],error=1),rows[2]],
                    [rows[0],dict(rows[1],gyro=-4),rows[2]],
                    [rows[0],dict(rows[1],position=[-4,3,0]),rows[2]],rows[:-1]):
            self.assertFalse(survey_link(bad,start,end)["ok"])

    def test_survey_link_scales_with_feedback_time(self):
        from as2_agent.mapping.survey87 import survey_link
        rows=[dict(t=5+i*.05,source_ns=10**9+i*50000000,heading=0,
                   position=[i*.06,0,0],velocity=[1.2,0,0],speed=1.2,mode=3,
                   error=0,vz=0,yaw=0,gyro=0,roll=0,pitch=0,qnorm=1) for i in range(7)]
        self.assertTrue(survey_link(rows,[0,0,0],[.36,0,0])["ok"])
        fast=[dict(r,source_ns=10**9+i*20000000) for i,r in enumerate(rows)]
        self.assertFalse(survey_link(fast,[0,0,0],[.36,0,0])["ok"])

    def test_long_loop_spanning_yaw_wrap_converges(self):
        uv,xyz,desc=synthetic()
        view=dict(uv=uv,xyz=xyz,desc=desc)
        t=np.linspace(0,2*np.pi,250)
        p=np.c_[5*np.sin(t)+.16*t/(2*np.pi),5*(1-np.cos(t)),(t+np.pi)%(2*np.pi)-np.pi]
        fit,loops=m.refine(p,{0:view,len(t)-1:view})
        self.assertEqual(len(loops),1)
        self.assertLess(loops[0]["after_m"],.01)
        np.testing.assert_allclose(fit[0],p[0])
        self.assertLess(np.linalg.norm(fit[-1]),.01)

    def test_geometric_loop_requires_non_degenerate_scene(self):
        from as2_agent.mapping import survey87 as s
        rng=np.random.default_rng(42)
        a=rng.uniform([1,-2,.2],[4,2,2],(2700,3))
        a[:900,0]=3.
        a[900:1800,1]=1.5
        a[1800:,1]=-1.2
        expected=np.array([.07,-.04,.02])
        b=m.world_points(a,m.relative(np.zeros(3),expected))
        fit=s.geometric(a,b,expected+[.02,.01,.01])
        np.testing.assert_allclose(fit,expected,atol=.01)
        self.assertIsNone(s.geometric(a[:900],a[:900],np.zeros(3)))
        self.assertIsNone(s.geometric(a[900:],a[900:],np.zeros(3)))
        self.assertIsNone(s.geometric(a,b+[0,0,1.6],expected))

    def test_distinct_view_coverage_counts_stations_not_scans(self):
        from as2_agent.mapping import survey87 as s
        v=s.Coverage()
        scans=[(np.zeros(3),np.array([[0,0],[0,1]]),m.EMPTY,m.EMPTY)]*5
        v.add(scans)
        self.assertEqual(v.metrics()["repeated_floor_cells"],0)
        v.add([(np.zeros(3),np.array([[0,0]]),m.EMPTY,np.array([[0,1]]))])
        self.assertEqual(v.metrics()["repeated_floor_cells"],1)
        self.assertEqual(v.metrics()["floor_cells"],1)
        np.testing.assert_array_equal(v.rows,m.fuse(scans+[(np.zeros(3),np.array([[0,0]]),m.EMPTY,np.array([[0,1]]))]))

    def test_resume_alignment_uses_previous_raw_coordinates(self):
        from as2_agent.mapping import survey87 as s
        uv,xyz,desc=synthetic()
        view=dict(uv=uv,xyz=xyz,desc=desc)
        prev=np.array([2.,-3.,1.57])
        locator=s.SurveyLocator(None,[(prev,view)])
        np.testing.assert_allclose(locator.visual_fix([view,view])[0],prev,atol=.001)
        self.assertIsNone(locator.visual_fix([view])[0])
        self.assertIsNone(locator.visual_fix([view,dict(view,xyz=xyz+1)])[0])

    def test_auto_resume_rejects_conflicting_lidar_or_single_fix(self):
        from as2_agent.mapping import survey87 as s
        from unittest.mock import patch,Mock
        empty=dict(uv=np.empty((0,2)),xyz=np.empty((0,3)),desc=np.empty((0,32),np.uint8))
        x,y=np.zeros(3),np.array([3.,0.,1.])
        locator=s.SurveyLocator(None,[(x,empty),(y,empty)])
        pairs=[(b"jpeg",np.empty((0,3)),[])]*3
        index=Mock()
        index.recheck_burst.return_value=(None,{})
        index.fused.side_effect=lambda v,p:next(answers)
        ok=(y,dict(reason="MATCH",source="LIDAR",lidar=dict(reason="MATCH")))
        conflict=(None,dict(reason="SENSOR_CONFLICT",lidar=dict(reason="HEIGHT_CONFLICT")))
        miss=(None,dict(reason="NO_MATCH",lidar=dict(reason="FEW_COLUMNS")))
        with patch.object(locator,"index",return_value=index),patch.object(m,"extract",return_value=empty), \
             patch.object(s.ViewHistory,"distinct",return_value=True) as distinct:
            answers=iter([ok,ok,miss])
            pose,diag=locator.locate(pairs)
            np.testing.assert_allclose(pose,y)
            self.assertEqual(diag["anchor"],1)
            for invalid in ([ok,miss,miss],[ok,ok,conflict],[ok,ok,(x,ok[1])]):
                answers=iter(invalid)
                self.assertIsNone(locator.locate(pairs)[0])
            # Repeating an unobservable corridor alignment isn't independent evidence.
            answers=iter([ok,ok,ok])
            distinct.return_value=False
            pose,diag=locator.locate(pairs)
            self.assertIsNone(pose)
            self.assertEqual(diag["shift"]["reason"],"AMBIGUOUS_SHIFT")

    def test_checkpoint_refuses_holes_or_wrong_calibration(self):
        from as2_agent.mapping import survey87 as s
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/"sample_0001.npz").touch()
            s.store(d/"session.json",dict(calibration=m.parameters()))
            with self.assertRaises(ValueError):
                s.source_files(d)
            (d/"sample_0000.npz").touch()
            s.store(d/"session.json",dict(calibration={}))
            with self.assertRaises(ValueError):
                s.source_files(d)

    def test_reference_coverage_is_measured_from_each_mapping_pose(self):
        from as2_agent.localization import lidar86 as lidar
        v=np.array([[2.,0.,.3],[6.4,0.,.3],[7.5,0.,.3],[8.8,0.,.3]])
        idx=lidar.Index([v,v],centers=[[0.,0.],[1.,0.]])
        # The third voxel is reachable by only one original scan.
        mask=idx.covered(v,np.array([2.,0.,0.]))
        self.assertEqual(mask.tolist(),[True,True,True,False])
        single=lidar.Index([v],centers=[[1.,0.]])
        np.testing.assert_array_equal(single.covered(v,np.array([2.,0.,0.])),mask)
        # A change of viewing direction puts all four back inside coverage.
        self.assertTrue(idx.covered(v,np.array([2.,0.,np.pi])).all())

    def test_range_mismatch_and_true_conflict_are_distinct(self):
        from as2_agent.localization import lidar86 as lidar
        rng=np.random.default_rng(9172)
        def patch(lo,hi,n):
            xy=rng.uniform([lo,-.8],[hi,.8],(n,2))
            return np.vstack([np.column_stack((xy,np.full(n,z))) for z in (.24,.48,1.,1.4,1.8)])
        common=np.vstack((patch(1.,5.5,170),patch(6.1,6.8,85)))
        query=np.vstack((common,patch(7.6,8.8,460)))
        ref=common+[2.,0.,0.]
        idx=lidar.Index([ref,ref],centers=[[0.,0.],[.1,0.]])
        pose,info=idx.extended_fix(query)
        self.assertIsNotNone(pose,info)
        np.testing.assert_allclose(pose,[2.,0.,0.],atol=.05)
        self.assertGreater(info["verified"]["outside_reference"],0)
        # Same unexplained returns, but the mapping poses could see them.
        idx=lidar.Index([ref,ref],centers=[[2.,0.],[2.1,0.]])
        self.assertIsNone(idx.extended_fix(query)[0])

    def test_extended_scan_only_after_inconclusive_geometry(self):
        from as2_agent.localization import lidar86 as lidar
        def weak(reason="SMALL_PATCH",laser="AMBIGUOUS_POSE"):
            return None,dict(visual=dict(reason=reason),lidar=dict(reason=laser))
        rows=[weak(),weak(),weak(laser="HEIGHT_CONFLICT")]
        self.assertTrue(lidar.can_extend(rows))
        self.assertFalse(lidar.can_extend(rows[:2]))
        for conflict in (weak("DEPTH_CONFLICT"),weak("AMBIGUOUS"),weak("MATCH"),weak(laser="MATCH")):
            self.assertFalse(lidar.can_extend(rows[:2]+[conflict]))
        raw=(np.array([[1.,0.,.6],[7.,0.,.6],[10.,0.,.6]])-TL)@ROT["CAD_Z90"]
        self.assertEqual(len(lidar.cloud(raw)),1)
        self.assertEqual(len(lidar.cloud(raw,radius=9.)),2)

    def test_extended_preserves_two_distinct_corridors(self):
        from as2_agent.localization import lidar86 as lidar
        from unittest.mock import patch
        rng=np.random.default_rng(183)
        xy=rng.uniform([1.,-1.],[7.9,1.],(300,2))
        p=np.vstack([np.column_stack((xy,np.full(len(xy),z))) for z in (.2,.4,1.,1.3,1.7,2.)])
        static=np.vstack([p,p+[0.,4.,0.]])
        index=lidar.Index([static,static])
        def solve(dy):
            def ambiguous(fixed,live,info,*,diagnostic_poses,**kwargs):
                info.update(reason="AMBIGUOUS_POSE",score=.92)
                diagnostic_poses.extend([(.92,np.array([0.,0.,0.])),(.90,np.array([0.,dy/.05,0.]))])
            with patch.object(lidar,"match60",ambiguous):
                return index.extended_fix(p)
        self.assertIsNone(solve(4.)[0])
        pose,info=solve(.06)
        self.assertIsNotNone(pose,info)
        np.testing.assert_allclose(pose,[0,0,0],atol=.02)
        self.assertIsNone(index.extended_fix(p[p[:,0]<5])[0])
        self.assertIsNone(index.extended_fix(p[p[:,0]>6.5])[0])

    def test_extended_consensus_requires_all_frames(self):
        from as2_agent.localization import lidar86 as lidar
        fixed=(np.zeros(3),dict(reason="MATCH"))
        for bad in [(None,dict(reason="HEIGHT_CONFLICT")),(np.array([.5,0.,0.]),dict(reason="MATCH"))]:
            self.assertIsNone(lidar.extended_result([fixed,fixed,bad])[0])
        np.testing.assert_array_equal(lidar.extended_result([fixed]*3)[0],np.zeros(3))

    def test_recheck_stationary_burst_requires_two_visual_fixes_and_all_scans(self):
        from as2_agent.localization import lidar86 as lidar
        rng=np.random.default_rng(58)
        xy=rng.uniform([1.,-2.],[4.,2.],(160,2))
        p=np.vstack([np.column_stack((xy,np.full(len(xy),z))) for z in (.2,.4,1.,1.3,1.7,2.)])
        idx=lidar.Index([p,p])
        def row(v,reason="AMBIGUOUS",why=None):
            return (v if reason=="MATCH" else None,
                    dict(reason=reason,source="BOTH" if reason=="MATCH" else None,
                         visual=dict(reason=why or ("MATCH" if v is not None else "PNP_UNCERTAIN"),
                                     pose=v.tolist() if v is not None else None),
                         lidar=dict(reason="MATCH" if reason=="MATCH" else "AMBIGUOUS_POSE",score=.95)))
        first=row(np.zeros(3),"MATCH")
        second=row(np.zeros(3))
        weak=row(None)
        result=[first,second,weak]
        self.assertIsNone(m.consistent_query(result))
        pose,info=idx.recheck_burst(result,[p,p,p])
        np.testing.assert_allclose(pose,np.zeros(3))
        self.assertEqual(info["reason"],"VERIFIED")
        for failed in ([first,weak,weak],[first,row(np.array([.3,0.,0.])),weak],
                       [first,second,row(None,why="AMBIGUOUS")],
                       [first,second,row(None,"SENSOR_CONFLICT")],
                       [first,second,row(None,why="DEPTH_CONFLICT")]):
            self.assertIsNone(idx.recheck_burst(failed,[p,p,p])[0])
        for bad in (p+[1.,0.,0.],p+[0.,0.,1.],p[:5]):
            self.assertIsNone(idx.recheck_burst(result,[p,p,bad])[0])

    def test_query_replay_requires_same_map_and_three_distinct_pairs(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            log=folder/"relocalize.json"
            log.write_text('{"revision":"a"}')
            with self.assertRaises(ValueError):
                m.replay_pairs(folder,"b")
            jpeg=cv2.imencode(".jpg",np.zeros((16,16),np.uint8))[1]
            for i in range(3):
                np.savez(folder/f"pair_{i}.npz",jpeg=jpeg,raw=np.zeros((5,3)),stamp_ns=10,gap_ms=5.)
            with self.assertRaises(ValueError):
                m.replay_pairs(folder,"a")
            self.assertEqual(log.read_text(),'{"revision":"a"}')

    def test_visual_resolves_only_one_consistent_lidar_location(self):
        from as2_agent.localization import lidar86 as lidar
        from unittest.mock import patch
        rng=np.random.default_rng(37)
        xy=rng.uniform([1.,-2.],[4.,2.],(160,2))
        points=np.vstack([np.column_stack((xy,np.full(len(xy),z))) for z in (.2,.4,1.,1.3,1.7,2.)])
        index=lidar.Index([points,points])
        vision=(np.zeros(3),dict(reason="MATCH",keyframe=3))
        def run(options,query=points,view=vision):
            def ambiguous(fixed,live,info,*,diagnostic_poses):
                info["reason"]="AMBIGUOUS_POSE"
                diagnostic_poses.extend((score,np.array([x/0.05,0.,yaw])) for score,x,yaw in options)
            with patch.object(lidar,"match60",ambiguous):
                return index.fused(view,query)
        options=[(.90,.41,0.),(.88,.03,0.)]
        est,info=run(options)
        np.testing.assert_allclose(est,vision[0])
        self.assertEqual(info["source"],"BOTH")
        self.assertEqual(info["lidar"]["selected_rank"],2)
        self.assertIsNone(run(options,view=(None,dict(reason="SMALL_PATCH")))[0])
        self.assertIsNone(run([(.90,.41,0.),(.80,.03,0.)])[0])
        self.assertIsNone(run([(.90,.41,0.),(.88,.03,.2)])[0])
        self.assertIsNone(run([(.90,-.13,0.),(.88,.13,0.)])[0])
        self.assertIsNone(run(options,points+[0,0,1.])[0])

    def test_survey_end_preserves_odometry_failure(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from as2_agent.app import preview50
        for previous,expected in ((None,"CAPTURE_ENDED"),("ODOM_BREAK","ODOM_BREAK")):
            mission=SimpleNamespace(operation="survey",outcome=previous)
            tap=SimpleNamespace(mission=mission,panel=Mock(),done=False)
            preview50.Tap.action(tap,"quit")
            self.assertTrue(tap.done)
            self.assertEqual(mission.outcome,expected)

    def test_voxel_support_counts_keyframes_not_returns(self):
        from as2_agent.localization import lidar86 as lidar
        a,b,c=np.array([[1.,0.,.24],[2.,0.,.24],[3.,0.,.24]])
        idx=lidar.Index([np.array([a,a,a,b]),np.array([b,c,c])])
        self.assertEqual(idx.tree.n,3)
        _,ids=idx.tree.query([a,b,c])
        np.testing.assert_array_equal(idx.view_counts[ids],[1,2,1])
        info=idx.locate(np.empty((0,3)))[1]
        self.assertEqual(info["reference_voxels"],3)
        self.assertEqual(info["single_view_voxels"],2)
        self.assertEqual(info["stable_voxels"],1)

    def test_single_view_wall_cannot_self_confirm_a_global_slide(self):
        from unittest.mock import patch
        from as2_agent.localization import lidar86 as lidar
        wall=np.array([[2.,y,z] for y in np.arange(-3.,3.,.05)
                       for z in (.24,.48,.96,1.32,1.8)])
        index=lidar.Index([wall])
        # Emulate a unique coarse 2D proposal on a repetitive wall.
        with patch.object(lidar,"match60",return_value=np.zeros(3)):
            pose,info=index.locate(wall)
        self.assertIsNone(pose)
        self.assertEqual(info["reason"],"AMBIGUOUS_SHIFT")
        self.assertLess(info["surface"]["margin"],.10)

    def test_lidar_needs_independent_height_support(self):
        from as2_agent.localization import lidar86 as lidar
        rng=np.random.default_rng(828)
        xy=rng.uniform([1.,-2.],[4.,2.],(135,2))
        def layers(z):
            return np.vstack([np.column_stack((xy,np.full(len(xy),h))) for h in z])
        cloud=layers([.2,.4,1.,1.3,1.7,2.])
        prior=lidar.Index([cloud,cloud])
        est,info=prior.locate(cloud)
        self.assertIsNotNone(est,info)
        np.testing.assert_allclose(est,np.zeros(3),atol=.02)
        # One mapping view suffices. Height structure is still required.
        single=lidar.Index([cloud])
        estimate,report=single.locate(cloud)
        self.assertIsNotNone(estimate,report)
        np.testing.assert_allclose(estimate,np.zeros(3),atol=.02)
        self.assertIsNone(single.locate(layers([.62,.8,1.52]))[0])
        self.assertIsNone(single.locate(layers([.2,.4]))[0])
        self.assertIsNone(prior.locate(layers([.62,.8,1.52]))[0])
        self.assertIsNone(prior.locate(np.empty((0,3)))[0])

    def test_sensor_conflict_and_weak_visual_match(self):
        from as2_agent.localization import lidar86 as lidar
        l=(np.zeros(3),{"reason":"MATCH"})
        weak=(None,{"reason":"SMALL_PATCH"})
        v=(np.array([1.,0.,0.]),{"reason":"MATCH"})
        self.assertEqual(lidar.combine(weak,l)[1]["source"],"LIDAR")
        self.assertIsNone(lidar.combine(v,l)[0])
        self.assertIsNone(lidar.combine((None,{"reason":"AMBIGUOUS"}),l)[0])
        self.assertIsNone(m.consistent_query([l,l,lidar.combine(v,l)]))
        self.assertIsNone(lidar.combine(v,(None,{"reason":"HEIGHT_CONFLICT"}))[0])

    def test_lidar_layout_never_uses_last_sample(self):
        from as2_agent.localization import lidar86 as lidar
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for i in range(3):
                np.savez(folder/f"sample_{i:04d}.npz",raw=np.zeros((1,3)),pose4=np.zeros(3))
            frames=[dict(sample=i,pose=[0,0,0],odom=[0,0,0]) for i in range(3)]
            self.assertEqual(len(lidar.training(folder,dict(frames=frames[:2]))),2)
            with self.assertRaises(ValueError):
                lidar.training(folder,dict(frames=frames))
            with self.assertRaises(ValueError):
                lidar.training(folder,dict(frames=[frames[0],frames[0]]))

    def test_loop_only_adjusts_consistent_revisited_views(self):
        uv,xyz,desc=synthetic()
        view=dict(uv=uv,xyz=xyz,desc=desc)
        poses=np.array([[0,0,0],[.65,0,0],[.42,.5,.2],[.12,.01,0]])
        refined,loops=m.refine(poses,{0:view,3:view})
        self.assertEqual(len(loops),1)
        np.testing.assert_allclose(refined[0],poses[0])
        self.assertLess(np.linalg.norm(refined[3,:2]),.06)
        self.assertGreater(poses[3,0],.11)
        poses[3,0]=.9
        rejected,loops=m.refine(poses,{0:view,3:view})
        self.assertEqual(loops,[])
        np.testing.assert_array_equal(rejected,poses)

    def test_disagreeing_queries_do_not_vote_through_ambiguity(self):
        uv,xyz,desc=synthetic()
        frame=dict(uv=uv,xyz=xyz,desc=desc)
        self.assertIsNone(m.consistent_query([(np.zeros(3),{}),(None,dict(reason="AMBIGUOUS")),
                                              (np.zeros(3),{})]))
        self.assertIsNone(m.consistent_query([(None,{}),(None,{}),(np.zeros(3),{})]))

    def test_audit_preserves_navigation_floor(self):
        from as2_agent.mapping import audit86
        data=np.array([[1,1,8,4,3],[1,2,5,0,0],[1,3,2,1,0],[2,1,6,6,0]],np.int32)
        after=audit86.candidate(data)
        self.assertEqual(m.quality(data)["floor"],1)
        self.assertEqual(m.quality(after)["floor"],1)
        self.assertEqual(m.quality(after)["structural"],1)
        self.assertEqual(data[0,2],8)
        np.testing.assert_array_equal(data[1:],after[1:])

    def test_camera_to_global_holdout_and_integrity(self):
        rng=np.random.default_rng(876)
        y,x=np.mgrid[205:880:4,540:1390:4]
        uv=np.c_[x.ravel(),y.ravel()].astype(float)
        rays=cv2.undistortPoints(uv[:,None],K,D).reshape(-1,2)
        body=(np.c_[rays,np.ones(len(uv))]*np.where(uv[:,:1]>980,2.4,2.))@RC.T+TC
        raw=(body-TL)@ROT["CAD_Z90"]
        images=[cv2.imencode(".jpg",rng.integers(0,256,(1080,1920),dtype=np.uint8))[1].tobytes()
                for _ in range(2)]
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for i in range(3):
                obs=(np.array([.5*(i%2),0.,0.]),np.array([[1,2]]),np.array([[3,4]]),m.EMPTY)
                m.write_sample(folder/f"sample_{i:04d}.npz",images[i%2],raw,[obs]*5)
            image=cv2.imdecode(np.frombuffer(images[0],np.uint8),cv2.IMREAD_COLOR)
            masked=m.extract(image,raw,[[0,0,950,1080]])
            self.assertGreater(len(masked["desc"]),20)
            self.assertGreater(masked["uv"][:,0].min(),950)
            meta=m.build(folder)
            self.assertEqual(len(m.load(folder)),2)
            self.assertEqual(meta["coverage"]["stations"],2)
            self.assertTrue((folder/"index.html").is_file())
            self.assertTrue((folder/"coverage.png").is_file())
            self.assertIn('href="zones.html"',(folder/"index.html").read_text())
            editor=(folder/"zones.html").read_text()
            self.assertIn(meta["revision"],editor)
            self.assertIn("候选图",editor)
            self.assertFalse((folder/"semantic.json").exists())
            from as2_agent.mapping import survey87 as s
            from concurrent.futures import ThreadPoolExecutor
            dest=folder/"new"
            self.assertEqual(s.fork(folder,dest),3)
            self.assertFalse((dest/"survey.json").exists())
            with ThreadPoolExecutor(1) as pool:
                resumed=m.Survey(dest,pool,live_map=True)
                resumed.finish()
                self.assertEqual(resumed.journal.snapshot[2]["saved"],3)
                self.assertIsNone(resumed.origin)
                self.assertTrue(resumed.relocating)
                # The second view is half a metre from the old endpoint.
                from types import SimpleNamespace
                g=SimpleNamespace(diag=dict(registered=True,map47=dict(epoch=1)),twist=[0,0,0],place_features=m.EMPTY)
                grid=dict(occ=[],weak=[],drops=[],distant63=[],floor50=[[2,3]])
                def tick(i):
                    g.diag.update(odom30=[0.,0.,0.],state_t=i/10,scan_ns=i*100000000)
                    return resumed.feed(dict(gap_ms=5,map17=grid),g,(images[1],raw,None,i),[])
                for i in range(1,6):
                    phase=tick(i)
                self.assertEqual(phase,"AUTO_LOCATING")
                resumed.align.result()
                self.assertEqual(len(s.source_files(dest)),3)
                pending=s.source_files(dest/"local_001")
                self.assertEqual(len(pending),1)
                with np.load(pending[0]) as saved:
                    np.testing.assert_allclose(saved["raw"],raw,rtol=1e-6)
                    np.testing.assert_allclose(saved["pose4"],np.zeros(3))
                self.assertEqual(tick(6),"ALIGNED")
                np.testing.assert_allclose(resumed.offset,[.5,0,0],atol=.01)
                self.assertEqual(resumed.parent,1)
                self.assertFalse(resumed.relocating)
                # An unrecoverable jump after a previous successful alignment
                # must pause sampling and re-anchor without ending the capture.
                from as2_agent.inspection.station85 import Station
                resumed.origin=resumed.saved=np.zeros(3)
                resumed.last=(np.zeros(3),1.,1000000000,1)
                fake=SimpleNamespace(operation="survey",outcome=None,survey=resumed,
                                     pair=(images[0],raw,None,12))
                g=SimpleNamespace(diag=dict(registered=True,map47=dict(epoch=2),
                      odom30=[2.,0.,0.],state_t=1.1,scan_ns=1100000000))
                record={}
                Station.sample_survey(fake,record,g,[])
                self.assertIsNone(fake.outcome)
                self.assertEqual(fake.phase,"AUTO_LOCATING")
                self.assertEqual(record["survey86"]["link"]["reason"],"MISSING_ENDPOINT")
                resumed.finish()
                self.assertIsNone(resumed.origin)
                self.assertTrue(resumed.relocating)
                self.assertIsNone(resumed.parent)
                self.assertEqual(len(list(dest.glob("sample_*.npz"))),3)
            self.assertTrue(meta["holdout"]["consistent"],meta)
            self.assertFalse(meta["calibration"]["verified"])
            self.assertEqual(meta["structural"],2)
            ref=folder/"ref_0000.npz"
            ref.write_bytes(ref.read_bytes()+b"changed")
            with self.assertRaises(ValueError):
                m.load(folder)

    def test_survey_captures_only_still_and_continuous_stations(self):
        from types import SimpleNamespace
        from concurrent.futures import ThreadPoolExecutor
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            folder=Path(tmp)/"candidate"
            s=m.Survey(folder,pool)
            g=SimpleNamespace(diag=dict(registered=True,map47=dict(epoch=1)),
                              twist=[.4,0,0],place_features=np.array([[12,i] for i in range(30)]))
            pair=(b"jpeg",np.zeros((10,3)),None,1)
            r=dict(gap_ms=3,detector_count=0,map17=dict(floor50=[[0,4]],occ=[],weak=[],drops=[],distant63=[]))
            def tick(i,x=0):
                g.diag.update(odom30=[x,0,0],scan_ns=i*100000000,state_t=.1*i)
                return s.feed(r,g,pair,[])
            for i in range(1,7):tick(i)
            self.assertEqual(s.count,0)
            g.twist=[0,0,0]
            r["detector_count"]=1
            self.assertEqual(tick(7),"WAIT_CLEAR")
            r["survey_boxes"]=[[50,100,220,820]]
            for i in range(8,18):tick(i)
            self.assertEqual(s.count,1)
            self.assertEqual(tick(18,2.),"ODOM_BREAK")
            s.finish()
            self.assertTrue((folder/"sample_0000.npz").is_file())
            with np.load(folder/"sample_0000.npz") as saved:
                np.testing.assert_array_equal(saved["excluded"],r["survey_boxes"])
                self.assertEqual(saved["structure0"].shape,(0,2))
            self.assertFalse((folder/"current.npz").exists())

    def test_survey_parser_refuses_live(self):
        from unittest.mock import patch
        from as2_agent.app import preview50
        argv=["preview50","--preview","--mission","station","--station-mode","survey",
              "--command","SURVEY","--map-name","lab","--auto-search","--search-step"]
        with patch.object(sys,"argv",argv),patch.object(sys.stdin,"isatty",return_value=True):
            self.assertFalse(preview50.parse().live)
            argv[1:2]=["--live","--auto-follow"]
            with patch("sys.stderr"),self.assertRaises(SystemExit):preview50.parse()

    def test_survey_origin_and_other_points_transform(self):
        expected=[0.,1.,-np.pi/2]
        np.testing.assert_allclose(m.relative([1.,3.,0.],[2.,3.,np.pi/2]),expected,atol=1e-6)

    def test_structure_is_independent_of_ground_saturation(self):
        floor=np.array([[x,3] for x in range(40)])
        hits=floor[:20]
        rows=m.fuse([(np.zeros(3),floor,hits,np.empty((0,2),int))]*260)
        self.assertEqual(len(place47.features(rows)),20)
        self.assertTrue(np.all(rows[rows[:,3]>0,2]==0))
        self.assertEqual(sum(rows[:,2]>0),20)

    def test_temporary_returns_do_not_become_landmarks(self):
        empty=np.empty((0,2),int)
        edge=np.array([[1,3],[2,4]])
        rows=m.fuse([(np.zeros(3),empty,edge,edge)])
        self.assertEqual(len(place47.features(rows)),0)
        self.assertEqual(rows[:,4].sum(),2)

    def test_legacy_snapshot_does_not_restore_cleared_cells(self):
        a=np.array([[1,1,255,255,22],[2,2,10,0,0],[3,3,4,1,0],[4,4,0,10,0]],np.int32)
        original=a.copy()
        self.assertEqual(set(map(tuple,m.landmarks(a))),{(1,1),(4,4)})
        np.testing.assert_array_equal(a,original)

    def test_depth_attachment_and_nonidentity_pose(self):
        uv,body,desc=synthetic()
        raw=np.repeat((body-TL)@ROT["CAD_Z90"],5,axis=0)
        chosen,base=m.attach(uv,raw)
        self.assertGreater(len(chosen),100)
        np.testing.assert_allclose(base,body[chosen],atol=.012)
        pose=np.array([1.8,-.65,.4])
        world=m.world_points(body,pose)
        corrupted=uv.copy()
        corrupted[::5]=corrupted[::5][::-1]
        estimated,info=m.solve(world,corrupted,body)
        self.assertIsNotNone(estimated,info)
        np.testing.assert_allclose(estimated,pose,atol=.01)
        self.assertLess(info["inliers"],len(uv))

    def test_depth_check_retains_pitch_and_height_before_planar_output(self):
        uv,body,_=synthetic()
        pitch=np.deg2rad(3.5)
        c,s=np.cos(pitch),np.sin(pitch)
        world=body@np.array([[c,0,-s],[0,1,0],[s,0,c]])+[1.,2.,-.03]
        pose,info=m.solve(world,uv,body)
        self.assertIsNotNone(pose,info)
        np.testing.assert_allclose(pose,[1.,2.,0.],atol=.01)
        self.assertLess(info['lidar_median_m'],.01)
        self.assertIsNone(m.solve(world,uv,body+[.5,0,0])[0])

    def test_reject_wrong_depth_and_concentrated_matches(self):
        uv,body,_=synthetic()
        self.assertIsNone(m.solve(body,uv,body+[.7,0,0])[0])
        self.assertIsNone(m.solve(body[:24],uv[:24],body[:24])[0])
        raw=np.vstack([np.repeat((body-TL)@ROT["CAD_Z90"],4,axis=0),
                       np.repeat(((body-TC)*.65+TC-TL)@ROT["CAD_Z90"],4,axis=0)])
        self.assertEqual(len(m.attach(uv,raw)[0]),0)

    def test_distant_repeated_views_refused(self):
        uv,body,desc=synthetic()
        ref=dict(xyz=body,desc=desc)
        alt=dict(xyz=body+[3.,1.,0.],desc=desc)
        q=dict(xyz=body,desc=desc,uv=uv)
        pose,result=m.localize([ref],q)
        np.testing.assert_allclose(pose,[0,0,0],atol=1e-4)
        self.assertIsNone(m.localize([ref,alt],q)[0])
        self.assertIsNone(m.consensus([pose,None,None]))
        self.assertIsNone(m.consensus([pose,pose,np.array([3,0,0])]))
        np.testing.assert_allclose(m.consensus([pose,pose,None]),pose)

    def test_evaluation_does_not_mix_revisions(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            a=np.array([[1,1,0,3,0]],np.int32)
            place47.atomic(d/"current.npz",a)
            (d/"survey.json").write_text('{"revision":"bad","frames":[]}')
            with self.assertRaises(ValueError):
                m.load(d)

if __name__=="__main__":
    unittest.main()
