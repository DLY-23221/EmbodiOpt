"""Offline continuity regressions from the 20261223 morning and noon runs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / "core"), str(root)]
import tests50, tests58, tests63
from tests17 import sample, settings
from as2_agent.app.drive56 import verified
from as2_agent.navigation.recovery57 import Search


class DenseScan(unittest.TestCase):
    def test_edge_and_shadow_share_range_order(self):
        from unittest.mock import patch
        from range64 import segment
        points = np.rint(tests63.CornerReview63.profile()).astype(np.int32)
        with patch.object(np,"lexsort",wraps=np.lexsort) as sort:
            mask,diag=segment(points,None)
        self.assertGreater(diag["paired"],0)
        self.assertTrue(mask.any())
        self.assertEqual(sort.call_count,1)

    @staticmethod
    def cloud():
        rng = np.random.default_rng(67)
        points = rng.integers([450,-800,65],[465,800,865],(21000,3),dtype=np.int32)
        points[:100] = points[100:200]
        points[200:500,0] += 900
        return np.column_stack((points,points[:,2],np.ones(len(points),np.int32),
                                np.arange(len(points),dtype=np.int32)))

    def test_large_component_exact_order_no_numpy_sort(self):
        from unittest.mock import patch
        import strict32
        if strict32._labels64 is None:
            self.skipTest("no optional native library")
        points=self.cloud()
        expected=list(strict32.components32(points.astype(np.int64)))
        with patch.object(strict32,"unique_xyz",side_effect=AssertionError("repeated sort")):
            actual=list(strict32.components32(points))
        self.assertEqual(len(actual),len(expected))
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a,b)

    def test_ten_frame_map_equivalence(self):
        from strict32 import Strict32
        scans = [Strict32(), Strict32()]
        points = self.cloud()[:,:5]
        for seq in range(1,12):
            a,b=[scan.scan(points.astype(dtype),seq,.1*seq,seq*100000000,(0.,0.,0.))
                 for scan,dtype in zip(scans,(np.int32,np.int64))]
            np.testing.assert_array_equal(a[0],b[0])
            np.testing.assert_array_equal(a[1],b[1])
            self.assertEqual(a[2]["confirmed"], b[2]["confirmed"])
            self.assertEqual(bool(a[2]["confirmed"]),seq>=10)


class Planning(unittest.TestCase):
    def test_corner_turn_coarse_mask_covers_dense_arc_in_both_directions(self):
        from as2_agent.navigation.lattice50 import cspace, sweep, dense, A, M
        for k, cell in [(6,(.5,-.1)),(1,(.5,.1)),(2,(.1,.5)),(5,(-.1,.5))]:
            path=np.array([[0.,0.,k*A],[0.,0.,(k+1)*A]])
            # The outer square starts at 47.5 cm, beyond the corner radius.
            for radius, blocked in ((.5,False),(.45,True)):
                scene=tests63.build_scene([np.where(np.array(cell)==.5,radius,cell)])
                for arc in (path,path[::-1]):
                    self.assertEqual(sweep(scene,dense(arc))=="COLLISION", blocked)
                self.assertEqual(cspace(scene)[8+k][M,M], blocked)

    def test_rejected_edge_expires_when_current_scan_is_clear(self):
        from as2_agent.navigation.nav50 import Local
        from as2_agent.navigation.lattice50 import dense, sweep
        local=Local()
        s=tests63.build_scene([])
        s.hits=np.array([[.65,0.]])
        path=np.array([[0.,0.,0.],[.05,0.,0.],[.10,0.,0.],[.15,0.,0.],
                       [.20,0.,0.],[.25,0.,0.]])
        self.assertEqual(sweep(s,dense(path)), "COLLISION")
        local.rejections.record(s,path)
        self.assertEqual(len(local.rejections.blocked(s)),1)
        s.hits=np.empty((0,2))
        self.assertFalse(local.rejections.blocked(s))

    def test_pivot_expiry_preserves_only_geometry(self):
        from as2_agent.following.follow56 import Follow
        f=Follow(settings(),.86)
        local=f.nav.local
        local.route=np.array([[0.,0.,0.],[0.,0.,.3],[.2,.07,.3]])
        local.prev[:]=[0.,.2]
        p=dict(why="NAV_PIVOT",valid=True,cmd=[0.,0.,.2])
        self.assertTrue(f.expire63(p,pure=True))
        self.assertFalse(p["valid"])
        self.assertFalse(local.prev.any())
        self.assertIsNotNone(local.route)
        f.expire63(p,pure=False)
        self.assertIsNone(local.route)


class Recovery(unittest.TestCase):
    def test_sparse_range_pivot_only(self):
        layer = dict(status="OK", front44=1.59)
        args = dict(support=18, range_m=2.4467, x_m=1.6238, y_m=1.8302,
                    bearing_deg=48.42, xy_disagreement_m=.1187,
                    box=[127,0,403,661], aim44=dict(source="TORSO", clipped=True,
                    u=250.,ray_deg=52.73), CAD_Z90=layer, X_TEST=layer)
        edge = tests63.Interruptions63().edge
        packet = edge("OK", **args)
        self.assertEqual(packet["why"], "CENTER57")
        self.assertEqual(packet["cmd"], [0.,0.,.2])
        self.assertTrue(verified(packet, auto_search=True))
        self.assertFalse(verified(packet, auto_search=False))
        for change in (dict(blocked=True), dict(auto=False), dict(support=0),
                       dict(xy_disagreement_m=.23), dict(range_m=3.7),
                       dict(CAD_Z90=dict(layer,front44=.9)), dict(X_TEST={}),
                       dict(identity_check="REVIEW"), dict(bearing_deg=-48.42)):
            self.assertFalse(edge("OK", **(args | change))["valid"], change)

    def test_relock_can_recenter_once_without_resetting_on_each_crop(self):
        search = Search(settings())
        from as2_agent.following.follow56 import Follow
        f = Follow(settings(), .86)
        for k in range(1,7):
            r,g=tests58.row(k,blocked=False)
            r.update(status="EDGE_CROP",box=[1,2,207,813],
                     aim44=dict(source="TORSO",clipped=True,u=45.,ray_deg=54.28))
            if k in (4,6):
                search.center_origin = ((1,1,1),-1.02,54.43)
            if k == 4:
                search.start = r["t_s"]-.2
                r["identity"]["previous_state"]="REBOUND"
            p=f.step(r,g,search=search)
            search.remember(r,p)
            if k==4:
                self.assertEqual(p["why"],"CENTER57")
            if k==6:
                self.assertFalse(p["valid"])


class GuardTransitions(unittest.TestCase):
    def setUp(self):
        self.h = tests50.Integration56()
        self.h.setUp()
        self.h.send(13)

    def hold(self, why, track=1):
        h=self.h
        h.seq+=1
        h.t+=.1
        h.guard.state(sample(h.t))
        h.guard.view(dict(task=1,track=track,seq=h.seq,stamp=h.seq*10**8,t=h.t-.04,
                          valid=False,cmd=[0.,0.,0.],why=why))
        h.guard.tick()

    def settling(self, moving_again=False, gap=False):
        h = self.h
        self.hold("IDENTITY_REVIEW")
        t = h.t
        count = len(h.client.commands)
        for i in range(1, 44):
            h.t = t + i*.05 + .006
            if not gap or i not in (16,17,18,19):
                speed = .09 if i < 35 or (moving_again and i == 41) else .012
                h.guard.state(sample(h.t, speed=speed))
            if i%2 == 0:
                h.seq += 1
                h.guard.view(dict(task=1,track=1,seq=h.seq,stamp=h.seq*10**8,t=h.t-.04,
                                  valid=False,cmd=[0.,0.,0.],why="IDENTITY_REVIEW"))
            h.guard.tick()
            self.assertEqual(len(h.client.commands), count)
            if h.guard.fault:
                break

    def test_quiet_window_can_finish_after_two_seconds(self):
        self.settling()
        h = self.h
        self.assertIsNone(h.guard.fault)
        self.assertIsNone(h.guard.verify)
        self.assertEqual(sum(e["event"]=="SETTLE_EXTENSION" for e in h.events),1)
        h.send(6)
        self.assertGreater(h.guard.last[0],0.)

    def test_settle_extension_cannot_mask_renewed_motion(self):
        self.settling(moving_again=True)
        self.assertEqual(self.h.guard.fault, "STOP_UNVERIFIED")

    def test_settle_extension_requires_unbroken_feedback(self):
        self.settling(gap=True)
        self.assertEqual(self.h.guard.fault, "STOP_UNVERIFIED")

    def fast_overlap(self, clear=True):
        h = self.h
        g = h.guard
        g.max_forward = .9
        g.last = (.85546, 0., -.04305)
        h.seq += 1
        h.t += .1
        g.state(sample(h.t, speed=.70))
        g.view(dict(task=1,track=1,seq=h.seq,stamp=h.seq*10**8,t=h.t-.04,
                    valid=False,cmd=[0.,0.,0.],why="IDENTITY_REVIEW",
                    overlap_hold63=True,braking_clear75=clear))
        g.tick()

    def test_fast_overlap_commands_zero_then_waits_for_quiet(self):
        self.fast_overlap()
        h = self.h
        self.assertEqual(h.client.stops,0)
        self.assertEqual(tuple(h.client.commands[-1]),(0.,0.,0.))
        h.send(3)
        self.assertEqual(h.guard.last[0],0.)
        h.send(3)
        self.assertGreater(h.guard.last[0],0.)
        self.assertEqual(h.client.stops,0)

    def test_fast_overlap_requires_braking_sweep(self):
        self.fast_overlap(clear=False)
        self.assertEqual(self.h.client.stops,1)

    def test_high_speed_measured_sweep_and_unresolved_overlap(self):
        from tests57 import scanframe, make_row
        from as2_agent.following.follow56 import Follow
        controller=Follow(settings(),.86,max_forward=.9)
        for k in range(1, 4):
            r,m=scanframe(k)
            r.update(make_row(k,d=3.))
            m.twist=r["path"]["twist"]=[.70,0.,-.05]
            if k>1:
                r.update(identity_check="TARGET_OVERLAP",
                         people39=dict(reason="NO_UNIQUE_TARGET",others=[]))
                r["identity"]["trajectory40"]=dict(used=True,continuation=True,track=1,iou=.78)
                if k==3:
                    r["people39"]["reason"]="TARGET_DEPTH_CONFLICT"
            p=controller.step(r,m)
            if k>1:
                self.assertEqual(p["cmd"],[0.,0.,0.])
                self.assertEqual(p.get("braking_clear75",False),k==2,p)

    def test_fast_overlap_falls_back_if_still_moving(self):
        self.fast_overlap()
        h = self.h
        self.assertEqual(h.client.stops,0)
        for _ in range(3):
            h.t += .09
            h.guard.state(sample(h.t,speed=.4))
            h.guard.tick()
        self.assertEqual(h.client.stops,1)
        self.assertIsNotNone(h.guard.verify)

    def test_one_identity_wait_and_only_fresh_plans_restart(self):
        for reason in ("CONFIRM","REVIEW","IDENTITY_REVIEW","REBOUND"):
            self.hold(reason)
        h=self.h
        self.assertEqual(h.client.stops,1)
        self.assertEqual(sum(e["event"]=="IDENTITY_WAIT" for e in h.events),1)
        h.send(2)
        self.assertEqual(tuple(h.guard.last),(0.,0.,0.))
        h.send(5)
        self.assertGreater(h.guard.last[0],0.)
        self.assertEqual(sum(e["event"]=="IDENTITY_RESUME" for e in h.events),1)

    def test_identity_wait_across_search_and_rebound_keeps_one_stop(self):
        h=self.h
        for why,tid in (("CONFIRM",None),("REVIEW",None),("REBOUND",1)):
            self.hold(why,tid)
        self.assertEqual(h.client.stops,1)
        self.assertIsNotNone(h.guard.wait34)
        self.assertEqual(h.guard.wait34[0],(1,1))
        h.send(2)
        self.assertFalse(h.guard.need_stop)
        h.send(6)
        self.assertGreater(h.guard.last[0],0.)
        self.assertEqual(sum(e["event"]=="IDENTITY_RESUME" for e in h.events),1)

    def test_rebound_on_first_changed_key_does_not_bind_previous_person(self):
        self.hold("REBOUND",17)
        g=self.h.guard
        self.assertFalse(g.active)
        self.assertEqual(g.wait34[0], (1,17))
        self.assertEqual(g.hits,0)
        self.assertFalse(g.need_stop)

    def test_depth_feedback_escalation_survives_handoff(self):
        self.hold("MIXED_DEPTH")
        self.hold("CONFIRM",None)
        self.assertFalse(self.h.guard.need_stop)
        self.assertIsNone(self.h.guard.session)
        self.assertEqual(self.h.client.stops,1)

    def test_wait_cues_are_grouped(self):
        from as2_agent.navigation.field56 import cue
        for group in (("CONFIRM","REVIEW","IDENTITY_REVIEW","REBOUND"),
                      ("LOW_SHARED_SUPPORT","MIXED_DEPTH","WIDE_DEPTH","TWO_LAYERS")):
            tags={cue(dict(state="TRACK",follow6=dict(why=why)),dict(auto_task=1))[0]
                  for why in group}
            self.assertEqual(len(tags),1)

    def test_unconfirmed_zero_escalates_with_actual_depth_reason(self):
        h=self.h
        self.hold("MIXED_DEPTH")
        for _ in range(3):
            h.seq+=1
            h.t+=.1
            h.guard.state(sample(h.t,speed=.19))
            h.guard.view(dict(task=1,track=1,seq=h.seq,stamp=h.seq*10**8,t=h.t-.04,
                              valid=False,cmd=[0.,0.,0.],why="MIXED_DEPTH"))
            h.guard.tick()
        self.assertEqual([e["why"] for e in h.events if e["event"]=="STOP"],["MIXED_DEPTH"])

    def test_depth_flicker_uses_one_acknowledged_hold(self):
        for reason in ("LOW_SHARED_SUPPORT","MIXED_DEPTH","TWO_LAYERS"):
            self.hold(reason)
        self.assertEqual(self.h.client.stops,0)
        self.assertEqual(tuple(self.h.guard.last),(0.,0.,0.))
        self.assertEqual(sum(e["event"]=="SOFT_HOLD" for e in self.h.events),1)
        self.h.send(2)
        self.assertEqual(tuple(self.h.guard.last),(0.,0.,0.))
        self.h.send(2)
        self.assertGreater(self.h.guard.last[0],0.)

    def test_completion_is_distinct_from_timeout(self):
        from as2_agent.navigation.field56 import review
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            events=[dict(event=k,why="BACKUP_COMPLETE",acknowledged=True,t=2.)
                    for k in ("STOP","DISARM")]
            events.append(dict(event="STOP",why="STEP_LIMIT",acknowledged=True,t=3.))
            (path/"drive_events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
            result=review(path)
            self.assertEqual(result["causes"],{"STOP_STEP_LIMIT":1})
            self.assertEqual(result["backup_complete67"],1)

    def test_real_guard_reports_longitudinal_completion(self):
        h=tests58.Checks58()
        h.setUp()
        h.warm()
        for _ in range(30):
            h.feed(run=True)
            if h.guard.last[0]<0:break
        self.assertLess(h.guard.last[0],0.)
        for x in (-.02,-.05,-.08,-.12,-.16,-.188):
            h.feed(x,run=True)
        h.h.t+=.06
        f=sample(h.h.t)
        f["position"]=[-.202,0.,0.]
        h.guard.state(f)
        h.guard.tick()
        self.assertEqual([e["why"] for e in h.h.events if e["event"]=="STOP"][-1],"BACKUP_COMPLETE")

    def test_planner_finishes_before_next_guard_tick(self):
        h=tests58.Checks58()
        h.setUp()
        h.warm()
        for _ in range(30):
            h.feed(run=True)
            if h.guard.last[0]<0:break
        for x in (-.02,-.05,-.08,-.12,-.16,-.188,-.201):
            h.feed(x,run=True)
        self.assertEqual(h.r["nav50"].get("leg62"),1)
        self.assertEqual([e["why"] for e in h.h.events if e["event"]=="STOP"][-1],"BACKUP_COMPLETE")
        self.assertFalse(h.guard.need_stop)

    def test_far_off_axis_detour_checked_independently(self):
        from limits6 import horizon46
        from copy import deepcopy
        p=deepcopy(self.h.guard.frame)
        p["cmd"]=p["checked"]=[.24,0.,.15]
        p["reach"]=horizon46(.24,p["goal"],p["distance"])
        p["corridor38"].update(proposal=p["cmd"],cmd=p["cmd"],scale=1.,off_axis=True,
                               detour63=True,probe_m=p["reach"],width_m=.48,route_width_m=.48)
        self.assertTrue(verified(p))
        self.assertFalse(verified(dict(p,distance=1.3)))
        self.assertFalse(verified(dict(p,corridor38=dict(p["corridor38"],detour63=False))))



class LockedTarget(unittest.TestCase):
    def test_duplicate_with_bystander_preserves_real_masks_and_scores(self):
        from as2_agent.following.person53 import collapse_duplicates
        from follow.vision import Person
        from types import SimpleNamespace
        from vision45 import observe
        masks=np.zeros((4,90,180),bool)
        masks[0,5:80,130:170]=True
        masks[1:3,5:80,10:60]=True
        masks[3,10:60,100:120]=True
        boxes=[(130,5,170,80),(10,5,60,80),(10,5,65,80),(100,10,120,60)]
        feats=np.array([[0.,1.],[1.,0.],[1.,0.],[0.,1.]])
        people=[Person(k,boxes[i],.8,feats[i],masks[i]) for i,k in enumerate((26,25,28))]
        raw=observe(boxes,[.8]*4,feats,masks)
        for q,p in zip(raw["raw"],people):
            q["track_id"]=p.tid
        vision=SimpleNamespace(n_detected=4,overlap_review=raw,scene_masks39=masks,scene_features=feats)
        lock=SimpleNamespace(tid=25)
        kept,view,note=collapse_duplicates(lock,vision,people)
        self.assertEqual([p.tid for p in kept],[26,25])
        self.assertEqual(note["dropped"],[28])
        self.assertEqual(view.n_detected,3)
        np.testing.assert_array_equal(view.scene_masks39,masks[[0,1,3]])
        np.testing.assert_array_equal(view.scene_features,feats[[0,1,3]])
        self.assertEqual(len(vision.overlap_review["raw"]),4)
        masks[2,:,:40]=False
        self.assertIsNone(collapse_duplicates(lock,vision,people)[2])

    def test_two_measured_people_can_cross(self):
        for case in ("behind","foreground","rival","ambiguous","missing","wrong_id"):
            row=self.frame()
            det=row["overlap_review"]["raw"][1]
            det.update(track_id=31,confidence=.87,box=[932,152,1102,584],score=.20,target_cos=.23)
            row["track_ids"].append(31)
            row["identity"]["candidates"].append(dict(id=31,gate="ELIGIBLE",box=det["box"],
                                                       combined_cos=.2))
            row["people39"]["target"].update(x_m=2.4,y_m=.15,hi_m=2.55,lo_m=2.31)
            o=row["people39"]["others"][0]
            o.update(track=31,status="OK",relation="BEHIND",lo_m=3.15,hi_m=3.4,support=120)
            if case=="foreground": o.update(relation="FOREGROUND",lo_m=1.4,hi_m=1.7)
            if case=="rival": det["score"]=.54
            if case=="ambiguous": o.update(relation="UNRESOLVED",lo_m=2.4)
            if case=="missing": o["support"]=3
            if case=="wrong_id": o["track"]=99
            self.check(row,"DISTINCT" if case=="behind" else "TARGET_OVERLAP")

    def test_repeated_submask_does_not_starve_target_depth(self):
        from people39 import review
        target=np.zeros((1080,1920),bool)
        target[150:580,860:1010]=True
        crop=np.zeros_like(target)
        crop[151:330,861:1009]=True
        uv=np.array([[880+i%80,200+i//80] for i in range(200)])
        xyz=np.tile([2.4,.15,0.],(200,1))
        for tracked in (False,True):
            row=self.frame()
            row["identity"]["candidates"][0].update(combined_cos=.91,anchor_cos=.91,recent_cos=.91)
            row["overlap_review"]["raw"][1].update(box=[861,151,1009,330],confidence=.15,
                score=.43,target_cos=.44,track_id=31 if tracked else None)
            review(row,(target,crop),(np.arange(200),xyz,uv,uv),np.arange(200))
            if tracked:
                self.assertEqual(row["people39"]["reason"],"NO_UNIQUE_TARGET")
            else:
                self.assertEqual(row["people39"]["target"]["support"],200)
                self.assertEqual(row["identity_check"],"DISTINCT")

    def test_split_scores_new_image_against_pre_crossing_reference(self):
        from follow.vision import Person
        from unittest.mock import patch
        from vision45 import observe
        for case in ("swap","same","near_tie","depth_jump","stale"):
            h=tests50.VisualTests()
            h.setUp()
            try:
                def frame(i,other_x,scores):
                    a=h.person(309)
                    b=h.person(309,other_x)
                    b.tid=2
                    for person,cos in zip((a,b),scores):
                        person.feat=np.array([cos,np.sqrt(1-cos*cos)])
                    v=h.v
                    v.n_detected=2
                    v.scene_features=np.array([a.feat,b.feat])
                    v.scene_masks39=[a.mask,b.mask]
                    v.overlap_review=observe([a.box,b.box],[.9,.9],v.scene_features,v.scene_masks39)
                    for item,person in zip(v.overlap_review["raw"],(a,b)):
                        item["track_id"]=person.tid
                    row=tests50.case(i)
                    for k in ("x_m","y_m","target_id","state","status"):
                        row.pop(k)
                    row["fresh_reid63"]=case!="stale"
                    h.t.update(row,h.image,v,[a,b],np.empty((0,3)),i*.1)
                    return row
                with patch("depth43.project_pair",return_value=None):
                    frame(2,981,(.91,.1))
                np.testing.assert_array_equal(h.t.lock.recent,[1.,0.])
                scores={"same":(.96,.12),"near_tie":(.90,.91)}.get(case,(.12,.96))
                with patch.object(h.t,"return_depth63",return_value=dict(h.metric,
                            x_m=1.3 if case=="depth_jump" else 3.35)):
                    row=frame(3,1035,scores)
                if case=="swap":
                    self.assertEqual((row["state"],row["target_id"]),("REBOUND",2))
                    self.assertEqual(row["identity"]["reason"],"SPLIT69")
                elif case=="same":
                    self.assertEqual((row["state"],row["target_id"]),("TRACK",1))
                else:
                    self.assertNotEqual(row.get("target_id"),2)
            finally:
                h.doCleanups()

    def frame(self, seq=2):
        box = [860, 150, 1010, 580]
        other = dict(box=[990, 425, 1040, 515], confidence=.18, score=.05, target_cos=.01)
        target = dict(box=box, confidence=.82, track_id=25, target_cos=1., score=.57)
        candidate = dict(id=25, box=box, gate="ELIGIBLE", combined_cos=.57, anchor_cos=.57, recent_cos=.57)
        return dict(state="TRACK", task=1, target_id=25, track_ids=[25], seq=seq, t_s=seq*.1,
            box=box, conf=.82, x_m=2.4, y_m=.15, xy_disagreement_m=.04, status="OK", support=700,
            detector_count=2, identity_check="TARGET_OVERLAP", path=dict(map47=dict(epoch=1)),
            identity=dict(previous_state="TRACK",prior_id=25, reason="ACCEPTED", last_seen_age_s=.1,
                candidates=[candidate],trajectory40=dict(reason="CONTINUOUS",continuation=True,
                track=25,used=True,iou=.91)), overlap_review=dict(raw=[target,other]),
            people39=dict(target=dict(support=700),others=[dict(index=1,
                relation="NO_SEPARATE_DEPTH",status="LOW_COVERAGE")]))

    def check(self, row, expected):
        from as2_agent.perception.edge60 import EdgeReview
        review = EdgeReview()
        review.apply(dict(self.frame(1),identity_check="DISTINCT"))
        review.apply(row)
        self.assertEqual(row["identity_check"],expected)

    def test_lateral_fragment_only(self):
        self.check(self.frame(),"DISTINCT")
        for case in ("foreground","rival","depth","center","gap","epoch","support"):
            row=self.frame()
            other=row["overlap_review"]["raw"][1]
            if case=="foreground": row["people39"]["others"][0]["relation"]="FOREGROUND"
            if case=="rival": other["score"]=.55
            if case=="depth": row["xy_disagreement_m"]=.21
            if case=="center": other["box"]=[900,160,1000,540]
            if case=="gap": row["seq"]=3
            if case=="epoch": row["path"]["map47"]["epoch"]=2
            if case=="support": row["support"]=5
            self.check(row,"TARGET_OVERLAP")

    def extension(self, seq=2):
        row=self.frame(seq)
        row.update(common_fraction=.932, CAD_Z90=dict(status="OK",x_m=2.40),
                   X_TEST=dict(status="OK",x_m=2.43))
        row["people39"]=dict(reason="NO_UNIQUE_TARGET",others=[])
        row["identity"]["candidates"][0].update(anchor_cos=.91,recent_cos=.91,combined_cos=.91)
        target,other=row["overlap_review"]["raw"]
        target["score"]=.91
        other.update(box=[866,151,1009,762],confidence=.2959,score=.60333,target_cos=.63405,
                     mask_iou63=.76368,mask_inside64=.78177)
        return row

    def test_single_weak_extension_of_current_mask(self):
        from as2_agent.perception.edge60 import EdgeReview
        review=EdgeReview()
        review.apply(dict(self.frame(1),identity_check="SINGLE"))
        a,b=self.extension(),self.extension(3)
        review.apply(a)
        review.apply(b)
        self.assertEqual(a["identity_check"],"DISTINCT")
        self.assertEqual(a["edge60"]["duplicates"],[1])
        self.assertEqual(b["identity_check"],"TARGET_OVERLAP")

    def test_extension_cannot_hide_other_person_or_weak_depth(self):
        for case in ("track","rival","mask","depth","foreground","support","gap","changed"):
            row=self.extension()
            q=row["overlap_review"]["raw"][1]
            if case=="track": q["track_id"]=88
            if case=="rival": q["score"]=.88
            if case=="mask": q["mask_iou63"]=.55
            if case=="depth": row["X_TEST"]["x_m"]=1.2
            if case=="foreground": row["people39"]["others"]=[dict(relation="FOREGROUND")]
            if case=="support": row["common_fraction"]=.2
            if case=="gap": row["seq"]=3
            if case=="changed": row["identity"]["trajectory40"]["continuation"]=False
            self.check(row,"TARGET_OVERLAP")

    def test_exclusive_nearer_layer_vetoes_weak_extension(self):
        from people39 import review
        row=self.extension()
        target=np.zeros((1080,1920),np.uint8)
        target[150:580,860:1010]=1
        other=target.copy()
        other[580:760,870:1000]=1
        n=100
        uv=np.array([[900,300]]*70+[[910,650]]*30)
        base=np.zeros((n,3))
        base[:,0]=2.4
        base[70:,0]=1.6
        review(row,[target,other],(np.arange(n),base,uv,uv),np.arange(70))
        self.assertEqual(row["people39"]["extension_nearer75"],30)
        self.check(row,"TARGET_OVERLAP")

    def test_duplicate_requires_same_silhouette(self):
        for mask,expected in ((.95,"DISTINCT"),(.51,"TARGET_OVERLAP")):
            row=self.frame()
            row["people39"]=dict(reason="NO_UNIQUE_TARGET",others=[])
            row["overlap_review"]["raw"][1].update(box=[860,150,1080,580],
                target_cos=.91,score=.58,confidence=.61,mask_iou63=mask,mask_inside64=.96)
            self.check(row,expected)

    def test_separate_depth_behind_requires_exclusive_returns(self):
        for lo,expected in ((4.75,"DISTINCT"),(2.45,"TARGET_OVERLAP")):
            row=self.frame()
            row["people39"]["target"].update(hi_m=2.6)
            row["people39"]["others"][0].update(status="OK",relation="BEHIND",
                                               lo_m=lo,support=140)
            row["overlap_review"]["raw"][1].update(box=[800,220,901,542])
            self.check(row,expected)

    def test_one_weak_view_needs_prediction_and_no_rival(self):
        for score,expected in ((.2,"DISTINCT"),(.39,"TARGET_UNCERTAIN")):
            row=self.frame()
            row.pop("people39")
            row["identity_check"]="TARGET_UNCERTAIN"
            row["identity"]["trajectory40"].update(reason="ONE_WEAK_VIEW",linked46=True,
                                                       memory46=dict(pred_iou=.9))
            row["identity"]["candidates"][0].update(anchor_cos=.43,recent_cos=.43,combined_cos=.43)
            row["overlap_review"]["raw"][0]["score"]=.43
            row["overlap_review"]["raw"][1].update(box=[50,100,170,590],score=score)
            self.check(row,expected)


class LostDoor(unittest.TestCase):
    def start(self):
        from tests57 import scanframe
        search=Search(settings(),step=True)
        row,world=scanframe(10,state="TRACK")
        row.update(status="OK",identity_check="SINGLE",target_id=7,box=[900,100,1080,700],
                   x_m=2.7,y_m=0.,xy_disagreement_m=.03)
        row["nav50"]=dict(mode="DRIVE",passage65=dict(state="PASSAGE_ALIGN",
           waypoints_m=[[.15,0.],[.7,0.],[1.40,0.]],width_m=.65,depth_m=.15,
           heading_rad=0.,normal_rad=0.))
        search.remember(row,dict(valid=True,cmd=[.12,0.,0.],why="NAV_DRIVE",goal=.86))
        return search

    def step(self,search,i,position=0.,yaw=0.,boxes=0,epoch=1,blocked=False):
        from tests57 import scanframe
        from tests65 import scene
        row,world=scanframe(i,yaw,state="LOST")
        row["detector_count"]=boxes
        world.diag["odom30"]=[position,0.,yaw]
        world.diag["map47"]["epoch"]=epoch
        view=scene([(.65,-.4,.85,.4)] if blocked else [],(position,0.,yaw))
        return search.inspect57(row,world,view), row["seek57"]

    def test_door_before_search_until_tail_clear(self):
        search=self.start()
        action,diag=self.step(search,11,yaw=.15)
        self.assertEqual(diag.get("door68"),"ALIGN")
        self.assertLess(action[1][2],0.)
        for i,x in ((12,0.),(65,.62),(98,1.05)):
            action,diag=self.step(search,i,x)
            self.assertEqual(action[0],"BYPASS")
            self.assertEqual(diag["leg_seq"],10)
        action,diag=self.step(search,125,1.32)
        self.assertEqual(diag.get("door68"),"EXIT")
        self.assertNotEqual((action or [None])[0],"BYPASS")

    def test_door_requires_fresh_clear_path(self):
        for kw in (dict(boxes=1),dict(epoch=2),dict(blocked=True)):
            action,diag=self.step(self.start(),11,**kw)
            self.assertNotEqual((action or [None])[0],"BYPASS")


class BlockedCenter(unittest.TestCase):
    def setUp(self):
        from as2_agent.following.follow56 import Follow
        self.controller=Follow(settings(),.86)
        self.search=Search(settings(),step=True)

    def frame(self,i,x=0.,front=True,weak=False,eligible=True):
        from path6 import MID
        r,g=tests58.row(i,x,blocked=False,weak=weak)
        r.update(status="EDGE_CROP",box=[0,0,194,684],conf=.85,
                 aim44=dict(source="TORSO",clipped=True,ray_deg=53.6,u=72.))
        if not eligible:
            r["identity_check"]="TARGET_OVERLAP"
        for key in ("range_m","x_m","y_m","bearing_deg","support","xy_disagreement_m"):
            r.pop(key,None)
        if front:
            cells=[[8,2]]
            g.occupied[MID+8,MID+2]=True
            r["map17"]["occ"]=cells
            g.diag["evidence19"].update(confirmed=cells,clusters=[dict(
                decision="CONFIRMED",points=200,count=10,cells=cells,
                centre_mm=[400,100,300],kind42="BULK",sign=1)])
        p=self.controller.step(r,g,search=self.search)
        self.search.remember(r,p)
        p["t"]=r["t_s"]
        return r,p

    def test_blocked_center_maps_one_leg_then_rechecks(self):
        from copy import deepcopy
        for i in range(1,5):
            r,p=self.frame(i)
        self.assertEqual(p["why"],"BACKUP57",r["nav50"].get("attempt60"))
        self.assertTrue(verified(p,auto_search=True))
        self.assertFalse(verified(p,auto_search=False))
        self.assertNotIn("distance",p)
        self.assertEqual(p["proof57"]["remaining"],.2)
        leg=p["proof57"]["leg_seq"]
        for key in ("center_retreat","trail58","bearing_deg"):
            bad=deepcopy(p)
            bad["proof57"].pop(key)
            self.assertFalse(verified(bad,auto_search=True))
        r,p=self.frame(5,-.10,front=False)
        self.assertEqual(p["why"],"BACKUP57")
        self.assertEqual(p["proof57"]["leg_seq"],leg)
        self.assertAlmostEqual(p["proof57"]["remaining"],.10)
        self.assertTrue(verified(p,auto_search=True))
        r,p=self.frame(6,-.20,front=False)
        self.assertEqual(p["completed_leg67"],leg)
        self.assertEqual(p["why"],"CENTER57")
        r,p=self.frame(7,-.20,front=False)
        self.assertEqual(p["why"],"CENTER57")
        self.assertNotIn("rear58",r)

    def test_no_blind_or_unrequested_retreat(self):
        for kwargs in (dict(eligible=False),dict(weak=True),dict()):
            self.setUp()
            self.search.step=bool(kwargs)
            for i in range(1,5):
                r,p=self.frame(i,**kwargs)
            self.assertFalse(p["valid"])
            if kwargs.get("weak"):
                self.assertEqual(r["rear58"]["reason"],"REAR_WEAK")
            else:
                self.assertNotIn("rear58",r)

    def test_new_leg_needs_new_map_after_blocked_turn(self):
        for i in range(1,5):
            r,p=self.frame(i)
        leg=p["proof57"]["leg_seq"]
        r,p=self.frame(5,-.20)
        self.assertEqual(p["completed_leg67"],leg)
        self.assertFalse(p["valid"])
        r,p=self.frame(6,-.20,weak=True)
        self.assertFalse(p["valid"])
        self.assertEqual(r["rear58"]["reason"],"REAR_WEAK")
        r,p=self.frame(7,-.20)
        self.assertTrue(verified(p,auto_search=True))
        self.assertEqual(p["proof57"]["leg_seq"],7)
        self.assertEqual(p["proof57"]["trail58"]["coverage_seq63"],7)

    def test_coarse_collision_can_recenter_without_reversing(self):
        from unittest.mock import patch
        with patch('as2_agent.navigation.recovery57.assess',return_value="COLLISION"),patch(
                'as2_agent.navigation.recovery57.precise_scan',return_value=True):
            r,p=self.frame(1,front=False)
        self.assertEqual(p["cmd"],[0.,0.,.20])
        self.assertTrue(verified(p,auto_search=True))
        self.assertNotIn("rear58",r)

    def test_guard_switches_from_scan_to_retreat_then_center(self):
        from tests63 import LostRetreat63
        harness=LostRetreat63()
        harness.setUp()
        guard=harness.h.guard
        def crop(row):
            row.update(status="EDGE_CROP",box=[0,0,194,684],conf=.85,
                       aim44=dict(source="TORSO",clipped=True,ray_deg=53.6,u=72.))
            for key in ("range_m","x_m","y_m","bearing_deg","support","xy_disagreement_m"):
                row.pop(key,None)
        for _ in range(18):
            harness.frame(obstacle=None,run=True)
        x=0.
        for _ in range(40):
            harness.frame(x,obstacle=.40,run=True,found=True,lateral=2,visual=crop)
            self.assertLessEqual(guard.last[0],0.)
            x+=.1*guard.last[0]
            if x<-.19 and guard.last[2]>0:
                break
        self.assertAlmostEqual(x,-.20,delta=.005)
        self.assertGreater(guard.last[2],0.)
        events=[e["event"] for e in harness.h.events]
        self.assertIn("BACKUP_COMPLETE",events)
        self.assertNotIn("BACKUP_INTERRUPTED",events)


class OccludedDepth(unittest.TestCase):
    def test_stationary_target_recovered_on_next_scan(self):
        from as2_agent.following.person53 import Target
        from unittest.mock import patch
        from types import SimpleNamespace
        person = tests50.VisualTests().person(309)
        tracker = Target(settings(),"follow",client=object())
        tracker.lock._new(person,0.)
        camera = SimpleNamespace(n_detected=1,overlap_review=None)
        image = np.ones((1080,1920,3),np.uint8)
        depth = np.r_[np.linspace(1.98,2.12,300),np.full(200,3.75)]
        points = np.c_[depth,0*depth,0*depth]
        uv = np.c_[np.full(len(depth),980),320+np.arange(len(depth))%130]
        alt = uv.copy()
        uv[300:,0] = 1025
        with patch("depth43.project_pair",return_value=(np.arange(len(depth)),points,uv,alt)):
            for i,expected in [(1,"MIXED_DEPTH"),(2,"OK"),(3,"OK"),(5,"MIXED_DEPTH"),(6,"OK")]:
                row = tests50.case(i)
                for key in ("target_id","x_m","y_m","status","state"):
                    row.pop(key)
                tracker.update(row,image,camera,[person],points,.1*i)
                self.assertEqual(row["status"],expected)
                if expected=="OK":
                    self.assertAlmostEqual(row["range_m"],2.05)
                else:
                    self.assertNotIn("range_m",row)

    def test_distinct_background_requires_fresh_shared_foreground(self):
        from depth43 import estimate
        mask = np.zeros((1080,1920),np.uint8)
        mask[5:680,160:455] = 1
        # One clean view, the other sees 40% background (frames 631-681).
        r = np.r_[np.linspace(1.96,2.10,300),np.full(200,3.75)]
        points = np.c_[r,0*r,0*r]
        uv = np.c_[np.full(len(r),340),180+np.arange(len(r))%270]
        alt = uv.copy()
        uv[180:,0] = 430
        uv[300:,0] = 470
        def metric(prior,reverse=False):
            pair = np.arange(len(r)),points,*( (alt,uv) if reverse else (uv,alt) )
            return estimate(None,mask,prior37=prior,projected39=pair)
        for reverse in (False,True):
            seed = metric(None,reverse)[0]
            self.assertEqual(seed["status"],"MIXED_DEPTH")
            self.assertEqual(seed.get("review37"),"SEED_ONLY")
            for prior in ((2.,0.,.1),(2.,0.,.4),(3.,0.,.1)):
                row,ids,_ = metric(prior,reverse)
                if prior == (2.,0.,.1):
                    self.assertEqual(row["status"],"OK")
                    np.testing.assert_array_equal(ids,np.arange(180))
                else:
                    self.assertNotEqual(row["status"],"OK")
        points[300:,0] = 1.1
        self.assertNotEqual(metric((2.,0.,.1))[0]["status"],"OK")

    def test_low_side_coverage_can_only_recenter(self):
        from tests63 import Interruptions63
        def turn(distance,blocked=False):
            return Interruptions63().edge("LOW_COVERAGE", blocked=blocked,
                CAD_Z90=dict(status="LOW_COVERAGE",front44=1.07,nearest_m=distance),
                X_TEST=dict(status="TWO_LAYERS",front44=1.06,nearest_m=1.56,nearer37=False))
        packet = turn(1.55)
        self.assertEqual(packet["cmd"],[0.,0.,.2])
        self.assertTrue(verified(packet,auto_search=True))
        self.assertFalse(turn(1.1)["valid"])
        self.assertFalse(turn(1.55,True)["valid"])


class PassageWidths(unittest.TestCase):
    def test_sub_body_grid_opening_never_becomes_a_route_candidate(self):
        from tests65 import scene,door
        from as2_agent.navigation.passage65 import openings
        from as2_agent.navigation.passage_control65 import PassageController
        ctrl = PassageController()
        target = np.array([3.,0.])
        view = scene(door(.4))
        gaps = ctrl.nearby_gaps(view,target)
        self.assertFalse(gaps)
        self.assertFalse(openings(view,target,minimum=.35))
        out = {}
        self.assertIsNone(ctrl.narrow_gap(view,np.zeros(3),target,out,.1,np.zeros(2),.1,None,gaps))
        self.assertNotIn("envelope68",out)
        self.assertIsNone(ctrl.narrow)
        self.assertFalse(ctrl.nearby_gaps(scene(door(.32)),target))

    def test_refine_a_marginal_arc_to_fit_the_full_body(self):
        from unittest.mock import patch
        from tests65 import scene,door
        from as2_agent.navigation.passage_control65 import PassageController
        from as2_agent.navigation.grid50 import Scene
        from as2_agent.navigation.lattice50 import sweep,corridor56
        target = np.array([3.,0.])
        orig = scene(door(.45))
        for sign in (1,-1):
            pose = np.array([0.,0.,sign*.14])
            view = Scene(orig.occ,orig.known,pose[2],np.array([0.,-sign*.07]))
            ctrl = PassageController()
            out = {}
            with patch('as2_agent.navigation.lattice50.sweep',wraps=sweep) as checks:
                fit = ctrl.narrow_gap(view,pose,target,out,.1,np.zeros(2),.1,None,
                                      ctrl.nearby_gaps(view,target))
            self.assertTrue(checks.called)
            self.assertTrue(all(c.kwargs["half_width"]>=.19 for c in checks.call_args_list))
            self.assertIsNotNone(fit)
            path,width,yaw = fit
            self.assertLess(yaw*sign,0)
            self.assertGreaterEqual(width,.38)
            self.assertEqual(out["envelope68"],.38)
            self.assertEqual(sweep(view,path,True,rear_ground=False,half_width=.19),"CLEAR")
            self.assertGreaterEqual(corridor56(view,path),.38)

    def test_continuous_turn_until_tail_clears(self):
        from tests65 import scene,door
        from as2_agent.navigation.nav50 import Local
        from as2_agent.navigation.grid50 import Scene,rot,rounded,D,M,N
        cells = np.argwhere(scene(door(.45)).occ)-M
        cells = cells[(abs(cells)<M).all(axis=1)]
        for yaw in (.11,-.11):
            pose=np.array([0.,0.,yaw])
            local=Local()
            twist=np.zeros(3)
            stages=set()
            for i in range(165):
                shift=rounded(pose[:2])
                occ=np.zeros((N,N),bool)
                occ[tuple((cells-shift+M).T)]=True
                s=Scene(occ,np.ones_like(occ),pose[2],shift*D-pose[:2])
                out=local.decide(s,pose,i*.1,np.array([3.,0.])-pose[:2],np.zeros(2),
                                 np.empty((0,2)),twist)
                if (out.get("passage65") or {}).get("state")=="PASSAGE_EXIT":
                    break
                twist=np.array(out["cmd"])
                stages.add(out["result"])
                self.assertGreater(twist[0],0.)
                self.assertGreaterEqual(out["width56_m"],.38)
                pose[:2] += rot(pose[2])[:,0]*twist[0]*.1
                pose[2] += twist[2]*.1
            else:
                self.fail("tail never cleared the door")
            self.assertEqual(stages,{"NARROW_ARC","NARROW_STRAIGHT"})
            self.assertGreater(pose[0],1.65)

    def test_narrow_arc_both_directions_and_live_veto(self):
        from tests65 import scene,door
        from as2_agent.navigation.nav50 import Local
        from path6 import N,MID
        for yaw in (.25,-.25):
            pose=np.array([0.,0.,yaw])
            s=scene(door(.45),pose)
            def step():
                return Local().decide(s,pose,.1,np.array([3.,0.]),np.zeros(2),
                                      np.empty((0,2)),np.zeros(3))
            out=step()
            self.assertEqual(out.get("result"),"NARROW_ARC")
            self.assertEqual(out["envelope68"],.38)
            self.assertGreater(out["cmd"][0],0)
            self.assertLess(out["cmd"][2]*yaw,0)
            from unittest.mock import patch
            from as2_agent.following.follow56 import Follow
            from copy import deepcopy
            row,world=tests58.row(1,blocked=False)
            world.floor[:]=True
            s.bind_scan(world)
            controller=Follow(settings(),.86)
            controller.nav.scene56=s
            out["selected53"]=row["target_id"]
            with patch.object(controller.nav,"step",return_value=out):
                packet=controller.step(row,world)
            packet["t"]=row["t_s"]
            self.assertTrue(verified(packet))
            for width,allowed in ((.38,True),(.3799,False)):
                trial=deepcopy(packet)
                trial["corridor38"]["width_m"]=width
                self.assertEqual(verified(trial),allowed)
            packet["corridor38"].pop("curvature68")
            self.assertFalse(verified(packet))
            s.warning63=np.zeros((N,N),bool)
            s.occupied63=np.zeros_like(s.warning63)
            s.warning63[MID+19,MID]=True
            self.assertNotIn("envelope68",step())

    def test_narrow_ends_after_rear_clears(self):
        from as2_agent.navigation.nav50 import Local
        from tests65 import scene,door
        from as2_agent.navigation.grid50 import Scene
        local=Local()
        seen=False
        for i in range(37):
            x=.05*i
            pose=np.array([x,0.,0.])
            base=scene(door(.45),pose)
            s=Scene(base.occ,base.known,offset=np.array([0.,.02]))
            out=local.decide(s,pose,i*.1,np.array([3.-x,0.]),np.zeros(2),
                             np.empty((0,2)),np.zeros(3))
            if x < 1.65:
                self.assertEqual(out.get("envelope68"),.38,x)
                self.assertEqual(type(out["cmd"][0]),float)
                seen |= out["passage65"]["state"]=="PASSAGE_CROSSING"
        self.assertTrue(seen)
        self.assertNotIn("envelope68",out)

    def test_body_to_drive_proof_and_lost_handoff(self):
        from tests65 import door,scene
        from tests57 import scanframe
        from as2_agent.navigation.grid50 import Scene
        from as2_agent.following.follow56 import Follow
        from as2_agent.navigation.nav50 import Local
        from unittest.mock import patch
        from copy import deepcopy
        from path6 import MID
        f=Follow(settings(),.86)
        search=Search(settings(),step=True)
        local=Local()
        for i in range(1,9):
            lost=i>=7
            row,world=scanframe(i,state="LOST") if lost else tests58.row(i,blocked=False)
            world.floor[:]=True
            view=scene(door(.45),(.3,0.,0.))
            s=Scene(view.occ,view.known,offset=np.array([0.,.02]))
            s.bind_scan(world)
            if i==8:
                world.occupied[MID+10,MID]=True
            f.nav.scene56=s
            if lost:
                self.assertEqual(search.clear_door_front(row,s,world),i==7)
                nav=dict(mode="NO_FIX",cmd=[0.,0.,0.],selected53=None)
            else:
                nav=local.decide(s,np.zeros(3),.1*i,np.array([2.55,0.]),np.zeros(2),
                                 np.empty((0,2)),np.zeros(3))
                nav["selected53"]=row["target_id"]
            with patch.object(f.nav,"step",return_value=nav):
                packet=f.step(row,world,search=search)
            search.remember(row,packet)
            packet["t"]=row["t_s"]
            if i==8:
                self.assertLessEqual(packet["cmd"][0],0.)
            elif i>=4:
                self.assertEqual(packet["why"],"BYPASS57" if lost else "NAV_DRIVE",packet)
                self.assertTrue(verified(packet,auto_search=True))
                proof="proof57" if lost else "corridor38"
                self.assertEqual(packet[proof]["envelope68"],.38)
                forged=deepcopy(packet)
                forged[proof].pop("envelope68")
                self.assertFalse(verified(forged,auto_search=True))
                forged=deepcopy(packet)
                forged[proof]["opening68"]=.74
                self.assertFalse(verified(forged,auto_search=True))

    def test_narrow_only_on_verified_straight_passage(self):
        from as2_agent.navigation.nav50 import Local
        from tests65 import door,scene
        from as2_agent.navigation.lattice50 import sweep
        from as2_agent.navigation.recovery57 import straight
        from as2_agent.navigation.grid50 import Scene
        def shifted(boxes):
            view=scene(boxes)
            return Scene(view.occ,view.known,offset=np.array([0.,.02]))
        def step(view):
            return Local().decide(view,np.zeros(3),.1,np.array([3.,0.]),np.zeros(2),
                                  np.empty((0,2)),np.zeros(3))
        s=shifted(door(.45))
        self.assertEqual(sweep(s,straight(s,1.5)),"COLLISION")
        out=step(s)
        self.assertEqual(out.get("envelope68"),.38)
        self.assertEqual(out["cmd"][1:],[0.,0.])
        self.assertGreater(out["cmd"][0],0.)
        for boxes in (door(.45)[:1],door(.4),door(.7),door(.45)+[(.8,-.1,.9,.1)]):
            self.assertNotIn("envelope68",step(shifted(boxes)))

    def test_narrow_candidate_is_not_motion_permission(self):
        from tests65 import scene,door
        from as2_agent.navigation.passage65 import openings
        from as2_agent.navigation.passage_plan65 import connect
        view=scene([(1.,.25,1.25,1.4),(1.,-1.4,1.25,-.20)])
        target=np.array([3.,0.])
        candidates=openings(view,target,minimum=.38)
        self.assertTrue(candidates)
        self.assertAlmostEqual(candidates[0].width,.40)
        self.assertIsNone(connect(view,candidates[0],target))

    def test_entry_turn_away_from_person_needs_a_reason(self):
        from tests65 import scene
        from as2_agent.navigation.passage_control65 import PassageController
        from as2_agent.navigation.passage_plan65 import Crossing
        view=scene([])
        view.hits=np.array([[.8,-.255]])
        guide=PassageController()
        guide.world=Crossing(np.array([[.3,.16],[.8,0.],[1.55,-.24]]),-.31,-.31,.52,.2)
        guide.approach=True
        output={}
        turn,_=guide.guide(view,np.zeros(3),np.array([2.5,-.2]),output)
        self.assertAlmostEqual(turn,0.)
        self.assertFalse(guide.approach)

    def test_comparison_is_geometry_only(self):
        from as2_agent.app.run50 import compare_door
        from tests65 import scene
        from as2_agent.navigation.grid50 import PASSAGE
        s=scene([])
        s.hits=np.array([[.7,.23],[.7,-.23]])
        door=dict(center_m=[.7,0.],heading_rad=0.,depth_m=.1)
        self.assertEqual(compare_door(s,door)["fits_mm"],[380])
        self.assertEqual(PASSAGE,.42)
        s.hits=np.vstack((s.hits,[.8,0.]))
        self.assertEqual(compare_door(s,door)["fits_mm"],[])

if __name__=="__main__":
    unittest.main()
