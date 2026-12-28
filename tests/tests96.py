"""Atlas preview regression checks. No SDK, sensor or model needed."""
from concurrent.futures import Future
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/"core"),str(Path(__file__).resolve().parents[1])]
from as2_agent.localization import tracking96 as tr
from as2_agent.localization import zone96 as z
from as2_agent.localization import references95 as refs


class Atlas(unittest.TestCase):
    def test_fast_seed_needs_same_reference_different_frames_and_no_rival(self):
        pose=np.array([1.,2.,.1])
        rows=[(-4,0,pose),(-4,1,pose)]
        self.assertIsNone(z.fast_seed([rows[0],rows[0]]))
        self.assertIsNone(z.fast_seed([rows[0],(-2,1,pose)]))
        self.assertIsNone(z.fast_seed(rows+[(-2,2,pose+1)]))
        np.testing.assert_allclose(z.fast_seed(rows),pose)

    def test_partial_reference_can_only_request_full_atlas_review(self):
        bank=SimpleNamespace(seq=[-2],views=[dict(excluded=[])],poses=[np.zeros(3)])
        pose=np.array([1.,2.,.1])
        frames=[dict() for _ in range(3)]
        def candidate(ref,query,tree,row,*,proposal):
            self.assertTrue(proposal)
            row.update(proposal=pose.tolist(),support=query,margin=.11,
                       visible=500,bands=[.72,.70,.54],unique_voxels=180)
        with patch.object(z,"load_ref"),patch.object(z,"scan_tree",return_value=SimpleNamespace(n=500)),\
                patch.object(z.fusion,"wide_fit",side_effect=candidate),\
                patch.object(z.lidar,"index_for"),patch.object(tr,"verify_scans",return_value=None) as review:
            self.assertIsNone(z.quick_zone(None,{},bank,frames,[.649,.64,.68],[0],{})[0])
            review.assert_not_called()
            self.assertIsNone(z.quick_zone(None,{},bank,frames,[.65,.68,.64],[0],{})[0])
            review.assert_called_once()
            self.assertIs(review.call_args.args[1],frames)
            review.return_value=pose
            np.testing.assert_allclose(z.quick_zone(None,{},bank,frames,[.68]*3,[0],{})[0],pose)

    def test_single_reference_needs_three_independent_frames(self):
        p = np.array([1.,2.,3.])
        rows = [(1,f,p) for f in range(3)]
        self.assertEqual(z.decide(rows)[1],"SINGLE_REFERENCE")
        self.assertIsNone(z.decide(rows[:2]+[rows[0]])[0])
        self.assertIsNone(z.decide(rows[:2]+[(1,2,p+1)])[0])
        self.assertEqual(z.decide(rows+[(2,f,p+.01) for f in range(3)])[1],"MULTI_REFERENCE")

    def test_repeatable_rival_not_outvoted(self):
        rows = [(1,f,np.zeros(3)) for f in range(3)]
        rows.append((2,0,np.ones(3)))
        self.assertEqual(z.decide(rows)[1],"SINGLE_REFERENCE")
        self.assertEqual(z.decide(rows+[(3,1,np.ones(3))])[1],"AMBIGUOUS_POSE")

    def test_region_only_uses_curated_keys_from_same_atlas(self):
        meta=dict(revision="A",places91=dict(sha256="P"),fusion92=dict(sha256="F"))
        with TemporaryDirectory() as tmp,patch.object(refs,"HOME",Path(tmp)):
            out=refs.directory(meta)
            out.mkdir()
            data=dict(atlas=refs.key(meta),views=[dict(zone="CART",seq=-2),dict(zone="ROBOT",seq=4),
                                                dict(zone="CART",pose=[1,2,3])])
            (out/"curated.json").write_text(json.dumps(data))
            self.assertEqual(z.semantic_ids(meta,"CART"),{-2})
            data["atlas"]["revision"]="B"
            (out/"curated.json").write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                z.semantic_ids(meta,"CART")

    def test_no_chain_via_a_linked_view_or_old_capture(self):
        meta=dict(revision="A",places91=dict(sha256="P"),fusion92=dict(sha256="F"))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out/"query_center"
            path.mkdir()
            d = dict(atlas=refs.key(meta),station="CART-C",pose=[1,2,3],
                     captured_at="2026-12-24T10:00:00",reason="LINKED_ONLY")
            (path/"station.json").write_text(json.dumps(d))
            (path/"review96.json").write_text(json.dumps(d))
            self.assertIsNone(refs.latest_center(out,meta,"CART","2026-12-24T10:02:00"))
            d["reason"]="SINGLE_REFERENCE"
            (path/"review96.json").write_text(json.dumps(d))
            self.assertIsNone(refs.latest_center(out,meta,"CART","2026-12-24T11:02:00"))
            self.assertEqual(refs.latest_center(out,meta,"CART","2026-12-24T10:02:00")[0],path)

    def test_bridge_rechecks_even_the_unmatched_scan(self):
        zero = np.zeros(3)
        with patch.object(z,"features",return_value=dict(cloud=[])),patch.object(z,"scan_tree"),\
             patch.object(z,"image_fit",side_effect=[zero,None,zero]),\
             patch.object(z.fusion,"coarse_fit",return_value=zero),\
             patch.object(z.fusion,"verify_wide",side_effect=[zero,None,zero]):
            self.assertIsNone(z.bridge({},[{}]*3,zero)[0])

    def test_global_cannot_override_a_visual_conflict(self):
        meta=dict(fusion92={})
        base=dict(pose=None,fusion92=dict(reason="NO_CONSENSUS"),
                  results=[dict(visual=dict(pose=[1.,0.,0.]))])
        with patch.object(z.place91,"load"),patch.object(z,"features"),\
             patch.object(z.fusion,"visual_rank",return_value=[]),\
             patch.object(z,"verify",return_value=(np.zeros(3),dict(reason="SINGLE_REFERENCE"))):
            self.assertIsNone(z.global_retry(None,[{}]*3,meta,base)[0])
            self.assertEqual(base["localization96"]["reason"],"POSE_CONFLICT")

    def test_rotation_and_expiry(self):
        tracker = tr.Predictor()
        tracker.anchor(0,1.,[0,0,0],[1,1,math.pi/2])
        np.testing.assert_allclose(tracker.predict(0,1.3,[.25,0,0]),[1,1.25,math.pi/2])
        self.assertIsNone(tracker.predict(0,2.6,[.25,0,0]))
        tracker.anchor(0,3.,[0,0,0],[0,0,0])
        self.assertIsNone(tracker.predict(1,3.1,[0,0,0]))

    def test_missing_neighbors_do_not_bias_depth_toward_first_return(self):
        frame = dict(points=[])
        pixel = np.array([[0.,0.],[1.,0.],[2.,0.]])
        points = np.array([[1.,0.,0.],[1.04,0.,0.],[1.05,0.,0.]])
        with patch.object(tr.m,"project_pair",return_value=(None,points,pixel,None)):
            ids,xyz=z.visual96.depth(frame,np.array([[0.,0.],[100.,0.]]))
        np.testing.assert_array_equal(ids,[0])
        self.assertAlmostEqual(xyz[0,0],1.04)

    def test_transferred_view_requires_two_reciprocal_matches(self):
        rng = np.random.default_rng(3)
        cloud = rng.uniform([1,-1,.4],[3,1,1.8],(600,3))
        view=dict(cloud=cloud,excluded=[])
        origin = np.zeros(3)
        first = (1,origin,view,tr.cKDTree(cloud))
        other = (2,origin,view,tr.cKDTree(cloud))
        self.assertIsNone(tr.LocalMap.route_fit(cloud,[],origin,[first])[0])
        self.assertEqual(tr.LocalMap.route_fit(cloud,[],origin,[first,other])[1],"ROUTE_ICP")

    def test_preview_only(self):
        from as2_agent.app import preview50
        args=["preview50","--preview","--mission","station","--station-mode","track",
              "--command","TRACK","--map-name","lab","--auto-search","--search-step"]
        with patch.object(sys,"argv",args),patch.object(sys.stdin,"isatty",return_value=True):
            self.assertFalse(preview50.parse().live)
            args[1:2]=["--live","--auto-follow"]
            with patch("sys.stderr"),self.assertRaises(SystemExit):
                preview50.parse()


class Continuous(unittest.TestCase):
    def setUp(self):
        self.pool = Mock()
        self.future = Future()
        self.pool.submit.return_value = self.future
        with TemporaryDirectory() as tmp,patch.object(tr.m,"load"),patch.object(tr,"LocalMap"),\
                patch.object(z,"semantic_ids",return_value={-1}):
            (Path(tmp)/"survey.json").write_text('{"revision":"r","fusion92":{}}')
            self.tracker = tr.Online(Path(tmp),"CART",self.pool)
        for i in range(3):
            self.send(i)
        self.assertEqual(self.pool.submit.call_count,1)

    def send(self,i,x=0.,speed=0.,epoch=1,yaw=0.):
        t = i*.1
        r = dict(t_s=t,gap_ms=1)
        g = SimpleNamespace(diag=dict(state_t=t,scan_ns=i*100000000,odom30=[x,0,yaw],
                                      registered=True,map47=dict(epoch=epoch)),twist=[speed,0,0])
        self.tracker.feed(r,g,(b"jpeg",np.zeros((5,3))))
        return r["tracking96"]

    def test_repeated_misses_hold_and_recover_at_scan_time(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.pool.submit.side_effect=lambda *args:Future()
        for i in range(4,21):
            if self.tracker.pending:
                self.tracker.pending[0].set_result((None,"LOW_SUPPORT"))
            out=self.send(i,(i-3)*.01,.1)
        self.assertEqual(out["phase"],"ODOM_HOLD")
        self.assertAlmostEqual(out["pose"][0],.17)
        self.assertEqual(out["reason"],"LOW_SUPPORT")
        self.assertGreater(out["counts"]["misses"],2)
        self.tracker.pending[0].set_result((np.array([.19,0,0]),"MAP_ICP"))
        out=self.send(21,.18,.1)
        self.assertEqual(out["phase"],"MAP_ICP")
        self.assertAlmostEqual(out["pose"][0],.20)
        self.assertAlmostEqual(out["path_m"],.01)
        self.assertAlmostEqual(out["fix_age_s"],.1)

    def test_held_pose_expires_even_if_pending(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        delayed=self.pool.submit.return_value=Future()
        for i in range(4,53):
            self.assertIsNotNone(self.send(i)["pose"])
        self.assertEqual(self.send(53)["reason"],"STALE_FIX")
        delayed.set_result((np.zeros(3),"MAP_ICP"))
        self.assertEqual(self.send(54)["phase"],"SAMPLING")

    def test_returning_to_start_still_consumes_distance(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.pool.submit.return_value=Future()
        for i in range(1,21):
            out=self.send(3+i,.051*min(i,20-i),.51)
        self.assertIsNone(out["pose"])
        self.assertEqual(out["reason"],"ODOM_DISTANCE")
        self.assertAlmostEqual(out["path_m"],1.02)

    def test_turn_budget_counts_both_directions(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.pool.submit.return_value=Future()
        for i in range(1,17):
            out=self.send(3+i,yaw=.051*min(i,16-i))
        self.assertIsNone(out["pose"])
        self.assertEqual(out["reason"],"ODOM_TURN")

    def test_conflict_never_coasts(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.pool.submit.return_value=Future()
        self.send(4)
        self.pool.submit.return_value.set_result((None,"CONFLICT"))
        self.assertEqual(self.send(5)["reason"],"CONFLICT")
        self.assertIsNone(self.tracker.predictor.fix)

    def test_retry_and_invalidated_worker_are_not_wait_still(self):
        self.future.set_result((None,"NO_CONSENSUS"))
        self.assertEqual(self.send(3)["phase"],"NO_MATCH")
        self.assertEqual(self.send(4)["phase"],"RETRY_DELAY")
        self.assertEqual(self.send(5,speed=.2)["phase"],"WAIT_STILL")
        remote=self.tracker.global_pool=Mock()
        remote.submit.return_value=Future()
        for i in range(6,28):
            out=self.send(i)
        self.assertEqual(out["phase"],"LOCATING")
        self.assertIs(remote.submit.call_args.args[0],tr.locate_burst)
        self.assertEqual(self.send(28,speed=.2)["phase"],"LOCATING_MOVED")
        self.assertEqual(self.send(29)["phase"],"LOCATING_MOVED")
        remote.submit.return_value.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.assertEqual(self.send(30)["counts"]["discarded"],1)

    def test_retry_can_start_after_three_tenths(self):
        self.future.set_result((None,"NO_CONSENSUS"))
        self.assertEqual(self.send(3)["phase"],"NO_MATCH")
        self.assertEqual(self.send(4)["phase"],"RETRY_DELAY")
        self.assertEqual(self.send(6)["phase"],"SAMPLING")

    def test_moved_match_near_deadline_gets_complete_recheck(self):
        for i in range(3,102):
            self.send(i,.01,.1)
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.assertEqual(self.send(102,.02,.1)["phase"],"RECOVERING")
        self.pool.submit.return_value=Future()
        for i in range(103,106):
            self.assertEqual(self.send(i,.03,.1)["phase"],"RECOVERING")
        self.assertIs(self.pool.submit.call_args.args[0],tr.recover_burst)
        np.testing.assert_allclose(self.pool.submit.call_args.args[-2],[.03,0,0])

    def test_align_to_lidar_instead_of_inference_finish(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.pool.submit.return_value=Future()
        def state(t):
            return dict(t=t,error=0,mode=3,speed=.1,vz=0.,yaw=0.,gyro=0.,heading=0.,
                        roll=0.,pitch=0.,qnorm=1.,position=[(t-.3)*.1,0,0],velocity=[.1,0,0])
        history=[state(.35),state(.40),state(.45),state(.80)]
        r=dict(t_s=.4,survey_rx=.407,gap_ms=1)
        g=SimpleNamespace(diag=dict(state_t=.80,scan_ns=400000000,odom30=[.05,0,0],
            registered=True,map47=dict(epoch=1)),twist=[.1,0,0])
        self.tracker.feed(r,g,(b"jpeg",np.zeros((5,3))),history)
        self.assertAlmostEqual(r["tracking96"]["pose"][0],.01)
        self.assertEqual(r["tracking96"]["state_skew_ms"],-7)
        self.assertIsNone(tr.aligned_state(history,1.))
        history[1]["error"]=1
        self.assertIsNone(tr.aligned_state(history,.407))

    def test_failed_query_can_replay_original_masks(self):
        import cv2
        jpeg=cv2.imencode(".jpg",np.zeros((20,20,3),np.uint8))[1].tobytes()
        frames=[dict(jpeg=jpeg,seq=i,stamp_ns=10+i,gap_ms=5,points=np.full((4,3),i),
                     excluded=[[1,2,3,4]],odom=np.zeros(3)) for i in range(3)]
        with TemporaryDirectory() as tmp,patch.object(tr,"reference",return_value=([],{})),\
                patch.object(z,"localize",return_value=(None,dict(localization96=dict(reason="NO_CONSENSUS")))):
            self.assertEqual(tr.locate_burst(None,"r",Path(tmp),frames,"CART"),(None,"NO_CONSENSUS"))
            dest=Path(tmp)/"query_2"
            recovered=tr.m.replay_pairs(dest,"r")
            self.assertEqual((dest/"frame_1.jpg").read_bytes(),jpeg)
            self.assertEqual(recovered[0]["excluded"],frames[0]["excluded"])
            np.testing.assert_array_equal(recovered[2]["points"],frames[2]["points"])
            with self.assertRaises(ValueError):
                tr.m.replay_pairs(dest,"wrong")

    @staticmethod
    def feedback(t,x=0.):
        return dict(t=t,source_ns=round(t*1e9),error=0,mode=3,speed=0.,vz=0.,
                    yaw=0.,gyro=0.,heading=0.,roll=0.,pitch=0.,qnorm=1.,
                    position=[x,0,0],velocity=[0.,0.,0.])

    def test_gap_limits_on_both_clocks_only_for_recovery(self):
        from as2_agent.inspection.station85 import feedback_chain
        rows=[self.feedback(1.),self.feedback(1.5,.03)]
        self.assertTrue(tr.gap_seed(rows,1.,1.5,{}))
        self.assertFalse(feedback_chain(rows,[0,0,0],[.03,0,0]))
        rows[-1]["source_ns"]+=1
        self.assertFalse(tr.gap_seed(rows,1.,1.5,{}))
        rows[-1].update(source_ns=1500000000,t=1.501)
        self.assertFalse(tr.gap_seed(rows,1.,1.501,{}))
        rows[-1].update(t=1.5,position=[3.,0,0])
        self.assertFalse(tr.gap_seed(rows,1.,1.5,{}))

    def test_short_gap_waits_for_new_3d_confirmation(self):
        self.future.set_result((np.array([1.,2.,math.pi/2]),"SINGLE_REFERENCE"))
        self.send(3)
        self.pool.submit.return_value=Future()
        self.tracker.history=[self.feedback(.1*3),self.feedback(.1*7,.09)]
        out=self.send(7,.09,epoch=2)
        self.assertEqual(out["reason"],"SHORT_GAP")
        self.assertEqual(out["device_gap_ms"],400.)
        self.assertEqual(out["host_gap_ms"],400.)
        self.assertIsNone(out["pose"])
        for i in (8,9,10):
            self.assertIsNone(self.send(i,.1,.1,epoch=2)["pose"])
        args=self.pool.submit.call_args.args
        self.assertIs(args[0],tr.recover_burst)
        self.assertEqual(len(args[-3]),3)
        np.testing.assert_allclose(args[-2],[1.,2.1,math.pi/2])
        self.pool.submit.return_value.set_result((np.array([1.,2.11,math.pi/2]),"SHORT_GAP"))
        out=self.send(11,.11,epoch=2)
        self.assertEqual(out["phase"],"RECOVERED")
        self.assertAlmostEqual(out["pose"][1],2.12)
        self.assertEqual(out["counts"]["recovered"],1)

    def test_long_gap_never_extrapolates(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.pool.submit.return_value=Future()
        self.tracker.history=[self.feedback(.1*3),self.feedback(.9,.12)]
        self.assertEqual(self.send(9,.12)["reason"],"LAST_FIX")
        self.assertEqual(self.send(10,.12,speed=.20)["phase"],"WAIT_STILL")
        for i in range(11,14):
            self.assertIsNone(self.send(i,.12)["pose"])
        np.testing.assert_allclose(self.pool.submit.call_args.args[-2],np.zeros(3))
        self.pool.submit.return_value.set_result((None,"LAST_FIX"))
        self.assertEqual(self.send(14,.12)["phase"],"RECOVERY_FAILED")
        self.pool.submit.return_value=Future()
        for i in range(15,18):
            out=self.send(i,.12)
        self.assertEqual(out["phase"],"LOCATING")
        self.assertIs(self.pool.submit.call_args.args[0],tr.locate_burst)
        self.assertIsNone(self.pool.submit.call_args.args[-1])

    def test_link_down_repeated_no_old_pose_or_hint_extension(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        for code in ("LINK_DOWN","LINK_DOWN","STREAM_RESUMED"):
            self.tracker.stream_break(code)
            self.assertIsNone(self.tracker.last["pose"])
        self.assertEqual(self.send(47)["phase"],"RECOVERING")
        self.tracker.stream_break("LINK_DOWN")
        self.assertEqual(self.send(109)["phase"],"SAMPLING")

    def test_new_break_invalidates_recovery_job(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.tracker.stream_break("LINK_DOWN")
        job=self.pool.submit.return_value=Future()
        for i in range(44,47):
            self.assertEqual(self.send(i)["phase"],"RECOVERING")
        self.tracker.stream_break("LINK_DOWN")
        job.set_result((np.ones(3),"LAST_FIX"))
        self.assertIsNone(self.send(49)["pose"])
        self.assertIsNone(self.tracker.predictor.fix)

    def test_moved_query_requires_new_scans(self):
        self.send(3,.01,.1)
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.assertEqual(self.send(4,.02,.1)["phase"],"RECOVERING")
        self.pool.submit.return_value=Future()
        for i in range(5,8):
            self.assertIsNone(self.send(i,.03,.1)["pose"])
        args=self.pool.submit.call_args.args
        self.assertEqual(args[-1],"MOVED_QUERY")
        self.assertEqual([f["stamp_ns"] for f in args[-3]],[500000000,600000000,700000000])
        self.assertAlmostEqual(args[-2][0],.03)

    def test_every_scan_must_support_recovery(self):
        frames=[dict(points=np.zeros((2,3)),odom=np.array([x,0.,0.])) for x in (0.,.02,.04)]
        def scan(data,*a):
            data["cloud"]=np.zeros((10,3))
        with patch('as2_agent.mapping.survey87.scan',scan),patch.object(tr,"stable_fit") as fit:
            poses=[np.array([x,0.,0.]) for x in (1.,1.02,1.04)]
            fit.side_effect=poses
            np.testing.assert_allclose(tr.verify_scans(None,frames,poses[-1],[]),poses[-1])
            fit.side_effect=poses[:2]+[None]
            self.assertIsNone(tr.verify_scans(None,frames,poses[-1],[]))
            fit.side_effect=poses[:2]+[np.ones(3)]
            self.assertIsNone(tr.verify_scans(None,frames,poses[-1],[]))

    def test_zone_retry_rejects_ambiguous_or_conflicting_candidates(self):
        diag=dict(reason="AMBIGUOUS_POSE",checks=[dict(pose=[0.,0.,0.])])
        self.assertIsNone(z.atlas_retry(None,{},[],diag))
        diag["reason"]="NO_CONSENSUS"
        diag["checks"].append(dict(pose=[2.,1.,0.]))
        self.assertIsNone(z.atlas_retry(None,{},[],diag))
        self.assertEqual(diag["atlas_reject"],"CONFLICT")

    def test_motion_invalidates_pending_global(self):
        self.send(3,speed=.2)
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.assertIsNone(self.send(4)["pose"])

    def test_odometry_while_pending_and_no_delayed_pose_after_jump(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.assertEqual(self.send(3)["phase"],"MATCH")
        self.assertIsNone(self.tracker.zone)
        self.pool.submit.return_value = Future()
        self.send(4,.01,.1)
        self.assertAlmostEqual(self.send(5,.02,.1)["pose"][0],.02)
        self.assertEqual(self.pool.submit.call_count,2)
        self.assertIsNone(self.send(6,2.)["pose"])
        self.pool.submit.return_value.set_result((np.zeros(3),"MAP_ICP"))
        self.assertIsNone(self.send(7,2.)["pose"])

    def test_late_correction_uses_odometry_since_scan(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.pool.submit.return_value = Future()
        self.send(4,.01,.1)
        self.pool.submit.return_value.set_result((np.array([.04,0,0]),"VIEW_ICP"))
        out = self.send(5,.03,.1)
        self.assertEqual(out["phase"],"VIEW_ICP")
        self.assertAlmostEqual(out["pose"][0],.06)

    def test_stream_break_hides_marker_and_discards_pending_correction(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.pool.submit.return_value = Future()
        self.send(4)
        self.tracker.stream_break("LINK_DOWN")
        self.assertIsNone(self.tracker.last["pose"])
        self.pool.submit.return_value.set_result((np.zeros(3),"MAP_ICP"))
        self.assertIsNone(self.send(5)["pose"])

    def test_epoch_loss_and_resume(self):
        self.future.set_result((np.zeros(3),"SINGLE_REFERENCE"))
        self.send(3)
        self.assertIsNone(self.send(4,epoch=2)["pose"])
        for n in range(5,8):
            self.send(n,epoch=2)
        self.assertIsNone(self.pool.submit.call_args.args[-1])


if __name__=="__main__":
    unittest.main()
