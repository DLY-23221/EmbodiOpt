"""Offline fourth-stage tests. Never start the robot or a DDS subscriber."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'core')]


class LabMapping(unittest.TestCase):
    def test_cli_separates_capture_and_replay(self):
        from as2_agent.mapping import mapping99
        parser=argparse.ArgumentParser()
        mapping99.register(parser.add_subparsers(dest='op'))
        a=parser.parse_args(['capture','--full-lab','--trial-mount','test'])
        self.assertTrue(a.full_lab)
        self.assertIsNone(a.seconds)
        self.assertFalse(parser.parse_args(['capture']).full_lab)
        b=parser.parse_args(['full-map','--folder','input'])
        self.assertEqual(b.action99,mapping99.offline)
        self.assertIsNone(b.trial_mount)

    def test_partition_never_joins_restarts_or_long_gaps(self):
        from as2_agent.mapping import fullmap99 as f
        s=[dict(stamp_ns=t*1000000,publisher=1 if i<6 else 2,frame='hesai')
           for i,t in enumerate([50,150,450,550,1150,110,210,310])]
        self.assertEqual(f.chunks(s,False),[(0,2),(2,4),(4,5),(5,6),(6,8)])
        self.assertEqual(f.chunks(s,True),[(0,4),(4,5),(5,6),(6,8)])
        s[1]['frame']='other'
        self.assertEqual(f.chunks(s,True)[:3],[(0,1),(1,2),(2,4)])

    def test_clock_rebased_from_receipt_differences(self):
        from as2_agent.mapping import fullmap99 as f
        def audit(x):
            return {'imu':{'tick_minus_lidar_start_at_receive':{'median_ms':x}}}
        self.assertAlmostEqual(f.time_shift(-1.375,audit(1500),audit(1517)),-1.392)
        with self.assertRaises(ValueError): f.time_shift(-1.375,audit(1500),{})

    def test_calibration_requires_independent_result(self):
        from as2_agent.mapping import fullmap99 as f
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            (root/'verification.json').write_text(json.dumps(dict(trials=[dict(status='REVIEW')])))
            with self.assertRaises(ValueError): f.trial_mount(root,root)

    def test_gap_never_used_for_deskew_or_silent_missing_pose(self):
        from as2_agent.mapping import fullmap99 as f
        tr=np.zeros((6,8))
        tr[:,0]=[1,1.1,1.2,1.5,1.6,1.7]
        tr[:,7]=1.
        scans=[dict(stamp_ns=round(x*1e9)) for x in tr[:,0]]
        ids,gaps=f.match_scans(tr,scans)
        np.testing.assert_equal(ids,np.arange(6))
        self.assertEqual(gaps,[2])
        with self.assertRaises(ValueError): f.match_scans(tr[[0,2,3,4,5]],scans)
        from as2_agent.mapping import replay99
        with self.assertRaises(ValueError): replay99.trajectory(tr)

    def test_loop_measurement_is_not_a_zero_constraint(self):
        from as2_agent.mapping import fullmap99 as f
        rng=np.random.default_rng(12)
        p=rng.uniform(-1,1,(12000,3))
        for i in range(3):
            p[4000*i:4000*(i+1),i]=-.9
        truth=np.r_[.09,-.075,.017]
        r=Rotation.from_euler('z',3,degrees=True)
        q=r.inv().apply(p-truth)
        check=f.register(p,q)
        self.assertTrue(check['usable'])
        np.testing.assert_allclose(check['translation'],truth,atol=.003)
        self.assertFalse(f.register(p[:4000],q[:4000])['usable'])
        self.assertFalse(f.register(p,q+20)['usable'])

    def test_graph_edges_and_false_closure(self):
        from as2_agent.mapping import fullmap99 as f
        text='num_submaps: 4\nnum_all_frames: 42\nnum_matching_cost_factors: 3\nmatching_cost vgicp 0 1\nmatching_cost vgicp 2 3\nmatching_cost vgicp 3 0\n'
        graph=f.graph_info(text)
        self.assertEqual(graph['nonlocal_pairs'],[[0,3]])
        self.assertTrue(graph['ends_linked'])
        self.assertFalse(f.graph_info(text.replace('3 0','2 1'))['ends_linked'])
        with self.assertRaises(ValueError): f.graph_info(text.replace('3 0','9 0'))
        self.assertFalse(f.loop_supported(graph,[],3.))
        pairs=[dict(usable=True,after_xy_m=.02,after_deg=.7)]*3
        self.assertTrue(f.loop_supported(graph,pairs,3.))
        self.assertFalse(f.loop_supported(graph,pairs,.05))
        self.assertFalse(f.loop_supported(graph,[dict(usable=True,after_xy_m=.33,after_deg=.2)]*3,3.))

    def test_remaining_is_only_a_disk_estimate(self):
        from as2_agent.mapping import mapping99 as m
        self.assertEqual(m.minutes_left(m.RESERVE),0.)
        self.assertAlmostEqual(m.minutes_left(m.RESERVE+60*26_000_000),1.)
        with self.assertRaises(ValueError):
            m.capture(argparse.Namespace(full_lab=True,calibrate=True,verify_imu=None))

    def test_preview_pairs_nearby_camera_without_reusing_last_picture(self):
        from as2_agent.mapping import fullmap99 as f
        scans=[dict(rx_ns=x*1000000,seq=i+1) for i,x in enumerate((200,300,400,500))]
        cams=[dict(rx_ns=x*1000000,seq=i+1) for i,x in enumerate((160,470))]
        self.assertEqual(f.picture_ids(scans,cams),[1,None,None,2])
        self.assertEqual(f.picture_ids(scans,[]),[None]*4)

    def test_failed_gap_review_exports_each_recorded_piece(self):
        from unittest.mock import patch
        from as2_agent.mapping import fullmap99 as f
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'session.json').write_text(json.dumps(dict(schema=99,calibration=f.parameters())))
            (root/'glim99').touch()
            stamps=[i*100000000+(200000000 if i>=30 else 0) for i in range(60)]
            frames=[dict(seq=i+1,stamp_ns=x,publisher=1,frame='lidar') for i,x in enumerate(stamps)]
            (root/'lidar.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in frames))
            log=[]
            def fake(folder,dest,scans,cal):
                log.append((scans[0]['seq'],scans[-1]['seq'],cal is not None))
                return dict(loop_supported=True,gaps_supported=cal is None,endpoint_checks=[],gap_checks=[],
                            graph=dict(num_submaps=3,nonlocal_pairs=[]),mode='imu' if cal else 'lidar')
            audit=dict(warnings=[],imu=dict(tick_minus_lidar_start_at_receive=dict(median_ms=100)))
            with patch.object(f.replay99,'BUILD',root),patch.object(f,'solve',fake),patch.object(
                    f,'trial_mount',return_value=([0]*7,1.,audit)):
                f.run(root,audit,root,root)
            self.assertEqual(log,[(1,60,True),(1,30,False),(31,60,False)])
            data=json.loads(next(root.glob('full_*/full_map.json')).read_text())
            self.assertFalse(data['single_loop_supported'])

    def test_imu_break_only_splits_coincident_gap(self):
        from as2_agent.mapping import join99
        scans=[dict(stamp_ns=t*1000000) for t in [0,100,200,600,700]]
        self.assertEqual(join99.cuts(scans,[(.38,.49)]),[3])
        self.assertEqual(join99.cuts(scans,[(.38,.49),(.65,.69)]),[])
        self.assertEqual(join99.cuts(scans,[(.25,.4)]),[])
        self.assertEqual(join99.cuts(scans,[]),[])

    def test_wide_hole_or_restart_not_joined(self):
        from as2_agent.mapping import join99
        records=[dict(tick=i,publisher=1) for i in [0,1,1,3,33,64,74]]
        gaps=join99.interruptions(records,.25)
        np.testing.assert_allclose(gaps,[(.283,.314)])
        self.assertEqual(join99.interruptions(records+[dict(tick=4,publisher=1)],0.),[])
        self.assertEqual(join99.interruptions(records+[dict(tick=77,publisher=2)],0.),[])

    def test_join_consensus_needs_independent_return(self):
        from as2_agent.mapping import join99
        def measure(dx=0.,ok=True):
            t=np.eye(4)
            t[:3,3]=[.7+dx,-2.2,.03]
            return dict(usable=ok,transform=t.tolist(),anchor=[.3,2,.1])
        bridge=[measure(-.01),measure(),measure(.01)]
        holdout=[measure(.03),measure(.04),measure(.035)]
        result=join99.consensus(bridge,holdout)
        self.assertAlmostEqual(result[0,3],.7)
        self.assertAlmostEqual(holdout[1]['after_xy_m'],.04)
        self.assertIsNone(join99.consensus(bridge,[]))
        self.assertIsNone(join99.consensus(bridge,holdout+[measure(.32)]))
        self.assertIsNone(join99.consensus([measure(1.),measure(),measure()],holdout))
        self.assertIsNone(join99.consensus([measure(),measure(),measure(ok=False)],holdout))

    def test_merge_pose_keeps_unobserved_gap(self):
        from as2_agent.mapping import join99
        def fake(t,seq):
            return dict(stamp=np.array(t),scan_seq=np.array(seq),rotations=np.tile(np.eye(3),(3,1,1)),
                        origins=np.zeros((3,3)),before_xyz=np.zeros((3,3)),after_xyz=np.zeros((3,3)))
        x=fake([0.,.1,.2],[1,2,3])
        y=fake([1.,1.1,1.2],[8,9,10])
        t=np.eye(4)
        t[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
        t[:3,3]=[.3,.4,0]
        merged=join99.combine(x,y,t)
        np.testing.assert_equal(merged['gap_after_index'],[2])
        np.testing.assert_equal(merged['scan_seq'],[1,2,3,8,9,10])
        np.testing.assert_allclose(merged['body_xy_yaw'][-1],[.3,.4,np.pi/2])
        with self.assertRaises(ValueError): join99.combine(y,x,t)

    def test_initialization_changes_only_on_split_restart(self):
        from as2_agent.mapping import fullmap99 as f
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'config_odometry_cpu.json'
            path.write_text('{"odometry_estimation":{"initialization_window_size":3.0}}')
            f.restart_config(path)
            self.assertEqual(json.loads(path.read_text())['odometry_estimation']['initialization_window_size'],.8)
            path.write_text('{}')
            with self.assertRaises(ValueError): f.restart_config(path)

    def test_cloud_uses_optimized_transform(self):
        from as2_agent.mapping import fullmap99 as f
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            s=d/'000000'
            s.mkdir()
            (s/'data.txt').write_text('id: 0\nT_world_origin: \n1 0 0 2\n0 1 0 3\n0 0 1 4\n0 0 0 1\n')
            np.asarray([[1,2,3]],dtype='<f4').tofile(s/'points_compact.bin')
            pts=f.submap_points(s)
            np.testing.assert_allclose(pts,[[3,5,7]])

if __name__=='__main__': unittest.main()
