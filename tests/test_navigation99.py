"""Stage 5. Real scan boundaries, historical mapping only, no motion publisher."""
import argparse
import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'core')]


class Occupancy(unittest.TestCase):
    @unittest.skipUnless((ROOT/'build/glim99/glim99').exists(),'private OctoMap not installed')
    def test_native_batch_matches_octomap_including_hits_crossed_in_same_scan(self):
        from as2_agent.mapping import navigation99 as n
        from as2_agent.mapping import replay99
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)
            data=io.BytesIO()
            rng=np.random.default_rng(71)
            rays=rng.uniform([-2,-1,-.1],[1,2,1],(700,3))
            for k in range(5):
                data.write(struct.pack('<I',2))
                for x,xyz in [(0.,[.51,.01,.01]),(.02,[1.51,.01,.01])]:
                    pts=np.vstack([rays+.03*k,xyz,xyz])
                    data.write(struct.pack('<I3f',len(pts),x,.01,.01))
                    data.write(pts.astype('<f4').tobytes())
            data.write(struct.pack('<I',0))
            replay99.child(['octree',dest/'ref'],dest,lambda fp:fp.write(data.getvalue()))
            n.batch(dest,lambda fp:fp.write(data.getvalue()))
            def vox(path):
                v=np.fromfile(path,dtype='<f4').reshape(-1,4)
                return set(map(tuple,np.rint(v[:,:3]*100).astype(int)))
            self.assertIn((51,1,1),vox(dest/'occupied.xyz'))
            self.assertEqual(vox(dest/'ref.xyz'),vox(dest/'occupied.xyz'))
            # Includes freespace, clamping and pruning in addition to occupied endpoints.
            self.assertEqual((dest/'ref.ot').read_bytes(),(dest/'occupied.ot').read_bytes())

    def test_gaps_include_both_timestamp_and_sequence_cuts(self):
        from as2_agent.mapping import navigation99 as n
        stamps=np.array([1.,1.1,1.4,1.5,1.6,1.7])
        seq=np.array([1,2,3,4,7,8])
        rows=[dict(seq=i+1,stamp_ns=int(s*1e9),publisher=1,frame='lidar')
              for i,s in enumerate([1.,1.1,1.4,1.5,1.52,1.56,1.6,1.7])]
        np.testing.assert_equal(n.intervals(stamps,seq,[1,3],rows),[True,False,True,False,True])
        with self.assertRaises(ValueError): n.intervals(stamps,seq,[1],rows)
        rows[-1]['publisher']=2
        with self.assertRaises(ValueError): n.intervals(stamps,seq,[1,3],rows)

    def test_flat_reference_robust_to_protrusion_and_hole(self):
        from as2_agent.mapping import navigation99 as n
        xy=np.mgrid[1.2:2.2:.02,-.8:.8:.02].reshape(2,-1).T
        p=np.c_[xy,np.full(len(xy),-.073)]
        p[:300,2]+=.13
        p[300:500,2]-=.28
        z=n.floor_offset(p,np.array([0,0,.33]))
        self.assertAlmostEqual(z,-.073,places=3)
        self.assertGreater(p[1,2]-z,.12)
        self.assertLess(p[310,2]-z,-.25)
        self.assertIsNone(n.floor_offset(p[:20],np.array([0,0,.33])))
        self.assertIsNone(n.floor_offset(p-[0,0,.23],np.array([0,0,.33])))

    def test_straight_corridor_uses_full_length_and_width_and_rejects_unknown(self):
        from as2_agent.mapping import navigation99 as n
        g=np.full((200,100),100,np.int8)
        g[:,40:60]=0
        lo=np.array([-100,-50])
        self.assertFalse(n.footprint(g,lo,[[0,0,0]],.42)[0])
        self.assertTrue(n.footprint(g,lo,[[0,0,0]],.38)[0])
        self.assertFalse(n.footprint(g,lo,[[0,0,.16]],.38)[0])
        for value in [-1,100]:
            g[117,53]=value
            self.assertFalse(n.footprint(g,lo,[[0,0,0]],.38)[0])
        self.assertFalse(n.footprint(g,lo,[[-1.96,0,0]],.38)[0])

    def test_door_needs_one_shared_lateral_window_through_wall(self):
        from as2_agent.mapping import navigation99 as n
        g=np.full((200,200),100,np.int8)
        g[:,80:120]=0
        lo=np.array([-100,-100])
        self.assertAlmostEqual(n.corridor(g,lo,[0.,0.,0.],1.,1.)['width_m'],.80,places=3)
        g[103,99]=100
        self.assertLessEqual(n.corridor(g,lo,[0.,0.,0.],1.,1.)['width_m'],.4)
        g[105,:]=-1
        self.assertEqual(n.corridor(g,lo,[0.,0.,0.],1.,1.)['width_m'],0)

class Pipeline(unittest.TestCase):
    def test_ten_cm_low_return_and_unchanged_negative_and_wall_limits(self):
        from as2_agent.mapping import navigation99 as n
        # 6.034 cm is the isolated return at the blocked start. A rejected
        # low return cannot supply any additional evidence of flat floor.
        h=np.array([.06034,.0999,.10,.1999,.20,-.061,.09])
        for level in (0.,-.04741377,.03):
            hits=np.c_[np.arange(len(h))*.02+.01,np.full(len(h),.01),h+level]
            floor=hits[:-1].copy()
            floor[:,2]=level
            e=n.Evidence([0,0],[len(h),1])
            for _ in range(2):
                e.add(floor,level)
            e.add(hits,level)
            # The occupancy file stores cell centres, not exact laser returns.
            centers=(np.floor(hits.astype('<f4').astype(float)*50)+.5)*.02
            _,grid,kind=e.project(np.c_[centers,np.full(len(h),.02)])
            self.assertEqual(kind[:,0].tolist(),[0,0,n.LOW,n.LOW,n.WALL,n.DROP,0])
            self.assertEqual(grid[:,0].tolist(),[0,0,100,100,100,100,-1])

    def test_fixed_projection_and_old_map_recheck(self):
        from as2_agent.mapping import occupancy99 as occ
        from as2_agent.mapping import surface99
        vox=np.array([[.01,.01,.09,.02],[.03,.01,.11,.02],[.05,.01,-.07,.02]])
        rows=occ.project({(0,0):3},vox,.02)
        self.assertEqual(rows[:,4].tolist(),[0,1,1])
        self.assertEqual(len(surface99.Review(vox).columns),1)
        self.assertEqual(len(surface99.Review(vox,low_min=.06).columns),2)

    def test_map_source_and_cli(self):
        from as2_agent.mapping import mapping99
        from as2_agent.mapping import navigation99 as n
        parser=argparse.ArgumentParser()
        mapping99.register(parser.add_subparsers(dest='op'))
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            a=parser.parse_args(['navigation-map','--folder',str(base)])
            self.assertEqual(a.action99,mapping99.offline)
            (base/'join.json').write_text('{"supported": false}')
            with self.assertRaises(ValueError): n.inputs(base)

    def test_consensus_never_fills_holes_or_steps_from_another_segment(self):
        from as2_agent.mapping import navigation99 as n
        y=[-.066,-.065,-.062,.055,-.066,-.063,-.062,None,None,None,.059,.062,.06]
        z=n.smooth(y,np.array([6]))
        self.assertTrue(np.isnan(z[3]))
        self.assertTrue(np.isnan(z[7:10]).all())
        self.assertLess(z[6],-.06)
        self.assertGreater(z[10],.05)

    def test_local_projection_cannot_flatten_hole_wall_or_fill_missing_floor(self):
        from as2_agent.mapping import navigation99 as n
        # Measured floor -7 cm. In frame 1 each point is duplicated. One scan is still one vote.
        xyz=np.array([[.01,.01,-.07],[.03,.01,-.07],[.05,.01,-.07],[.07,.01,-.07],
                      [.03,.01,.03],[.05,.01,-.31],[.07,.01,.75],[.09,.01,-.07]])
        e=n.Evidence([0,0],[6,2])
        e.add(np.repeat(xyz,20,axis=0),-.07)
        e.add(xyz[:-1],-.07)
        raw,grid,kind=e.project(np.c_[xyz,np.full(len(xyz),.02)])
        self.assertEqual(raw[0,0],100)
        self.assertEqual(grid[:,0].tolist(),[0,100,100,100,-1,-1])
        self.assertTrue(kind[1,0]&n.LOW)
        self.assertTrue(kind[2,0]&n.DROP)
        self.assertTrue(kind[3,0]&n.WALL)
        self.assertTrue(np.all(grid[:,1]==-1))

    def test_unknown_reference_cannot_create_floor(self):
        from as2_agent.mapping import navigation99 as n
        e=n.Evidence([-1,-1],[2,2])
        xyz=np.array([[-.01,-.01,.01],[.01,-.01,.09],[.01,.01,.11]])
        for _ in range(4): e.add(xyz,np.nan)
        raw,grid,kind=e.project(np.c_[xyz,np.full(len(xyz),.02)])
        self.assertEqual(grid[0,0],-1)
        self.assertEqual(grid[1,0],-1)
        self.assertEqual(grid[1,1],100)

    def test_5cm_export_conservatively_covers_straddling_2cm_obstacle(self):
        from as2_agent.mapping import navigation99 as n
        g=np.zeros((10,10),np.int8)
        g[1,0]=100
        rows=n.coarse(g,np.zeros(2,int),g==100)
        blocked={tuple(x[:2]) for x in rows if x[4]}
        self.assertEqual(blocked,{(0,0),(1,0)})
        self.assertTrue(all(x[2]==0 for x in rows if x[4]))
        self.assertTrue(any(x[2]>=2 for x in rows))

class FloorReview(unittest.TestCase):
    def test_raising_low_min_does_not_allow_mixed_drop_to_be_cleared(self):
        from as2_agent.mapping import navigation99 as n
        # Both columns have a shallow drop. The first also returned +7 cm.
        xyz=np.array([[.01,.01,-.07],[.03,.01,-.07],[.01,.01,.07]])
        e=n.Evidence([0,0],[2,1])
        e.add(xyz,0.)
        _,_,kind=e.project(np.c_[xyz,np.full(len(xyz),.02)])
        self.assertEqual(kind[:,0].tolist(),[n.DROP,n.DROP])
        ok=n.dips(kind,1,-.07,30,True,10,opposing=e.opposing)
        self.assertEqual(ok[:,0].tolist(),[False,True])

    def test_dip_needs_distant_ground_consensus_and_never_removes_a_hole_or_wall(self):
        from as2_agent.mapping import navigation99 as n
        kind=np.array([4,4,4,4,4,4,6,5])
        hits=np.array([2,1,1,1,1,0,1,1])
        lowest=np.array([-.075,-.21,-.07,-.09,-.10,0,-.07,-.07])
        votes=np.array([50,50,4,50,50,50,50,50])
        baseline=np.array([1,1,1,0,1,1,1,1],bool)
        remote=np.array([20,20,4,20,2,20,20,20])
        ok=n.dips(kind,hits,lowest,votes,baseline,remote)
        self.assertEqual(ok.tolist(),[True,False,False,False,False,False,False,False])

    def test_three_ray_views_at_same_height_and_no_last_hit(self):
        from as2_agent.mapping import navigation99 as n
        v=n.LowViews(np.array([[0,0,5]]))
        def add(x,h=.11,hit=False):
            # Ray through (1,1,11) cm at h=.11 m. Test both near and far range.
            xyz=np.array([[-x+.01,.01,2*h-.4]])
            origin=np.array([[x+.01,.01,.4]])
            if hit:
                xyz=np.vstack((xyz,[.01,.01,.11]))
                origin=np.vstack((origin,[.21,.01,.4]))
            v.observe(xyz,origin)
        for x in (1.,1.2,1.4): add(x,.22)
        self.assertFalse(v.through.ready()[0])
        for x in (1.,1.2,1.4): add(x)
        self.assertTrue(v.later.ready()[0])
        add(1.6,hit=True)
        self.assertTrue(v.through.ready()[0])
        self.assertFalse(v.later.ready()[0])

class Output(unittest.TestCase):
    def test_sections_bound_to_pose_digest_and_unknown_columns(self):
        from as2_agent.mapping import navigation99 as n
        spec={'poses_sha256':'my-map','sections':[dict(name='门口',x_m=0.,y_m=0.,yaw_deg=0.,
                                                     width_m=1.,length_m=1.)]}
        g=np.full((200,200),100,np.int8)
        g[:,80:120]=0
        closed=g.copy()
        closed[100,:]=-1
        a=n.sections(spec,'my-map',np.array([-100,-100]),[closed,g])
        self.assertEqual(a[0]['measurements'][0]['width_m'],0.)
        self.assertEqual(a[0]['measurements'][1]['width_m'],.8)
        with self.assertRaises(ValueError):
            n.sections(spec,'other-map',np.array([-100,-100]),[closed,g])

    def test_viewpoint_uses_real_still_frame_and_skips_gap(self):
        from as2_agent.mapping import navigation99 as n
        from depth43 import TL
        data=dict(stamp=np.array([1.,1.4,1.5,1.6,1.7]),
                 rotations=np.tile(np.eye(3),(5,1,1)),origins=np.tile(TL,(5,1)),
                 body_xy_yaw=np.zeros((5,3)),scan_seq=np.arange(1,6),gap_after_index=np.array([0]))
        data['origins'][3:,0]+=.31
        data['body_xy_yaw'][3:,0]=.31
        scans=[{'rx_ns':int(t*1e9)} for t in data['stamp']]
        cams=[{'rx_ns':int(t*1e9)} for t in (1.,1.4,1.5,1.65)]
        self.assertEqual(list(n.reference_ids(data,scans,cams)),[(1,1),(3,3)])
        self.assertEqual(list(n.reference_ids(data,scans,[])),[])

    def test_compatibility_grid_uses_centre_at_integer_5cm(self):
        from as2_agent.mapping import navigation99 as n
        g=np.full((40,40),100,np.int8)
        g[:,16:24]=0
        span=n.corridor(g,np.array([-20,-20]),[0.,0.,0.],1.6,1.,cell=.05,offset=0)
        self.assertEqual(span,dict(width_m=.4,offset_m=-.025))

    def test_exports_stay_offline_and_keep_unobserved_gaps(self):
        from as2_agent.mapping import navigation99 as n
        from place47 import unpack
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            raw=np.zeros((110,110),np.int8)
            raw[:2,:]=-1
            raw[60:63,60:63]=100
            k=(raw==100).astype(np.uint8)*2
            lo=np.array([-55,-55])
            p=dict(body_xy_yaw=np.array([[0.,0.,0.],[0.,0.,.1]]),scan_seq=np.array([3,9]),
                   gap_after_index=np.array([0]))
            np.savez(out/'poses.npz',**p)
            np.savez(out/'evidence.npz',raw_xy=raw,local_xy=raw,kind_xy=k,origin_index=lo)
            np.savez(out/'review.npz',candidate_xy=raw,conflict_xy=k==1,shallow_xy=k==4,cleared_xy=k==3)
            report=n.finish(out,out,out,p,np.array([0.,np.nan]),[],None)
            self.assertTrue(report['candidate_only'])
            self.assertFalse(report['live'])
            self.assertEqual(report['break_after_seq'],[3])
            self.assertEqual(report['floor_fits'],1)
            with np.load(out/'grid.npz') as f:
                np.testing.assert_array_equal(f['grid_xy'],raw)
            self.assertTrue(len(unpack(out/'current.npz')))
            self.assertTrue((out/'index.html').is_file())
            self.assertFalse((out/'survey.json').exists())


if __name__=='__main__':
    unittest.main()
