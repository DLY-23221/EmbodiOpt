"""Cross-session map and near-wall evidence regression."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tests57 import scanframe
from as2_agent.navigation.grid50 import Map, Scene, N, M
from as2_agent.navigation.maps57 import Catalogue, integrate
from path6 import MID
from place47 import unpack


def snapshot(r, g):
    s = Scene(np.zeros((N,N),bool), np.zeros((N,N),bool))
    s.bind_scan(g)
    s.history63[MID-9,MID] = True
    integrate(s, r)
    return s


class MapTests(unittest.TestCase):
    def test_recovery_places_segments_in_first_odometry_frame(self):
        from as2_agent.diagnostics.recover74 import combine
        rows=np.array([[0,0,3,0,0],[1,0,0,0,1]],np.int32)
        out=combine([(np.array([2.,1.,np.pi/2]),rows),
                     (np.array([2.,1.1,np.pi]),rows)])
        self.assertEqual({tuple(row) for row in out},
                         {(0,0,3,0,0),(1,0,0,0,1),(2,0,3,0,0),(2,1,0,0,1)})
        self.assertEqual(rows[0,0],0)

    def test_archive_rejects_ambiguous_long_gap_and_inconsistent_short_gap(self):
        from as2_agent.mapping.archive74 import archive_join
        def diag(t,x):
            cells=[[i,12] for i in range(9,51)]
            return dict(registered=True,state_t=t,scan_ns=int(1e9*t),odom30=[x,0.,0.],
                        map47=dict(reset="TIME_GAP"),short31=dict(t=t,window_s=.1,net=[0.,0.,0.]),
                        evidence19=dict(clusters=[dict(sign=1,kind42="WALL",cells=cells)]))
        self.assertFalse(archive_join(diag(1,0.),diag(5,0.))["joined"])
        self.assertFalse(archive_join(diag(1,0.),diag(1.5,.2))["joined"])

    def test_isolated_reverse_velocity_needs_two_complete_windows(self):
        from map47 import Rolling
        from types import SimpleNamespace
        for early,delta,current,expect in (
            (.68,.071,.68,True), (.55,.085,.66,True),
            (-.30,.071,.68,False), (.68,.106,.68,False), (.68,.071,-.34,False)):
            tracker = Rolling(pose_only=True)
            for i in (0,1):
                stamp = 10.+i*(.149 if delta==.085 else .103)
                v = current if i else -.33
                speeds = [.55,.58,v] if i and delta==.085 else (
                    [-.33,.31,v] if i else [early,early,v])
                short = dict(t=stamp,window_s=.103 if delta!=.085 else .097,
                             net=[.68 if i else .42,0.,0.],velocity=[[a,0.] for a in speeds])
                g = SimpleNamespace(twist=(v,0.,0.),diag=dict(scan_ns=10**9+i*10**8,
                    state_t=stamp,short31=short,registered=True))
                tracker.update(g,np.array([i*delta,0.,0.]),1.+i*.1,i)
            self.assertEqual(g.diag["map47"]["reset"] is None,expect)

    def test_archive_rejoins_without_sharing_planner_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,g=scanframe(1)
            c=Catalogue(tmp,"lab","gap")
            cells=[[x,y] for x in range(12,31) for y in (-12,12)]
            g.diag.update(registered=True, odom30=[0.,0.,0.],
                          evidence19=dict(clusters=[dict(sign=1,kind42="BULK",cells=cells)]))
            for ep,t,reason in [(1,1.,"START"),(2,1.5,"STATE_GAP"),(3,6.3,"TIME_GAP")]:
                g.diag.update(scan_ns=int(t*1e9),state_t=t,map47=dict(epoch=ep,reset=reason),
                              short31=dict(t=t,window_s=.1,velocity=[[0.,0.]]*3,net=[0.,0.,0.]))
                c.add(g)
                self.assertEqual(g.diag["map47"]["epoch"],ep)
                self.assertFalse(c.hints(g))
            self.assertEqual(c.count,3)
            self.assertEqual(len(c.sessions),0)
            g.diag.update(scan_ns=11000000000,state_t=11.,map47=dict(epoch=4,reset="TIME_GAP"),
                          evidence19=dict(clusters=[]))
            c.add(g)
            self.assertEqual(c.count,1)
            self.assertEqual(c.sessions[0]["samples"],3)
            c.finish()
            self.assertEqual(len(c.sessions),2)

    def test_archive_never_bridges_pose_jump_or_invalid_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,g=scanframe(1)
            c=Catalogue(tmp,"lab","jump")
            for ep,t,reason,x in [(1,1.,"START",0.),(2,1.1,"POSE_JUMP",.8),
                                  (3,1.6,"INVALID_INPUT",.8),(4,1.5,"TIME_GAP",.8)]:
                g.diag.update(scan_ns=int(t*1e9),state_t=t,registered=True,odom30=[x,0.,0.],
                              map47=dict(epoch=ep,reset=reason))
                c.add(g)
                self.assertEqual(c.count,1)
            c.finish()
            self.assertEqual(len(c.sessions),4)

    def test_two_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            r,g = scanframe(1)
            g.floor[:] = False
            g.floor[MID-15:MID+15,MID-7:MID+8] = True
            f = np.unique(np.random.default_rng(12).integers(-26,27,(300,2)),axis=0)
            f = f[(f[:,0]<-10)&(f[:,1]<15)]
            g.place_features = np.vstack([f, -f[:,::-1]])
            g.occupied[tuple(g.place_features[0]+MID)] = True
            c = Catalogue(tmp, "lab", "first")
            for _ in range(30):
                c.add(g)
            c.finish()
            base = Path(tmp)/"as2_shared/lab/current.npz"
            before = unpack(base)
            c = Catalogue(tmp, "lab", "second")
            g.floor[:] = g.occupied[:] = False
            g.floor[MID+39,MID+8] = True
            for i in range(60):
                c.add(g)
                if i==14:
                    self.assertFalse(c.hints(g))
            r["place57"] = c.hints(g)
            self.assertIn("registration70",r["place57"])
            r["map17"] = dict(floor50=[[39,8]],occ=[])
            g.down[MID+7,MID] = True
            s = snapshot(r,g)
            self.assertEqual(r["usage57"]["prior_policy"], "FUSED")
            self.assertTrue(s.floor63[MID+8,MID])
            self.assertTrue(s.known[M+8,M])
            self.assertTrue(s.history63[MID-10,MID])
            self.assertFalse(s.history63[MID-14,MID])
            self.assertFalse(s.floor63[MID+7,MID])
            self.assertFalse(s.floor63.flags.writeable)
            self.assertTrue(s.occ[tuple(g.place_features[0]+M)])
            self.assertEqual(s.dist[tuple(g.place_features[0]+M)],0)
            r["path"]["scan_ns"] += 1
            self.assertFalse(snapshot(r,g).floor63[MID+8,MID])
            g.diag["scan_ns"] += 2000000000
            self.assertNotIn("ground70",c.hints(g))
            g.diag["map47"]["epoch"] += 1
            self.assertFalse(c.hints(g))
            c.finish()
            after = unpack(base)
            self.assertEqual(c.status, "UPDATED")
            self.assertGreater(len(after),len(before))
            self.assertEqual(after[(after[:,:2]==[0,0]).all(1),2].item(),30)
            self.assertEqual(after[(after[:,:2]==[39,8]).all(1),2].item(),60)
            c = Catalogue(tmp,"lab","drift")
            for _ in range(30):
                c.add(g)
            self.assertIn("ground70", c.hints(g))
            g.place_features = np.argwhere(np.ones((8,8),bool))+35
            for _ in range(10):
                c.add(g)
            self.assertEqual(c.last60["result"],"DRIFT")
            self.assertFalse(c.hints(g))
            c.finish()
            np.testing.assert_array_equal(after,unpack(base))
            c = Catalogue(tmp,"lab","unmatched")
            c.add(g)
            c.finish()
            self.assertEqual(c.status,"SEPARATE")
            np.testing.assert_array_equal(after, unpack(base))


    def test_bootstrap_and_rotation(self):
        from scipy.spatial import cKDTree
        with tempfile.TemporaryDirectory() as tmp:
            r,g = scanframe(1)
            c = Catalogue(tmp, "lab", "partial")
            c.add(g)
            c.finish()
            self.assertEqual(c.status, "SEPARATE")
            self.assertFalse(c.base.exists())
            # A known point in the world at (0,10) is ahead after a 90 degree turn.
            empty = cKDTree(np.empty((0,2)))
            floor = cKDTree(np.array([[0,10]]))
            pub = c.published = (1,np.zeros(3),np.zeros(3),(empty,empty,empty,floor),"lab")
            c.proof70 = (pub,g.diag["scan_ns"],50)
            g.diag["odom30"] = [0,0,np.pi/2]
            self.assertEqual(c.hints(g)["ground70"],[[10,0]])
            g.diag["map47"]["reset"] = "POSE_JUMP"
            self.assertNotIn("ground70",c.hints(g))

    def test_revoke_until_reobserved(self):
        r,g = scanframe(1)
        stamp = r["path"]["scan_ns"]
        r["place57"] = dict(epoch=1,registration70=dict(scan_ns=stamp,verified_ns=stamp,matches=40),
                            ground70=[[11,0]],static70=[])
        g.floor[:] = False
        r["map17"] = dict(floor50=[])
        grid = Map()
        empty = np.empty((0,2))
        for k in range(4):
            s = grid.update(np.zeros(3),k*.1,empty,empty,empty,
                            guard=np.array([[.55,0]]) if k==1 else empty)
            s.bind_scan(g)
            integrate(s,r)
            self.assertEqual(s.floor63[MID+11,MID],k==0)


class WallTests(unittest.TestCase):
    def test_oblique_side_reference_independent_of_near_returns(self):
        from as2_agent.perception.far_wall71 import reference, region
        x,h = np.meshgrid(np.linspace(1300,2500,50), np.linspace(250,600,8))
        for side in (-1,1):
            y = side*(600-x*.3)
            p = np.column_stack([x.ravel(),y.ravel(),h.ravel()-300,h.ravel(),np.ones(x.size)])
            near = np.tile([500,side*100,100,400,1], (4000,1))
            self.assertIsNone(reference(near,[0,0,-.3]))
            n,d,_ = reference(np.vstack((near,p)), [0,0,-.3])
            delta,mask = region(near[:,:3],n,d)
            self.assertTrue(mask.all())
            self.assertAlmostEqual(delta[0],350/np.hypot(1,.3))
            self.assertIsNone(reference(p[:100], [0,0,-.3]))

    def test_wall_profile(self):
        from wall70 import profile
        from as2_agent.perception.ray64 import tip_cells
        for side in (-1,1):
            plane = dict(normal_xyz=[0,side,0],offset_mm=600,span_mm=600,
                         ends_mm=[[300,side*600,0],[900,side*600,0]])
            wall = dict(kind42="WALL",decision="CONFIRMED",plane42=0,cells=[[10,side*12]])
            bulk = dict(kind42="BULK",points=170,decision="CONFIRMED",sign=1,
                        cells=[[10,side*8],[12,side*8],[21,side*8]],centre_mm=[500,side*400,500])
            note = dict(geometry42=dict(planes=[plane]),clusters=[wall,bulk],range64={})
            # Shallow upper return, a real vertical object and one beyond the wall end.
            pts = np.array([[x,side*400,h-400,h,1] for x,h in
                            [(500,540)]*32+[(600,180),(600,600),(1050,540)]])
            note["wall70"] = profile(pts,note,np.arange(len(pts))%4)
            self.assertEqual(note["wall70"]["max_mm"],200)
            self.assertEqual(note["wall70"]["height_counts"][5],32)
            self.assertEqual(note["wall70"]["patches"][0]["rings"],4)
            self.assertEqual(tip_cells(note),{(10,side*8)})
            note["wall70"] = profile(pts,note,protected=np.ones(len(pts),bool))
            self.assertFalse(tip_cells(note))

    def test_upper_projection_requires_through_rays(self):
        from types import SimpleNamespace
        for scenario in ("through","floor","above","endpoint","mixed_height","gap"):
            grid = Map()
            empty = np.empty((0,2))
            for k in range(6):
                hit = np.array([[.5,.4]]) if not k else empty
                pts = [[500,400,150,550,1]]*32 if not k else [[1000,800,300,700,1]]*2
                if k and scenario=="above":
                    pts = [[1000,800,500,900,1]]*2
                if k and scenario=="floor":
                    pts = [[1000,800,-400,0,1]]*2
                if k and scenario=="endpoint":
                    pts.append([500,400,150,550,1])
                groups = [dict(kind42="BULK",points=180,decision="CONFIRMED",sign=1,
                               cells=[[10,8]],centre_mm=[500,400,550])] if not k else []
                patch = dict(cell=[10,8],review=scenario!="mixed_height")
                a = dict(clusters=groups,range64={},wall70=dict(patches=[patch] if not k else []))
                w = SimpleNamespace(diag=dict(registered=True,plane=[0,0,-.4],evidence19=a),
                                    points64=np.array(pts),scan64=dict(ring=np.arange(len(pts)),
                                    origin=np.zeros((len(pts),3))))
                if k and scenario=="gap":
                    w = None
                s = grid.update(np.zeros(3),k*.1,hit,np.array([[.5,.4]]),hit,ray_world=w)
                self.assertEqual(s.occ[M+10,M+8],scenario!="through" or k<3,(scenario,k))

    def test_saved_stages(self):
        from types import SimpleNamespace
        from as2_agent.perception.wall_samples63 import sample
        from as2_agent.diagnostics.wall_audit70 import audit
        import json
        plane = dict(normal_xyz=[0,1,0],offset_mm=600,span_mm=600,
                     ends_mm=[[300,600,0],[900,600,0]])
        g = dict(kind42="WALL",decision="CONFIRMED",plane42=0,cells=[[10,12]])
        ev = dict(geometry42=dict(planes=[plane],corners=0),clusters=[g],confirmed=[[10,12]])
        diag = dict(evidence19=ev,plane=[0,0,-.4],scan_ns=10)
        w = SimpleNamespace(diag=diag,twist=[0,0,0],wall_input63=np.array([[500,400,150,550,1]]),
                            raw_cdr64=np.zeros(1),scan64=dict(ring=[3]),floor=[],occupied=[],down=[],
                            before_deskew70=np.array([[.5,.6,.15]]),point_dt70=[-.05],plan_edges70=[[.5,.4]])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            samples = folder/"local/wall_samples"
            samples.mkdir(parents=True)
            np.savez(samples/"00000001.npz",**sample(w,1,1.))
            trace = folder/"trace.jsonl"
            trace.write_text(json.dumps(dict(seq=1,path=diag,nav50=dict(edges=w.plan_edges70))))
            output = folder/"out.jsonl"
            counts = audit(folder, output)["counts"]
            self.assertEqual(counts["point_frames"],1)
            result = json.loads(output.read_text())
            self.assertEqual((result["before"]["points"],result["after"]["points"]),(0,1))
            self.assertEqual((result["current"],result["planning"]),(0,1))


if __name__ == "__main__":
    unittest.main()
