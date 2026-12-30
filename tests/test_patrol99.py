"""Stage 8 uses measured views without promoting a candidate to the live lab."""
import sys
import json
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'core'),str(ROOT)]
from as2_agent.inspection import patrol99 as p


def room():
    return dict(zones={'MEETING':dict(polygon=[[0,-2],[4,-2],[4,2],[0,2]],door=[[0,-.5],[0,.5]])},
                stations={'MEETING-C':[-1,0,0],'MEETING-L':[1,0,.45],'MEETING-R':[1,0,-.45]})


class GlobalStartTest(unittest.TestCase):
    def test_cart_preview_starts_inside_photo_area_without_route_to_centre(self):
        import tempfile
        import place47
        from as2_agent.inspection import semantic85
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            rows=np.array([[x,y,8,0,0] for x in range(-30,31) for y in range(-30,31)],np.int32)
            place47.atomic(folder/"current.npz",rows)
            snap=semantic85._Snapshot(folder)
            snap.data["stations"]["CART-C"]=[.25,0.,.5]
            snap.save(snap.data)
            route=p.plan(folder,snap,["CART"],start=[0.,0.,0.])
            self.assertEqual(route["paths"],[dict(end="CART-C",xy=[[0.,0.]],metres=0.)])

    def test_diagnostic_is_local_points_only_and_replayable(self):
        from as2_agent.localization import start99
        import tempfile
        frames=[dict(stamp_ns=i+1,raw=np.ones((2,3))*i,jpeg=b"not recorded",
                     excluded=[(10,11,12,13)]) for i in range(3)]
        with tempfile.TemporaryDirectory() as root:
            file=start99.save_burst(Path(root),"map1",frames)
            with np.load(file,allow_pickle=False) as f:
                self.assertEqual(str(f["revision"]),"map1")
                self.assertEqual(f["stamps"].tolist(),[1,2,3])
                self.assertEqual(len(f.files),8)
                for i,row in enumerate(frames):
                    np.testing.assert_equal(f[f"raw_{i}"],row["raw"])
                    np.testing.assert_equal(f[f"boxes_{i}"],row["excluded"])

    def test_failure_summary_reports_new_search_instead_of_first_rejection(self):
        from as2_agent.inspection import lab85
        review=dict(laser=["HEIGHT_CONFLICT"]*3,start99=dict(reason="BLOCKED_START"))
        msg=lab85.station_reason(dict(outcome="LOCALIZATION_LOST",
                                      cart99=dict(fixes=0,reviews=[review])))
        self.assertIn("机身",msg)

    def test_station_loads_reference_before_consuming_first_scan(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from as2_agent.inspection import lab85
        from tests57 import settings
        data=room()
        data.update(revision="revision")
        data["stations"]["CART-C"]=[-1.,1.,0.]
        args=SimpleNamespace(lab_data=data,station_mode="visit",command="CART-C",
                             lab_scratch=ROOT,lab_scope="cart_auto",cart_atlas=ROOT,
                             live=True,max_forward=.60)
        ref=(ROOT,{},np.zeros((100,100),np.int8),np.zeros(2,int),data)
        with patch('as2_agent.inspection.patrol99.cart_reference',return_value=ref), \
             patch('as2_agent.localization.map86.load',return_value=[]) as load,patch('as2_agent.localization.lidar86.index_for') as index:
            station=lab85.make_station(settings(),args)
            self.addCleanup(station.close)
            load.assert_called_once()
            index.assert_called_once()
            station.cart_fix.prepare()
            index.assert_called_once()

    def test_cart_preview_plans_from_same_tight_origin_as_live(self):
        from unittest.mock import Mock,patch
        import json
        import tempfile
        import place47
        from as2_agent.inspection import semantic85
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            rows=np.array([[x,y,8,int((x,y)==(-4,0)),0] for x in range(-40,41)
                           for y in range(-40,41)],np.int32)
            place47.atomic(folder/"current.npz",rows)
            snap=semantic85._Snapshot(folder)
            snap.data["stations"]["CART-C"]=[1.5,0.,0.]
            snap.save(snap.data)
            grid=np.zeros((250,250),np.int8)
            grid[115,125]=100
            atlas=(snap,grid,np.array([-125,-125]),folder,{})
            agent=Mock(lab_atlas=folder,lab_replay=False,motion_preview=True,out=folder,turn=1)
            frames=[dict(jpeg=b"",points=np.empty((0,3)),sensor_time=i+1) for i in range(3)]
            with patch('as2_agent.inspection.patrol99.verified',return_value=atlas), \
                 patch('as2_agent.inspection.patrol99.stage.read',return_value=dict(revision="ref")), \
                 patch('as2_agent.localization.map86.capture_query',return_value=(folder,frames)), \
                 patch('as2_agent.inspection.cart99.CartFix.register',return_value=(np.zeros(3),"VERIFIED",
                                                               dict(map_overlap=True))) as register:
                result,answer=p.offline(agent,["CART"])
            register.assert_called_once()
            route=json.loads((folder/result["route"]).read_text())
            self.assertFalse(route["live"])
            self.assertEqual(route["paths"][0]["xy"][:2],[[0.,0.],[.20,0.]])
            self.assertIn("未发运动指令",answer)

    def test_floor_reference_rotates_tilt_without_an_xy_origin_shift(self):
        from as2_agent.localization import start99
        xy=np.array([[0.,0.],[4.,-1.],[1.,2.]])
        abc=np.array([.0135,.0043,-.326])
        floor=np.c_[xy,xy@abc[:2]+abc[2]]
        base=start99.level(np.vstack((floor,np.zeros(3))),abc)
        np.testing.assert_allclose(base[:3,2],0.,atol=1e-9)
        np.testing.assert_allclose(base[-1,:2],0.,atol=1e-9)
        self.assertAlmostEqual(np.linalg.norm(base[0]-base[1]),np.linalg.norm(floor[0]-floor[1]))

    def test_distinguish_xy_z_and_coupled_residuals_across_a_band_edge(self):
        from as2_agent.localization import start99
        from scipy.spatial import cKDTree
        ref=np.array([[i,0.,.79] for i in range(4)])
        obs=ref+[[0,0,.02],[.16,0,0],[0,0,.16],[.12,0,.10]]
        info=start99.residuals(cKDTree(ref),cKDTree(ref[:,:2]),obs)
        self.assertEqual(info["support_3d"],.25)
        self.assertEqual(info["support_xy"],.75)
        self.assertEqual(info["xy_miss"],1)
        self.assertEqual(info["z_miss"],1)
        self.assertEqual(info["mixed_miss"],1)

    def test_floor_mask_precedes_selection_of_similar_locations(self):
        from as2_agent.localization import start99
        from as2_agent.localization import map86
        rng=np.random.default_rng(353)
        obs=rng.uniform([.8,-1,.32],[4.,1.,2.6],(350,3))
        pose=np.array([-2.,.3,np.deg2rad(45)])
        true=map86.world_points(obs,pose)
        world=np.vstack((true,true+[6,0,0],true+[12,0,0]))
        grid=np.full((750,450),-1,np.int8)
        lo=np.array([-250,-200])
        grid[95:205,160:270]=0
        bank=start99.Structure(world,grid,lo)
        seeds=bank.proposals(obs)
        self.assertTrue(any(map86.close(q,pose) for q in seeds))
        self.assertTrue(all(q[0]<0 for q in seeds))
        self.assertFalse(bank.proposals(obs[:0]))

    def test_start_report_distinguishes_missing_view_from_map_placement(self):
        from as2_agent.inspection import lab85
        def message(reason,images):
            search=dict(reason=reason,vision=dict(images=images))
            review=dict(start99=search,rejected99=dict(OUTSIDE_MAP=dict(count=3)))
            return lab85.station_reason(dict(outcome="LOCALIZATION_LOST",
                    cart99=dict(fixes=0,reviews=[review])))
        self.assertIn("地图外",message("OUTSIDE_MAP",0))
        self.assertIn("视觉",message("AMBIGUOUS_POSE",3))
        self.assertIn("共同位置",message("COMMON_AMBIGUOUS_SHIFT",3))

    def test_global_clustering_ignores_one_off_alias_but_never_weakens_geometry(self):
        from as2_agent.localization import start99
        def check(x,accepted=True):
            return dict(pose=[x,0.,0.],score=.85,accepted=accepted,margin=.14 if accepted else .05)
        rows=[dict(checks=[check(5.),check(1.)]),dict(checks=[check(1.02)]),
              dict(checks=[check(.98)])]
        info=dict(frames=rows,vision={})
        np.testing.assert_allclose(start99.select_place(info,[]),[1.,0.,0.])
        rows[-1]["checks"]=[check(.98,False)]
        self.assertIsNone(start99.select_place(info,[]))
        self.assertEqual(info["reason"],"AMBIGUOUS_SHIFT")
        rows[-1]["checks"]=[check(5.)]
        self.assertIsNone(start99.select_place(info,[]))

    def test_single_borderline_scan_needs_two_strong_votes_and_all_heights(self):
        from as2_agent.localization import start99
        from unittest.mock import Mock,patch
        def trial(margins,individual=(.101,.104,.103),*,support=.99,spread=.02,height=True):
            scans=[np.full((4,3),i,dtype=float) for i in range(3)]
            def vote(m):
                return dict(reason="MATCH" if m>=.10 else "AMBIGUOUS_SHIFT",margin=m,
                            support=support,score=.87,accepted=m>=.10)
            rows=[(None,dict(reason="MATCH",checks=[dict(pose=[i*spread/2,0.,0.],**vote(m))]))
                  for i,m in enumerate(individual)]
            bank=Mock()
            bank.proposals.return_value=[np.zeros(3)]
            index=Mock()
            index.height_ok.return_value=height
            info={}
            with patch('as2_agent.localization.start99.prepare',side_effect=lambda raw:(raw,raw,None)), \
                 patch('as2_agent.localization.start99.candidates',return_value=[np.zeros(3)]), \
                 patch('as2_agent.localization.start99.fit',side_effect=rows), \
                 patch('as2_agent.localization.fine99.evaluate',side_effect=list(map(vote,margins))):
                pose=start99.resolve(bank,None,index,scans,scans,info)
            return pose,info,index.height_ok.call_count
        valid=(.0932,.1028,.1012)
        pose,info,n=trial(valid)
        self.assertIsNotNone(pose,info)
        self.assertEqual(n,6)
        self.assertEqual(info["shift_review"]["borderline"],[0])
        self.assertIsNotNone(trial(valid,valid)[0])
        self.assertIsNone(trial(valid,(.11,.098,.12))[0])
        for margins in ((.093,.093,.11),(-.08,.12,.11),(.089,.11,.13)):
            self.assertIsNone(trial(margins)[0])
        self.assertIsNone(trial(valid,spread=.08)[0])
        self.assertIsNone(trial(valid,support=.74)[0])
        self.assertIsNone(trial(valid,height=False)[0])

    def test_rgb_landmarks_without_depth_do_not_steal_paired_correspondences(self):
        from as2_agent.localization import map86
        rng=np.random.default_rng(100)
        desc=rng.integers(0,256,(24,32),dtype=np.uint8)
        xyz=rng.normal(size=(24,3))
        uv=rng.uniform(200,700,(24,2))
        refs=[dict(desc=desc,xyz=xyz)]
        measured=desc.copy()
        measured[:,1]^=1
        query=dict(uv=uv,xyz=xyz,desc=measured)
        baseline=list(map86.correspondences(refs,query))
        query["rgb"]=dict(uv=np.vstack((uv+8,uv)),desc=np.vstack((desc,measured)),
                          depth_ids=np.arange(24,48))
        both=list(map86.correspondences(refs,query))
        self.assertEqual(len(both),2)
        self.assertIsNone(both[0][3])
        np.testing.assert_allclose(both[0][2],uv+8)
        for i in (1,2,3):
            np.testing.assert_equal(both[1][i],baseline[0][i])

    def test_small_image_region_without_live_depth_only_supplies_a_search_seed(self):
        import cv2
        from as2_agent.localization import map86
        from as2_agent.localization import view99
        from unittest.mock import patch
        # Broad enough to suggest a place, too narrow for a confirmed PnP fix.
        uv=np.array([(x,y) for x in range(790,1130,30) for y in range(460,550,20)],float)
        rays=cv2.undistortPoints(uv[:,None],map86.K,map86.D).reshape(-1,2)
        rng=np.random.default_rng(8123)
        camera=np.c_[rays,np.ones(len(uv))]*rng.uniform(1.4,4.,(len(uv),1))
        body=camera@map86.RC.T+map86.TC
        pose=np.array([-3.1,1.1,-1.15])
        world=map86.world_points(body,pose)
        desc=rng.integers(0,256,(len(uv),32),dtype=np.uint8)
        self.assertEqual(map86.solve(world,uv,body)[1]["reason"],"SMALL_PATCH")
        query=dict(desc=desc[:0],uv=uv[:0],xyz=body[:0],rgb=dict(desc=desc,uv=uv,depth_ids=np.empty(0,int)))
        frames=[dict(stamp_ns=i,jpeg=bytes([i])) for i in range(3)]
        with patch('as2_agent.localization.view99.decode',return_value=query):
            rows=view99.observe([dict(xyz=world,desc=desc)],frames,propose=True)
        self.assertTrue(all(not row["pairs"] and row["pnp"] is None for row in rows))
        self.assertEqual(view99.image_seeds(rows[:1]),[])
        seeds=view99.image_seeds(rows)
        self.assertEqual(len(seeds),1)
        np.testing.assert_allclose(seeds[0]["pose"],pose,atol=.01)
        self.assertIsNone(view99.distinguish(rows,[pose,pose+[3,0,0]],{}))
        self.assertEqual(view99.review([],frames,pose,None,observations=rows)["status"],"WEAK")

    def test_occupied_locations_still_compete_but_map_exterior_does_not(self):
        from as2_agent.inspection import cart99
        from as2_agent.localization import start99
        from unittest.mock import patch
        grid=np.zeros((300,300),np.int8)
        lo=np.array([-150,-150])
        grid[166,159]=100  # only the front left corner of the rectangle
        fix=cart99.CartFix(None,(None,{},grid,lo,room()))
        outside=np.array([3.32,0.,0.])
        bad=np.zeros(3)
        good=np.array([-1.7,1.,0.])
        self.assertEqual(fix.start_issue(outside),"OUTSIDE_MAP")
        self.assertIsNone(fix.start_issue(bad))
        self.assertFalse(fix.clear_pose(bad))
        self.assertIsNone(fix.start_issue(good))
        valid=dict(score=.78,margin=.2,accepted=True,reason="MATCH")
        with patch('as2_agent.localization.lidar86.refine_scan',side_effect=lambda t,pts,q:q), \
             patch('as2_agent.localization.fine99.evaluate',return_value=valid) as evaluate:
            q,row=start99.fit(None,None,np.ones((3,3)),[outside,bad,good],
                              check_pose=fix.start_issue)
        self.assertIsNone(q)
        self.assertEqual(row["reason"],"AMBIGUOUS_POSE")
        self.assertEqual(evaluate.call_count,2)
        self.assertEqual([c["reason"] for c in row["checks"]],
                         ["OUTSIDE_MAP","MATCH","MATCH"])

    def test_distinct_stationary_scans_cluster_without_chaining_or_double_votes(self):
        from as2_agent.localization import start99
        def row(*xs):
            return dict(checks=[dict(pose=[x,0.,0.],accepted=True,score=.82,margin=.18)
                                for x in xs])
        groups=start99.clusters([row(0,.01,.02,2),row(.04,2.06),row(2.02)])
        self.assertEqual(sorted(len(g["scans"]) for g in groups),[2,3])
        chain=start99.clusters([row(0),row(.12),row(.24)])
        self.assertLess(max(len(g["scans"]) for g in chain),3)
        wrap=[row(0),row(.01),row(.02)]
        for r,yaw in zip(wrap,[179,-179,180]):
            r["checks"][0]["pose"][2]=np.deg2rad(yaw)
        self.assertEqual(len(start99.clusters(wrap)),1)

    def test_camera_can_propose_without_a_laser_fix_but_cannot_replace_geometry(self):
        from as2_agent.inspection import cart99
        from as2_agent.localization import map86
        from unittest.mock import Mock,patch
        from scipy.spatial import cKDTree
        rng=np.random.default_rng(624)
        obs=rng.uniform([.6,-.8,.3],[4,1.,2.4],(650,3))
        pose=np.array([-1.35,.5,0.])
        world=map86.world_points(obs,pose)
        uv=np.array([[x,y] for x in range(5) for y in range(5)],float)*55.
        def trial(broken=False,other=False,repeat=False,split=False,coarse=None):
            grid=np.zeros((700,500),np.int8)
            fix=cart99.CartFix(None,(None,{},grid,np.array([-350,-250]),room()))
            fix.refs=[{}]
            fix.index=Mock()
            fix.index.extended_fix.return_value=(None,dict(reason="AMBIGUOUS_POSE"))
            if coarse is not None:
                fix.index.extended_fix.side_effect=[(q,dict(reason="AMBIGUOUS_POSE" if q is None
                                                             else "MATCH")) for q in coarse]
            fix.index.height_ok.return_value=True
            rivals=[world+[3.,4.,0.]] if other else []
            fix.fine=Mock(tree=cKDTree(np.vstack([world,*rivals])))
            fix.structure=Mock()
            fix.structure.proposals.return_value=[pose+[3.,4.,0.]] if other else []
            frames=[dict(stamp_ns=i+1,jpeg=bytes([0 if repeat else i]),raw=obs+i*.0001,
                         other=None,excluded=()) for i in range(len(coarse) if coarse else 3)]
            def prepare(raw):
                return raw[::2],raw[1::2]+(3 if broken else 0),[0.,0.,-.32]
            def pairs(refs,q):
                yield 0,world[:25],uv,obs[:25]
                if split:
                    yield 1,rivals[0][:25],uv,obs[:25]
            with patch('as2_agent.localization.start99.prepare',side_effect=prepare),patch('as2_agent.localization.view99.decode',return_value={}), \
                 patch('as2_agent.localization.map86.correspondences',side_effect=pairs) as match, \
                 patch('as2_agent.localization.map86.solve',return_value=(pose,dict(reason="MATCH"))):
                result=fix.register(frames)
                self.assertLessEqual(match.call_count,3)
                return result
        q,why,report=trial()
        self.assertEqual(why,"VERIFIED",report)
        self.assertEqual(report["start99"]["vision"]["images"],3)
        np.testing.assert_allclose(q,pose,atol=.003)
        self.assertIsNone(trial(broken=True)[0])
        q,why,report=trial(other=True)
        self.assertEqual(why,"VERIFIED",report)
        np.testing.assert_allclose(q,pose,atol=.003)
        self.assertEqual(report["start99"]["selection"],"VISUAL_SUPPORT")
        self.assertIsNone(trial(other=True,repeat=True)[0])
        self.assertIsNone(trial(other=True,split=True)[0])
        q,why,info=trial(coarse=[np.array([9.,0.,0.])]*3)
        self.assertEqual(why,"VERIFIED")
        self.assertEqual(info["rejected99"]["OUTSIDE_MAP"]["count"],3)
        self.assertEqual(trial(coarse=[pose,pose,None,None,None])[1],"VERIFIED")
        self.assertIsNone(trial(coarse=[pose+[2.,0.,0.],pose,None,None,None])[0])

    def test_global_start_after_bad_height_seeds_still_needs_unique_3d_and_camera(self):
        from as2_agent.inspection import cart99
        from as2_agent.localization import lidar86
        from as2_agent.localization import map86
        from depth43 import TL,ROT
        from scipy.spatial import cKDTree
        from unittest.mock import Mock,patch
        rng=np.random.default_rng(753)
        # Two perpendicular walls with a separate return, plus the floor.
        x,z=np.mgrid[.7:4:.085,.12:2.25:.10].reshape(2,-1)
        walls=np.vstack((np.c_[x,x*0+1.1,z],np.c_[x*0+4.,x-2.9,z],
                         np.c_[x*.4+1.,x*0-1.2,z]))
        x,y=np.mgrid[.4:2.6:.08,-1.:1.:.08].reshape(2,-1)
        pts=np.vstack((walls,np.c_[x,y,x*0-.32]))
        frames=[dict(raw=(pts+rng.normal(0,.001,pts.shape)-TL)@ROT["CAD_Z90"],
                     stamp_ns=i+1,jpeg=None,other=None,excluded=()) for i in range(3)]
        grid=np.zeros((620,450),np.int8)
        q=np.array([-1.5,.5,0.])
        wrong=np.array([12.87,-10.72,-2.57])
        def trial(duplicate=False,alias=False,blocked=False,vision="WEAK"):
            world=map86.world_points(walls,q)
            if alias:
                world=np.vstack([world,world+[5.,0.,0.]])
            fix=cart99.CartFix(None,(None,{},grid,np.array([-200,-200]),room()))
            fix.index=lidar86.Index([world,world])
            fix.index.extended_fix=Mock(return_value=(None,dict(reason="HEIGHT_CONFLICT",
                    refined=[dict(pose=wrong.tolist(),support=.61,near={})])))
            fix.fine=Mock(tree=cKDTree(world+[0.,0.,.32]))
            if blocked:
                fix.clear_pose=lambda pose: False
            with patch('as2_agent.localization.view99.review',return_value=dict(status=vision,frames=[])):
                return fix.register([dict(f) for f in ([frames[0]]*3 if duplicate else frames)])
        pose,why,report=trial()
        self.assertEqual(why,"VERIFIED",report)
        self.assertEqual(report["source"],"GLIM_START")
        np.testing.assert_allclose(pose,q,atol=.025)
        pose,why,report=trial(blocked=True)
        self.assertEqual(why,"VERIFIED",report)
        self.assertTrue(report["map_overlap"])
        for args in (dict(duplicate=True),dict(alias=True),
                     dict(vision="SENSOR_CONFLICT")):
            with self.subTest(**args):
                self.assertIsNone(trial(**args)[0])


class DirectionTest(unittest.TestCase):
    def test_single_axis_wraps_but_never_blends_independent_directions(self):
        from as2_agent.localization import axis99
        self.assertAlmostEqual(axis99.single_axis([120]),120.)
        self.assertAlmostEqual(axis99.single_axis([165,0]),172.5)
        self.assertIsNone(axis99.single_axis([90,105,120]))
        self.assertIsNone(axis99.single_axis([]))

    def test_real_icp_sliding_walls_use_map_axis_and_preserve_yaw(self):
        from as2_agent.localization import axis99
        from as2_agent.localization import lidar86
        from as2_agent.localization import map86
        from as2_agent.localization import tracking96
        from scipy.spatial import cKDTree
        x,z=np.meshgrid(np.arange(70)*.05+.68,np.arange(7)*.20+.4)
        walls=np.vstack([np.c_[x.ravel(),np.full(x.size,y),z.ravel()] for y in (-1.,1.)])
        for deg in (0,90,120):
            with self.subTest(deg=deg):
                seed=np.array([.1,.45,np.deg2rad(deg)])
                expected=seed+np.r_[axis99.unit(deg-90)*.007,.002]
                actual=expected+np.r_[axis99.unit(deg)*.008,0.]
                idx=lidar86.Index.__new__(lidar86.Index)
                idx.tree=cKDTree(map86.world_points(walls,actual))
                idx.view_counts=np.ones(idx.tree.n)
                diag={}
                self.assertIsNone(tracking96.stable_fit(idx,walls,seed,diag))
                self.assertEqual(diag["weak_axes_deg"],[deg])
                previous=walls+np.random.default_rng(27).normal(0,.0005,walls.shape)
                pose=tracking96.stable_fit(idx,walls,seed,{},axis_anchor=(None,previous))
                np.testing.assert_allclose(pose,expected,atol=1e-7)

    def test_common_pose_needs_structure_or_consistent_visual_support(self):
        from unittest.mock import patch
        from as2_agent.localization import axis99
        q=np.zeros(3)
        scores=[.6]*24
        scores[8]=.77
        check=dict(accepted=False,margin=.03,score=.8,shift_scores=scores)
        rows=[(None,check,axis99.weak_angles(check,0.))]*3
        detail=dict(coarse_scatter99=dict(pca_deg=118.,separate=False))
        vision=dict(status="SUPPORT",frames=[dict(pnp=[.01,.01,0.],support=True)]*3)
        with patch('as2_agent.localization.axis99.common_checks',return_value=(rows,None)),patch(
                'as2_agent.localization.axis99.transverse',return_value=dict(ok=False,reason="SPARSE")) as patch_score:
            def attempt(status):
                return axis99.fine_anchor(None,[],q,detail,dict(vision,status=status))
            self.assertFalse(attempt("WEAK")["ok"])
            self.assertTrue(attempt("SUPPORT")["ok"])
            patch_score.return_value=dict(ok=False,margin=-.01)
            self.assertFalse(attempt("SUPPORT")["ok"])
            patch_score.return_value=dict(ok=True,margin=.12)
            self.assertTrue(attempt("WEAK")["ok"])
            rows[0]=(None,check,[0.])
            self.assertFalse(attempt("SUPPORT")["ok"])

    def test_fresh_shift_after_three_agreeing_fine_fixes(self):
        """Reproduce seq 272's decision path with controlled fresh ICP motion."""
        from concurrent.futures import Future
        from unittest.mock import Mock,patch
        from as2_agent.localization import axis99
        from as2_agent.inspection import cart99
        from depth43 import ROT,TL
        q=np.array([-3.060894,.112962,-1.002445])
        a,b=axis99.unit(120),axis99.unit(30)
        fresh=q+np.r_[.02*a+.01*b,.012]
        expected=q+np.r_[.01*b,.012]
        coarse=[[-3.0834,.1594,-1.0137],[-3.0789,.1376,-1.0094],[-3.0937,.0281,-.9813]]
        pts=np.random.default_rng(272).uniform([1,-2,.3],[5,2,2.2],(4000,3))
        raw=(pts-TL)@ROT["CAD_Z90"]
        def attempt(axes=(120,),*,duplicate=False,vision="WEAK",different=False,
                    support=1.,margin=.0382,distinct=False,common=True,drift=None,
                    held_conflict=False,coarse_alias=False,repeated_latest=False):
            pool=Mock()
            job=pool.submit.return_value=Future()
            fix=cart99.CartFix(pool,(None,{},None,None,room()))
            fix.index,fix.fine=Mock(),Mock()
            fix.index.tree.n=6000
            guesses=coarse.copy()
            if coarse_alias:
                guesses[1]=[-3.01,5.02,-2.6]
            fix.index.extended_fix.side_effect=[
                (None,dict(reason="AMBIGUOUS_SHIFT",refined=[dict(pose=p)])) for p in guesses]
            fixes=[q.copy() for _ in range(3)]
            if different:
                fixes[2][1]+=4.86
            fix.fine.frame.side_effect=[(p,dict(reason="MATCH",height_m=.32)) for p in fixes]
            fix.index.refine_3d.return_value=fresh.copy() if drift is None else q+np.r_[drift,.012]
            def height(points,pose,diag):
                diag.update(support=support,height_support=[1.,1.,1.])
                return True
            fix.index.height_ok.side_effect=height
            fix.clear_pose=lambda pose:True
            def shift(tree,points,pose,diag):
                diag.update(shift_margin=margin,weak_axes_deg=list(axes))
                if held_conflict and "support" in diag and "points" not in diag:
                    diag.update(shift_margin=-.01)
                return distinct
            def tick(i):
                if repeated_latest and i==4:
                    offset=3
                else:
                    offset=0 if duplicate and i<4 else i
                return fix.update(i*100_000_000,1,[0.,0.,0.],[0.]*3,
                                  raw+offset*1e-6,None)
            check=dict(reason="MATCH",accepted=True,margin=.15) if common else dict(
                reason="WEAK_STRUCTURE",accepted=False)
            with patch('as2_agent.localization.view99.review',return_value=dict(status=vision,frames=[])),patch(
                    'as2_agent.mapping.survey87.ViewHistory.distinct',side_effect=shift),patch(
                    'as2_agent.localization.fine99.evaluate',return_value=check):
                for i in range(1,4):
                    self.assertIsNone(tick(i))
                register,burst=pool.submit.call_args.args
                job.set_result(register(burst))
                return tick(4),fix
        pose,fix=attempt()
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(pose,expected,atol=1e-9)
        self.assertEqual(fix.history[-1]["fresh_check"]["constrained_deg"],120.)
        self.assertEqual(fix.axis_anchor[0],120.)
        self.assertEqual(fix.last_check["points"],600)
        self.assertEqual(fix.last_check["relative_points"],[1800,1800])
        # The 5 cm component is discarded. Only the 1 cm update is applied.
        np.testing.assert_allclose(attempt(drift=.05*a+.01*b)[0],expected,atol=1e-9)
        np.testing.assert_allclose(attempt(distinct=True)[0],fresh)
        for kwargs in (dict(axes=[90,120]),dict(margin=0.),dict(support=.89),
                       dict(duplicate=True),dict(vision="SENSOR_CONFLICT"),
                       dict(different=True),dict(common=False),dict(drift=.05*b),
                       dict(drift=.05*a,held_conflict=True),dict(coarse_alias=True),
                       dict(repeated_latest=True)):
            with self.subTest(**kwargs):
                self.assertIsNone(attempt(**kwargs)[0])

    def test_rejected_height_probe_is_not_reported_as_a_slide(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock
        from as2_agent.inspection import lab85
        fix=CartFix(None,(None,{},None,None,None))
        fix.index=Mock()
        row=dict(pose=[1.,2.,0.],support=.81,height_support=[.7,.85,.9],height_reason="OK",
                 near=dict(support=.5,height_support=[.4,.6,.5],height_reason="TOTAL_SUPPORT"))
        fix.index.extended_fix.return_value=(None,dict(reason="HEIGHT_CONFLICT",search_m=6.,
                                                       refined=[row]))
        frames=[dict(raw=np.ones((4,3)),other=None) for _ in range(3)]
        pose,why,report=fix.register(frames)
        self.assertIsNone(pose)
        self.assertEqual(why,"NO_CONSENSUS")
        self.assertEqual(report["height99"][0]["near"]["support"],.5)
        self.assertEqual(report["height99"][0]["pose"],row["pose"])
        message=lab85.station_reason(dict(outcome="LOCALIZATION_LOST",
                                          cart99=dict(fixes=0,reviews=[report])))
        self.assertIn("高度",message)
        self.assertIn("整体重合不足 3 帧",message)

    def test_height_diagnostics_distinguish_sparse_layers_and_wrong_location(self):
        from as2_agent.localization.lidar86 import Index
        x=np.linspace(1.,4.,90)
        low=np.c_[x,x*0,x*0+.36]
        mid=low[:30]+[0.,0.,.96]
        index=Index([np.vstack((low,mid))])
        for scan,reason in [(np.vstack((low,mid)),"OK"),
                            (np.vstack((low,mid[:29])),"SPARSE_BANDS"),
                            (np.vstack((low,mid+[0.,1.,0.])),"BAND_SUPPORT"),
                            (np.vstack((low,mid))+[0.,1.,0.],"TOTAL_SUPPORT")]:
            with self.subTest(reason=reason):
                diag={}
                self.assertEqual(index.height_ok(scan,np.zeros(3),diag),reason=="OK")
                self.assertEqual(diag["height_reason"],reason)
                self.assertEqual(diag["height_counts"],[90,len(scan)-90,0])

    def test_three_scans_are_required_even_with_vision(self):
        from as2_agent.localization import axis99
        from unittest.mock import patch
        from depth43 import ROT,TL
        raw=(np.ones((3,3))-TL)@ROT["CAD_Z90"]
        q=np.zeros(3)
        detail=dict(axis99=dict(axis_deg=90.),coarse_scatter99=dict(pca_deg=None),
                    heights99=[.32]*3,coarse99=[dict(pose=q)]*3,fine_best99=[dict(pose=q)]*3)
        self.assertFalse(axis99.verify(None,[raw]*3,q,detail,True)[0])
        scans=[raw+i*.001 for i in range(3)]
        scores=[.6]*24
        scores[6]=.79
        row=dict(reason="AMBIGUOUS_SHIFT",margin=.01,score=.8,shift_scores=scores,accepted=False)
        with patch('as2_agent.localization.fine99.evaluate',return_value=row),patch('as2_agent.localization.axis99.transverse',return_value=dict(ok=False)):
            self.assertFalse(axis99.verify(None,scans,q,detail,False)[0])
            self.assertTrue(axis99.verify(None,scans,q,detail,True)[0])
            scores[12]=.79
            self.assertFalse(axis99.verify(None,scans,q,detail,True)[0])

    def test_stationary_diagnostics_reset_on_remote_turn_or_expiry(self):
        from as2_agent.inspection.cart99 import CartFix
        fix=CartFix(None,None)
        q=np.zeros(3)
        report=dict(coarse99=[dict(pose=q.tolist())]*3)
        for _ in range(9):
            fix.record_scatter(1,q,report)
        self.assertEqual(report["stationary99"]["count"],27)
        for when,pose in [(101,np.array([0.,0.,.2])),(1_000_000_101,q)]:
            fix.axis_anchor=(90.,np.ones((600,3)))
            fix.axis_origin=(1,q,100)
            fix.check_stationary(1,when,pose,q)
            self.assertIsNone(fix.axis_anchor)
            self.assertFalse(fix.stationary_guesses)

    def test_repeated_view_does_not_drop_same_half_twice(self):
        from as2_agent.inspection.cart99 import CartFix
        fix=CartFix(None,None)
        q=np.zeros(3)
        points=np.column_stack((np.arange(600),np.zeros((600,2))))
        for i in (100,200):
            fix.remember_view(1,i,q,q,points)
        pair=fix.context_for(1,300,q)[2]
        np.testing.assert_array_equal(np.sort(pair[:,0]),np.arange(600))

    def test_dense_retry_only_at_start_with_positive_pair(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import patch
        fix=CartFix(None,(None,None,None,None,None))
        fix.clear_pose=lambda pose:True
        def register(index,points,seed,diag,**kwargs):
            if len(points)==1800:
                return seed
            diag.update(recent_pair=True,combined_margin=.0368,shift_margin=.0384)
        with patch('as2_agent.inspection.cart99.static_centroids',return_value=np.ones((2000,3))),patch(
                'as2_agent.inspection.semantic85.in_room',return_value=False),patch('as2_agent.localization.tracking96.stable_fit',side_effect=register):
            self.assertIsNotNone(fix.correct(None,np.zeros(3)))
            self.assertEqual(fix.last_check["points"],1800)
            fix.fixes=6
            self.assertIsNone(fix.correct(None,np.zeros(3)))
            self.assertEqual(fix.last_check["points"],600)

    def test_pca_rotated_corridor_and_two_places(self):
        from as2_agent.localization import axis99
        a=np.array([np.cos(.8),np.sin(.8),0.])
        points=np.linspace(-.08,.08,27)[:,None]*a
        dist=axis99.profile(points)
        self.assertAlmostEqual(dist["pca_deg"],np.degrees(.8),places=2)
        self.assertEqual(dist["groups"],[27])
        points[12:]+=a
        self.assertTrue(axis99.profile(points)["separate"])
        self.assertIsNone(axis99.profile(np.zeros((3,3)))["pca_deg"])

    def test_cross_surfaces_require_real_independent_structure(self):
        from as2_agent.localization import axis99
        from scipy.spatial import cKDTree
        x,z=np.mgrid[-2:2:.09,.5:2.3:.09].reshape(2,-1)
        wall=np.column_stack((x,x*0,z))
        self.assertFalse(axis99.transverse(cKDTree(wall),wall,0.,[0.,np.pi])["ok"])
        corner=wall[:,[1,0,2]]
        self.assertTrue(axis99.transverse(cKDTree(corner),corner,0.,[0.,np.pi])["ok"])
        repeated=np.vstack([corner,corner+[.25,0.,0.]])
        self.assertFalse(axis99.transverse(cKDTree(repeated),corner,0.,[0.,np.pi])["ok"])

    def test_visual_fusion_only_along_weak_direction(self):
        from as2_agent.localization import axis99
        q=np.array([1.,2.,.1])
        rows=[dict(pnp=[1.025,2.08,.12],support=True) for _ in range(2)]
        info=dict(status="SUPPORT",frames=rows+[dict(pnp=None,support=False)])
        fused=axis99.visual_fix(q,90.,info)
        np.testing.assert_allclose(fused,[1.,2.08,.1])
        self.assertIsNone(axis99.visual_fix(q,90.,dict(info,status="WEAK")))
        rows[0]["pnp"]=None
        self.assertIsNone(axis99.visual_fix(q,90.,info))

    def test_stationary_shift_requires_lidar_and_independent_evidence(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock,patch
        fix=CartFix(None,(None,{},None,None,None))
        fix.fine=Mock()
        fix.index=Mock()
        q=np.array([1.,2.,0.])
        frames=[dict(raw=np.ones((10,3))*i,other=None,excluded=[],stamp_ns=i+1) for i in range(3)]
        shift=dict(reason='AMBIGUOUS_SHIFT',refined=[dict(pose=q.tolist(),surface=dict(margin=.03))])
        fix.index.extended_fix.return_value=(None,shift)
        scores=[.60]*24
        scores[6]=scores[18]=.77
        best=dict(score=.8,margin=.03,shift_scores=scores,pose=q.tolist())
        fine=dict(reason="AMBIGUOUS_SHIFT",checks=[best],height_m=.32)
        fix.fine.frame.return_value=(None,fine)
        with patch('as2_agent.localization.view99.review') as review,patch('as2_agent.localization.axis99.verify') as verify:
            review.return_value=dict(status="WEAK",frames=[])
            verify.return_value=(False,[])
            self.assertIsNone(fix.register(frames)[0])
            np.testing.assert_allclose(review.call_args.args[2],q)
            verify.return_value=(True,[dict(ok=True)]*3)
            pose,why,report=fix.register(frames)
            self.assertEqual(why,"VERIFIED")
            self.assertEqual(report["source"],"AXIS_FUSION")
            np.testing.assert_allclose(pose,q)
            review.return_value=dict(status="SENSOR_CONFLICT",frames=[])
            self.assertIsNone(fix.register(frames)[0])
            review.return_value=dict(status="WEAK",frames=[])
            best["pose"]=[1.,-6.,0.]
            self.assertIsNone(fix.register(frames)[0])
            best["pose"]=q.tolist()
            scores[0]=.78
            self.assertIsNone(fix.register(frames)[0])
            scores[0]=.60
            fix.fine.frame.side_effect=[(None,fine)]*2+[(None,dict(reason="AMBIGUOUS_POSE"))]
            self.assertIsNone(fix.register(frames)[0])

    def test_stationary_anchor_cannot_substitute_for_current_scan(self):
        from as2_agent.localization import tracking96
        from as2_agent.localization import lidar86
        from scipy.spatial import cKDTree
        from unittest.mock import patch
        pts=np.random.default_rng(19).uniform([.8,-2.,.2],[4.,2.,2.2],(600,3))
        index=lidar86.Index.__new__(lidar86.Index)
        index.tree=cKDTree(pts)
        index.view_counts=np.ones(len(pts))
        def check(old,angle,margin=.02):
            def weak(tree,points,pose,diag):
                diag.update(shift_margin=margin,weak_axes_deg=[angle])
                return False
            with patch('as2_agent.mapping.survey87.ViewHistory.distinct',side_effect=weak):
                return tracking96.stable_fit(index,pts,np.zeros(3),axis_anchor=(90.,old))
        np.testing.assert_allclose(check(pts,90.),np.zeros(3),atol=1e-7)
        self.assertIsNone(check(pts,0.))
        self.assertIsNone(check(pts,90.,0.))
        self.assertIsNone(check(pts+[0,.09,0],90.))


class PatrolTest(unittest.TestCase):
    def test_live_tracking_bridges_weak_shift_only_with_current_geometry(self):
        from as2_agent.localization import tracking96
        from as2_agent.localization import lidar86
        from scipy.spatial import cKDTree
        from unittest.mock import patch
        pts=np.random.default_rng(7).uniform([.8,-2.,.2],[4.,2.,2.2],(600,3))
        index=lidar86.Index.__new__(lidar86.Index)
        index.tree=cKDTree(pts)
        index.view_counts=np.ones(index.tree.n)
        zero=np.zeros(3)
        def check(old,margin,tracking):
            def weak(tree,points,pose,diag):
                diag["shift_margin"]=margin
                return False
            info={}
            with patch('as2_agent.mapping.survey87.ViewHistory.distinct',side_effect=weak):
                return tracking96.stable_fit(index,pts,zero,info,context=(zero,zero,old),
                                             tracking=tracking),info
        p,info=check(pts,.0286,True)
        np.testing.assert_allclose(p,zero,atol=1e-8)
        self.assertTrue(info["relative_icp"])
        self.assertIsNone(check(pts,.0286,False)[0])
        self.assertIsNone(check(pts,0.,True)[0])
        self.assertIsNone(check(pts+[0,.09,0],.0286,True)[0])

    def test_live_tracking_cannot_renew_its_own_anchor(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import patch
        fix=CartFix(None,None)
        fix.index=object()
        zero=np.zeros(3)
        fix.fixes=8
        fix.predictor.anchor(1,.2,zero,zero)
        for stamp in (100000000,200000000):
            fix.remember_view(1,stamp,zero,zero,np.ones((600,3)))
        def continuous(raw,seed):
            if fix.context is None:return None
            fix.new_points=np.ones((600,3))
            fix.last_check=dict(relative_icp=True)
            return seed
        with patch.object(fix,"correct",side_effect=continuous):
            for i in range(3,12):
                self.assertIsNotNone(fix.update(i*100000000,1,zero,zero,np.ones((600,3)),None))
            self.assertEqual(len(fix.views),2)
            self.assertIsNone(fix.update(1200000000,1,zero,zero,np.ones((600,3)),None))
            self.assertEqual(fix.reason,"HOLD_FIX")
    def test_local_recovery_preserves_distant_structure_around_exclusion(self):
        from as2_agent.inspection.cart99 import static_centroids
        from depth43 import ROT, TL, project_pair
        xyz=np.array([[2.,0.,.4],[4.,-2.,.5],[7.,2.,.8],[8.6,0.,.9],[10.,0.,1.]])
        raw=(xyz-TL)@ROT["CAD_Z90"]
        _,_,uv,_=project_pair(raw)
        x,y=uv[0]
        kept=static_centroids(raw,[(x-30,y-30,x+30,y+30)])
        np.testing.assert_allclose(kept[np.argsort(kept[:,0])],xyz[1:4],atol=1e-10)

    def test_same_heading_context_needs_two_recent_independent_views(self):
        from as2_agent.inspection.cart99 import CartFix
        fix=CartFix(None,None)
        xyz=np.ones((600,3))
        base=np.zeros(3)
        fix.remember_view(2,100000000,base,base,xyz)
        self.assertIsNone(fix.context_for(2,200000000,base))
        fix.remember_view(2,200000000,base,base,xyz)
        self.assertIsNotNone(fix.context_for(2,300000000,base))
        self.assertIsNone(fix.context_for(2,300000000,np.array([.18,0.,0.])))
        self.assertIsNone(fix.context_for(2,900000000,base))
        self.assertIsNone(fix.context_for(3,300000000,base))

    def test_turn_past_corner_resolves_slide_with_real_icp(self):
        from scipy.spatial import cKDTree
        from as2_agent.localization import lidar86
        from as2_agent.localization import map86
        from as2_agent.localization import tracking96
        def wall(length):
            return np.array([(x,2.,z) for x in np.linspace(-length,length,40*length+1)
                             for z in (.25,.55,1.05,1.4,1.85,2.2)])
        reference=wall(3)
        index=lidar86.Index.__new__(lidar86.Index)
        index.tree=cKDTree(np.vstack((reference,reference[:,[1,0,2]])))
        index.view_counts=np.ones(index.tree.n)
        seed=np.zeros(3)
        live=wall(2)
        self.assertIsNone(tracking96.stable_fit(index,live,seed))
        turn=np.array([0.,0.,np.pi/2])
        previous=map86.world_points(live[:,[1,0,2]],-turn)
        context=(seed,turn,previous)
        info={}
        pose=tracking96.stable_fit(index,live,seed,info,context=context)
        np.testing.assert_allclose(pose,seed,atol=1e-6)
        self.assertTrue(info["multi_view"])
        self.assertIsNone(tracking96.stable_fit(index,live+[0,0,3],seed,context=context))

    def test_relapse_at_deadline_marks_recovery_expired(self):
        from as2_agent.inspection.cart99 import CartFix, RECOVERY_NS
        fix=CartFix(None,None)
        fix.index=object()
        fix.fixes=2
        fix.recovery_start=100
        fix.retry("LOCALIZATION_LOST",100+RECOVERY_NS,np.zeros(3),None)
        self.assertTrue(fix.expired)
        self.assertIsNone(fix.review)

    def test_turn_uses_independent_recent_view_only_for_shift(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock,patch
        from as2_agent.localization import tracking96
        fix=CartFix(None,None)
        xyz=np.ones((600,3))
        anchor=np.array([1.,2.,.2])
        fix.remember_view(3,100,anchor,anchor,xyz)
        self.assertIsNone(fix.context_for(3,200,anchor))
        pose=np.array([1.,2.,.65])
        context=fix.context_for(3,200,pose)
        self.assertIsNotNone(context)
        self.assertIsNone(fix.context_for(4,200,pose))
        self.assertIsNone(fix.context_for(3,6_000_000_200,pose))
        index=Mock()
        index.tree.n=600
        index.refine_3d.return_value=pose
        index.height_ok.return_value=True
        info={}
        with patch('as2_agent.mapping.survey87.ViewHistory.distinct',side_effect=[False,True]) as distinct:
            out=tracking96.stable_fit(index,xyz,pose,info,context=context)
            np.testing.assert_allclose(out,pose)
            self.assertTrue(info["multi_view"])
            self.assertEqual(len(distinct.call_args.args[1]),1200)
        index.height_ok.return_value=False
        with patch('as2_agent.mapping.survey87.ViewHistory.distinct',return_value=True) as distinct:
            self.assertIsNone(tracking96.stable_fit(index,xyz,pose,context=context))
            distinct.assert_not_called()
        index.height_ok.return_value=True
        with patch('as2_agent.mapping.survey87.ViewHistory.distinct',side_effect=[False,False]):
            self.assertIsNone(tracking96.stable_fit(index,xyz,pose,context=context))

    def test_recovery_uses_anchor_then_two_of_three_scans(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock,patch
        fix=CartFix(None,(None,None,None,None,None))
        fix.index=Mock()
        fix.refs=[]
        fix.index.extended_fix.return_value=(None,dict(reason="LOW_SCORE"))
        poses=[np.array([2.,3.+dy,np.pi/2]) for dy in (0,.01,.02)]
        frames=[dict(raw=np.ones((5,3)),other=None,jpeg=None,excluded=(),
                     local_seed=q,odom=np.array([.01*i,0.,0.])) for i,q in enumerate(poses)]
        with patch('as2_agent.localization.tracking96.stable_fit',side_effect=[poses[0],None,poses[2]]) as fit:
            pose,reason,report=fix.register(frames)
        fix.index.extended_fix.assert_not_called()
        self.assertEqual(reason,"VERIFIED")
        self.assertEqual(report["source"],"LOCAL_ICP")
        self.assertEqual(report["votes"],[0,2])
        self.assertEqual(fit.call_count,3)
        np.testing.assert_allclose(pose,poses[2],atol=1e-6)

    def test_weak_local_geometry_must_fall_back_without_odom_vote(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock,patch
        fix=CartFix(None,(None,None,None,None,None))
        fix.index=Mock()
        fix.index.extended_fix.return_value=(None,dict(reason='LOW_SCORE'))
        frames=[dict(raw=np.ones((5,3)),other=None,jpeg=None,excluded=(),
                     local_seed=np.zeros(3),odom=np.zeros(3)) for _ in range(3)]
        with patch('as2_agent.localization.tracking96.stable_fit',return_value=None):
            pose,reason,report=fix.register(frames)
        self.assertIsNone(pose)
        self.assertEqual(reason,'NO_CONSENSUS')
        self.assertEqual(fix.index.extended_fix.call_count,3)
        self.assertEqual(report['local_votes'],[])

    def test_consecutive_recovery_failures_share_one_deadline(self):
        from as2_agent.inspection.cart99 import CartFix
        from concurrent.futures import Future
        from unittest.mock import Mock
        pool=Mock()
        fix=CartFix(pool,None)
        fix.index=Mock()
        fix.predictor.anchor(1,0.,np.zeros(3),np.zeros(3))
        fix.fixes=1
        fix.correct=Mock(return_value=None)
        def tick(i):
            return fix.update(i*100_000_000,1,np.zeros(3),np.zeros(3),np.ones((5,3)),None)
        def complete(seed):
            job=pool.submit.return_value=Future()
            job.set_result((seed,"VERIFIED" if seed is not None else "NO_CONSENSUS"))
        self.assertIsNone(tick(1))
        self.assertIsNone(tick(2))
        complete(None)
        for i in range(3,7):self.assertIsNone(tick(i))
        self.assertEqual(fix.reason,"RELOCALIZING")
        complete(np.zeros(3))
        for i in range(7,11):self.assertIsNone(tick(i))
        self.assertEqual(fix.reason,"RELOCALIZING")
        fix.correct.return_value=np.zeros(3)
        for i in range(11,14):self.assertIsNone(tick(i))
        np.testing.assert_allclose(tick(14),np.zeros(3))
        fix.correct.return_value=None
        for i in (15,16):self.assertIsNone(tick(i))
        self.assertEqual(fix.reason,'RELOCALIZING')
        pool.submit.return_value=Future()
        for i in range(17,302):self.assertIsNone(tick(i))
        self.assertIsNone(tick(302))
        self.assertEqual(fix.reason,'LOCALIZATION_LOST')
        self.assertIsNone(fix.job)

    def test_late_station_frame_keeps_job_but_cannot_consume_fix(self):
        from as2_agent.inspection.cart99 import CartFix
        from concurrent.futures import Future
        from unittest.mock import Mock
        pool=Mock()
        job=pool.submit.return_value=Future()
        fix=CartFix(pool,None)
        fix.correct=Mock(return_value=np.zeros(3))
        def tick(i,raw):
            return fix.update(i*100_000_000,1,[0.,0.,0.],(.0,.0,.0),raw,None)
        raw=np.ones((4,3))
        for i in range(1,4):self.assertIsNone(tick(i,raw))
        job.set_result((np.zeros(3),'VERIFIED'))
        self.assertIsNone(tick(4,None))
        self.assertEqual(fix.fixes,0)
        fix.correct.assert_not_called()
        np.testing.assert_allclose(tick(5,raw),np.zeros(3))
        fix.correct.assert_called_once()

    def test_incomplete_inspection_cannot_be_downgraded_to_return_only(self):
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        agent=Mock(allow_motion=True,motion_preview=False,lab_replay=False,lab_atlas=ROOT)
        agent.model.reply.return_value='{"tool":"return_home"}'
        with patch.object(lab,"agent_return_home") as home:
            incomplete=("器人的数量，并返回返回点","并返回返回点","小车和机器人的数量，最后回到返回点",
                        "数量返回固定点","检查一下，并返回","设置返回点然后返回")
            for text in incomplete:
                with self.subTest(text=text):
                    answer=lab.agent_task(agent,text)
                    self.assertEqual(answer["status"],"stopped")
                    self.assertEqual(answer["steps"],[])
                    self.assertIn(text,answer["answer"])
            self.assertEqual([c.args[0][-1]["content"] for c in agent.model.reply.call_args_list],list(incomplete))
            home.assert_not_called()
            for text in ("回到固定返回点","请回家","现在返程","返回返回点","返回","回到返回点吧"):
                home.return_value={"outcome":"RETURNED"}
                self.assertEqual(lab.agent_task(agent,text)["status"],"done",text)
            self.assertEqual(home.call_count,6)

    def test_full_count_request_reaches_qwen_and_both_sites_before_home(self):
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        agent=Mock(allow_motion=True,motion_preview=False,lab_replay=False,lab_atlas=ROOT)
        zones=["CART","ROBOT"]
        reply=dict(status="COMPLETE",completed=zones,report="index.html",return_home="RETURNED")
        with patch.object(lab,"agent_inspect",return_value=reply) as inspect, \
             patch.object(lab,"agent_return_home") as home:
            for text in ("检查小车和机器人的数量，并返回返回点","检查小车 再检查机器人数量，最后回到返回点"):
                agent.model.reply.return_value='{"tool":"inspect_lab","zones":["CART","ROBOT"],"then":"return_home"}'
                answer=lab.agent_task(agent,text)
                self.assertEqual(agent.model.reply.call_args.args[0][-1]["content"],text)
                inspect.assert_called_with(agent,text,zones,require_home=True)
                self.assertEqual([s["action"]["tool"] for s in answer["steps"]],["inspect_lab","return_home"])
            agent.model.reply.return_value='{"tool":"return_home"}'
            self.assertEqual(lab.agent_task(agent,text)["status"],"stopped")
            home.assert_not_called()
            self.assertEqual(inspect.call_count,2)

    def test_home_tool_dispatches_only_saved_station(self):
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        agent=Mock(allow_motion=True,motion_preview=False,lab_replay=False,lab_atlas=ROOT)
        agent.model.reply.return_value='{"tool":"return_home"}'
        home=dict(pose=[1.,2.,0.])
        with patch.object(lab,"selected_map",return_value=(ROOT,{})), \
             patch.object(p,"read_home",return_value=home), \
             patch.object(lab,"station_session",return_value=([],dict(outcome="RETURNED"))) as visit:
            result=lab.agent_task(agent,"笨笨，返回定好的返回地点")
            self.assertEqual(result["status"],"done")
            self.assertEqual(result["steps"][0]["result"]["radius_m"],.30)
            visit.assert_called_once_with({},"HOME","visit",agent.video.interface,agent.video.domain,
                                         live=True,atlas=ROOT,home_id=lab.dataset_id(home),
                                         recovery_model=agent.model)
            visit.reset_mock()
            for command in ("不要返回固定点","怎么返回定好的返回地点","回到返回点吗","检查小车数量并返回固定点"):
                self.assertEqual(lab.agent_task(agent,command)["status"],"stopped")
            agent.model.reply.return_value='{"tool":"return_home","pose":[0,0,0]}'
            self.assertEqual(lab.agent_task(agent,"回家")["status"],"stopped")
            visit.assert_not_called()

    def test_model_receives_the_whole_turn_before_any_site_or_return_check(self):
        import tempfile
        from as2_agent.agent.runner import Agent
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        zones=["ROBOT","EXT-A","EXT-B","EXT-C"]
        command="检查机器人数量和三个灭火器是否还在原地，最后返回返回点"
        reply=dict(status="COMPLETE",report="index.html",completed=zones,return_home="RETURNED")
        with tempfile.TemporaryDirectory() as tmp,patch.object(lab,"agent_inspect",return_value=reply) as inspect, \
             patch.object(lab,"agent_return_home") as home:
            agent=Agent(Mock(),tmp,"as2",allow_motion=True)
            agent.lab_atlas=ROOT
            agent.call=Mock(side_effect=AssertionError("unexpected camera search"))
            agent.model.reply.return_value='{"tool":"inspect_lab","zones":["ROBOT","EXT-A","EXT-B","EXT-C"],"then":"return_home"}'
            answer=agent.ask(command)
            self.assertEqual(answer["status"],"done",answer)
            inspect.assert_called_once_with(agent,command,zones,require_home=True)
            self.assertEqual([s["action"]["tool"] for s in answer["steps"]],["inspect_lab","return_home"])
            prompt=agent.model.reply.call_args.args[0][0]["content"]
            for tool in ("find","inspect_lab","return_home","follow_described_person"):
                self.assertIn(tool,prompt)
            for name in lab.ZONE_NAMES:
                self.assertIn(name,prompt)
            # Never invent a return grant or accept an unregistered stop.
            for text,raw in ((command,'{"tool":"return_home"}'),
                             (command,'{"tool":"inspect_lab","zones":["EXT-D"]}'),
                             ("检查三个灭火器是否还在原地",'{"tool":"inspect_lab","zones":["EXT-A","EXT-B","EXT-C"],"then":"return_home"}'),
                             ("原地检查三个灭火器",'{"tool":"inspect_lab","zones":["EXT-A","EXT-B","EXT-C"],"then":"return_home"}'),
                             ("不要返回固定点",'{"tool":"return_home"}'),
                             ("别拍照",'{"tool":"photo"}')):
                with self.subTest(text=text,raw=raw):
                    agent.model.reply.reset_mock()
                    agent.model.reply.return_value=raw
                    result=agent.ask(text)
                    self.assertEqual(result["status"],"stopped")
                    self.assertEqual(result["steps"],[])
                    messages=agent.model.reply.call_args_list[0].args[0]
                    self.assertEqual(messages[-1],dict(role="user",content=text))
                    self.assertEqual(messages[0]["content"],prompt)
            self.assertEqual(inspect.call_count,1)
            home.assert_not_called()

    def test_camera_proposal_is_not_rewritten_by_station_keywords(self):
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        agent=Mock(allow_motion=True)
        with patch.object(lab,"agent_inspect") as inspect:
            for command in ("检查红箱旁的灭火器是否还在原地","三个灭火是否还在原地"):
                agent.model.reply.return_value='{"tool":"find","target":"灭火器"}'
                self.assertIsNone(lab.agent_task(agent,command))
                self.assertEqual(agent.model.reply.call_args.args[0][-1],dict(role="user",content=command))
            self.assertEqual(agent.model.reply.call_count,2)
            inspect.assert_not_called()

    def test_return_question_is_not_an_asset_question(self):
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        agent=Mock(allow_motion=True,motion_preview=False,lab_replay=False,lab_atlas=ROOT)
        agent.model.reply.return_value='{"tool":"inspect_lab","zones":["EXT-A","EXT-B","EXT-C"],"then":"return_home"}'
        with patch.object(lab,"agent_inspect") as inspect:
            for text in ("检查三个灭火器是否还在原地，是否返回固定点",
                         "检查三个灭火器是否还在原地，有就返回固定点",
                         "检查三个灭火器是否还在原地，最后不要返回固定点",
                         "原地检查三个灭火器是否还在原地，最后返回固定点",
                         "只读检查三个灭火器是否还在原地，最后返回固定点",
                         "是否检查三个灭火器是否还在原地，最后返回固定点"):
                with self.subTest(text=text):
                    self.assertEqual(lab.agent_task(agent,text)["status"],"stopped")
                    self.assertEqual(agent.model.reply.call_args.args[0][-1]["content"],text)
            inspect.assert_not_called()

    def test_room_questions_preserve_explicit_return_order(self):
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        for command,check,home in (
                ("检查会议室是否有人、是否开灯，检查完成后返回固定点","both",True),
                ("检查会议室内是否有人，然后返回固定点","people",True),
                ("检查会议室的灯是否开着并返回固定点","light",True),
                ("检查会议室是否有人、是否开灯","both",False)):
            agent=Mock(allow_motion=True,allow_photo=True,motion_preview=False,lab_replay=False,lab_atlas=ROOT,out=ROOT)
            action=dict(tool="inspect_lab",zones=["MEETING"],room_check=check)
            if home:action["then"]="return_home"
            agent.model.reply.return_value=json.dumps(action)
            reply=dict(status="COMPLETE",completed=["MEETING"],zones={},pending=0,mismatches=0)
            if home:reply["return_home"]=dict(outcome="RETURNED")
            with self.subTest(command=command),patch.object(lab,"selected_map",return_value=(ROOT,{})), \
                 patch.object(lab,"authorize"),patch.object(lab,"inspection",return_value=(ROOT,reply)) as inspect:
                result=lab.agent_task(agent,command)
                self.assertEqual(result["status"],"done",result["answer"])
                self.assertEqual(agent.model.reply.call_args.args[0][-1]["content"],command)
                inspect.assert_called_once_with(["MEETING"],agent.model,agent.video,move=True,manual=False,
                                                room_check=check,require_home=home,atlas=ROOT)
                self.assertEqual([s["action"]["tool"] for s in result["steps"]],
                                 ["inspect_lab","return_home"] if home else ["inspect_lab"])

    def test_room_questions_cannot_authorize_uncertain_return(self):
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        agent=Mock(allow_motion=True,motion_preview=False,lab_replay=False,lab_atlas=ROOT)
        agent.model.reply.return_value='{"tool":"inspect_lab","zones":["MEETING"],"then":"return_home"}'
        with patch.object(lab,"agent_inspect") as inspect,patch.object(lab,"agent_return_home") as home:
            for command in ("是否返回固定点","是否检查会议室并返回固定点",
                            "检查会议室是否有人，检查完成后是否返回固定点",
                            "检查会议室是否有人，再决定是否返回固定点",
                            "检查会议室是否有人，不要返回固定点",
                            "检查会议室是否有人，如果没人就返回固定点",
                            "检查会议室是否有人，有人就返回固定点",
                            "检查会议室是否有人要求返回固定点",
                            "检查会议室是否有人返回固定点",
                            "检查会议室是否开灯，并返回固定点吗"):
                with self.subTest(command=command):
                    self.assertEqual(lab.agent_task(agent,command)["status"],"stopped")
                    self.assertEqual(agent.model.reply.call_args.args[0][-1]["content"],command)
            inspect.assert_not_called()
            home.assert_not_called()

    def test_inspection_and_home_are_logged_once_in_order(self):
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        agent=Mock(allow_motion=True,motion_preview=False,lab_replay=False,lab_atlas=ROOT)
        agent.model.reply.return_value='{"tool":"inspect_lab","zones":["CART"],"then":"return_home"}'
        reply=dict(status="COMPLETE",report="index.html",return_home="RETURNED",completed=["CART"])
        with patch.object(lab,"agent_inspect",return_value=reply) as inspect, \
             patch.object(lab,"station_session") as extra:
            result=lab.agent_task(agent,"检查小车数量，并返回定好的返回地点")
            self.assertEqual([step["action"]["tool"] for step in result["steps"]],["inspect_lab","return_home"])
            inspect.assert_called_once()
            extra.assert_not_called()

    def test_cached_2d_proof_is_one_vote(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock
        fix=CartFix(None,None)
        fix.index=Mock()
        fix.fixes=6
        fix.predictor.anchor(1,0.,np.zeros(3),np.zeros(3))
        fix.correct=Mock(return_value=np.zeros(3))
        for i in range(1,6):
            self.assertIsNotNone(fix.update(i*100_000_000,1,[0.,0.,0.],[0.,0.,0.],
                    np.zeros((1,3)),[9.,9.,0.],peer_stamp=100_000_000))
        self.assertIsNone(fix.review)
        self.assertEqual(sum(fix.disagreements),1)

    def test_split_start_collects_only_two_extra_scans(self):
        from as2_agent.inspection.cart99 import CartFix
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import Mock
        with ThreadPoolExecutor(max_workers=1) as pool:
            fix=CartFix(pool,(None,{},None,None,None))
            fix.index=Mock()
            fix.refs=[]
            fix.correct=Mock(side_effect=lambda raw,seed:seed)
            poses=[np.array([x,0.,0.]) for x in (1.,8.,1.02,8.,1.04)]
            fix.index.extended_fix.side_effect=[(p,dict(reason="MATCH")) for p in poses]
            def tick(i):
                value=fix.update(i*100_000_000,1,np.zeros(3),np.zeros(3),np.ones((300,3)),None)
                if fix.job:fix.job.result(timeout=2)
                return value
            for i in range(1,7):self.assertIsNone(tick(i))
            np.testing.assert_allclose(tick(7),[1.02,0,0])
            self.assertEqual(fix.index.extended_fix.call_count,5)
            self.assertEqual(fix.history[-1]['votes'],[0,2,4])
            self.assertEqual(fix.correct.call_count,1)

    def test_stationary_majority_rejects_outliers_and_ties(self):
        from as2_agent.localization.view99 import majority
        a=[0.,0.,np.pi-.01]
        b=[.03,.02,-np.pi+.01]
        wrong=[16.,2.,.2]
        chosen,votes=majority([wrong,a,b,wrong,a])
        self.assertEqual(votes,(1,2,4))
        np.testing.assert_allclose(chosen[:2],[0,0])
        self.assertIsNone(majority([a,b,wrong,wrong,None])[0])
        # No chaining separate places through a shared middle vote.
        self.assertIsNone(majority([[x,0,0] for x in (0,.06,.12,.18,.24)])[0])

    def test_one_lost_scan_retains_anchor_and_isolated_2d_alias_does_not_abort(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock
        fix=CartFix(None,None)
        fix.index=Mock()
        fix.fixes=6
        fix.predictor.anchor(1,0.,np.zeros(3),np.zeros(3))
        fix.correct=Mock(side_effect=[None,np.zeros(3),np.zeros(3),np.zeros(3),np.zeros(3)])
        def tick(i,peer):
            return fix.update(i*100_000_000,1,[0.,0.,0.],[0.,0.,0.],np.zeros((1,3)),peer)
        self.assertIsNone(tick(1,None))
        self.assertEqual(fix.reason,"HOLD_FIX")
        self.assertEqual(fix.fixes,6)
        self.assertIsNone(fix.review)
        self.assertIsNotNone(tick(2,[12.,0.,0.]))
        self.assertIsNotNone(tick(3,[0.,0.,0.]))
        self.assertIsNotNone(tick(4,[0.,0.,0.]))
        self.assertEqual(fix.fixes,9)

    def test_recovery_waits_for_stationary_fresh_laser_and_new_plan(self):
        from as2_agent.inspection.cart99 import CartFix
        from concurrent.futures import Future
        from unittest.mock import Mock
        pool=Mock()
        fix=CartFix(pool,None)
        fix.index=Mock()
        fix.correct=Mock(side_effect=[np.zeros(3),None,None,np.zeros(3)])
        def completed():
            task=pool.submit.return_value=Future()
            task.set_result((np.zeros(3),'VERIFIED',dict(status='WEAK')))
        def tick(i,speed=0.):
            return fix.update(i*100_000_000,1,[0.,0.,0.],[speed,0.,0.],np.ones((5,3)),None,
                              jpeg=bytes([i]))
        completed()
        for i in range(1,4):self.assertIsNone(tick(i))
        np.testing.assert_allclose(tick(4),np.zeros(3))
        self.assertIsNone(tick(5))
        self.assertEqual(fix.reason,'HOLD_FIX')
        self.assertIsNone(tick(6))
        self.assertEqual(fix.reason,'RELOCALIZING')
        completed()
        self.assertIsNone(tick(7,.1))
        for i in range(8,11):self.assertIsNone(tick(i))
        burst=pool.submit.call_args.args[1]
        self.assertEqual([x['jpeg'] for x in burst],[bytes([i]) for i in range(8,11)])
        np.testing.assert_allclose(tick(11),np.zeros(3))
        self.assertEqual(fix.reason,'MAP_ICP')
        self.assertEqual(fix.correct.call_count,4)

    def test_visual_arbitration_requires_opposing_laser_failure(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock,patch
        fix=CartFix(None,(None,None,None,None,None))
        fix.index=Mock()
        fix.refs=[{}]
        fix.index.extended_fix.return_value=(np.zeros(3),{'reason':'MATCH'})
        def match(vision,alternate):
            def support(pts,pose,info):
                info["support"]=.85 if alternate else .03
                return alternate
            fix.index.height_ok.side_effect=support
            frames=[dict(raw=np.ones((800,3)),other=[9.,9.,0.]) for _ in range(3)]
            with patch('as2_agent.localization.view99.review',return_value=dict(status=vision)), \
                 patch('as2_agent.inspection.cart99.scan_centroids',return_value=np.ones((800,3))):
                return fix.register(frames)
        self.assertIsNone(match('WEAK',False)[0])
        self.assertIsNone(match('SUPPORT',True)[0])
        self.assertIsNone(match('SENSOR_CONFLICT',False)[0])
        pose,reason,report=match('SUPPORT',False)
        np.testing.assert_allclose(pose,np.zeros(3))
        self.assertEqual(report['rejected'],[9.,9.,0.])
        fix.index.extended_fix.return_value=(None,{'reason':'LOW_SCORE'})
        self.assertIsNone(match('SUPPORT',False)[0])

    def test_only_one_ambiguous_shift_can_be_reviewed(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock,patch
        fix=CartFix(None,(None,None,None,None,None))
        fix.index=Mock()
        fix.refs=[{}]
        frames=[dict(raw=np.ones((800,3)),other=None) for _ in range(3)]
        good=(np.zeros(3),dict(reason="MATCH"))
        def attempt(missing,vision,correction):
            fix.index.extended_fix.side_effect=[good,(None,dict(reason=missing)),good]
            with patch('as2_agent.localization.view99.review',return_value=dict(status=vision)), \
                    patch('as2_agent.localization.tracking96.stable_fit',return_value=correction):
                return fix.register(frames)[0]
        self.assertIsNone(attempt("HEIGHT_CONFLICT","SUPPORT",np.zeros(3)))
        self.assertIsNone(attempt("AMBIGUOUS_SHIFT","WEAK",np.zeros(3)))
        self.assertIsNone(attempt("AMBIGUOUS_SHIFT","SUPPORT",None))
        self.assertIsNone(attempt("AMBIGUOUS_SHIFT","SUPPORT",np.ones(3)))
        np.testing.assert_allclose(attempt("AMBIGUOUS_SHIFT","SUPPORT",np.zeros(3)),np.zeros(3))

    def test_shift_burst_uses_independent_fine_map_and_camera(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock,patch
        fix=CartFix(None,(None,None,None,None,None))
        fix.index=Mock()
        guess=[1.,2.,.1]
        frames=[dict(raw=np.ones((800,3)),other=None) for _ in range(3)]
        shift=(None,dict(reason='AMBIGUOUS_SHIFT',refined=[dict(pose=guess,surface=dict(margin=.06))]))
        good=(np.array(guess),dict(reason='MATCH'))
        unclear=(None,dict(reason='AMBIGUOUS_SHIFT'))
        with patch('as2_agent.localization.fine99.Reference') as bank,patch('as2_agent.localization.view99.review') as review:
            def attempt(fits,vision="WEAK"):
                fix.index.extended_fix.side_effect=[shift]*3
                bank.return_value.frame.side_effect=fits
                review.return_value=dict(status=vision,frames=[])
                return fix.register(frames)
            pose,status,report=attempt([good]*3)
            self.assertEqual(status,'VERIFIED')
            np.testing.assert_allclose(pose,guess)
            np.testing.assert_allclose(review.call_args.args[2],guess)
            self.assertEqual(report['fine99'],['MATCH']*3)
            self.assertIsNone(attempt([good]*3,'SENSOR_CONFLICT')[0])
            self.assertIsNone(attempt([good]*3,'AMBIGUOUS')[0])
            self.assertIsNone(attempt([unclear]*3,'SUPPORT')[0])
            self.assertIsNone(attempt([good,good,unclear],"WEAK")[0])
            self.assertIsNone(attempt([good,good,(np.ones(3),dict(reason='MATCH'))],"SUPPORT")[0])
            self.assertIsNone(attempt([(np.ones(3),dict(reason='MATCH'))]*3,'SUPPORT')[0])
            bank.assert_called_once()

    def test_split_or_failed_global_laser_is_not_a_shift(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock,patch
        fix=CartFix(None,(None,None,None,None,None))
        fix.index=Mock()
        frames=[dict(raw=np.ones((800,3)),other=None) for _ in range(3)]
        with patch('as2_agent.localization.fine99.Reference') as bank:
            fix.index.extended_fix.side_effect=[(None,dict(reason=r)) for r in
                                               ['AMBIGUOUS_SHIFT','AMBIGUOUS_POSE','LOW_SCORE']]
            self.assertIsNone(fix.register(frames)[0])
            bank.assert_not_called()

    def test_explain_unresolved_start_without_blaming_camera_or_motion(self):
        from as2_agent.inspection import lab85
        info=dict(outcome="LOCALIZATION_LOST",cart99=dict(fixes=0,reason="WAIT_STILL",
                  reviews=[dict(laser=["AMBIGUOUS_SHIFT"]*3,status="SHIFT_UNRESOLVED")]*2))
        self.assertIn("2 轮",lab85.station_reason(info))
        self.assertIn("平移",lab85.station_reason(info))
        info["cart99"]["fixes"]=4
        self.assertNotIn("起点",lab85.station_reason(info))

    def test_fine_split_requires_vision_and_fresh_xyz(self):
        from as2_agent.inspection.cart99 import CartFix
        from unittest.mock import Mock,patch
        fix=CartFix(None,(None,None,None,None,None))
        fix.index=Mock()
        shift=dict(reason="AMBIGUOUS_SHIFT",refined=[dict(pose=[0.,0.,0.])])
        fix.index.extended_fix.return_value=(None,shift)
        frames=[dict(raw=np.ones((800,3)),other=None) for _ in range(3)]
        with patch('as2_agent.localization.fine99.Reference') as bank,patch('as2_agent.localization.view99.review') as vision, \
             patch('as2_agent.localization.tracking96.stable_fit') as check:
            def attempt():
                bank.return_value.frame.side_effect=[(np.zeros(3),dict(reason='MATCH'))]*2+[(None,shift)]
                return fix.register(frames)
            vision.return_value=dict(status="SUPPORT",frames=[])
            check.return_value=None
            self.assertIsNone(attempt()[0])
            check.return_value=np.zeros(3)
            self.assertEqual(attempt()[1],"VERIFIED")
            vision.return_value=dict(status="WEAK",frames=[dict(pnp=[.3,0.,0.])]*3)
            bank.return_value.frame.side_effect=[(np.zeros(3),dict(reason="MATCH"))]*3
            self.assertIsNone(fix.register(frames)[0])

    def test_visual_support_needs_distinct_images_and_spread(self):
        from as2_agent.localization import view99
        from unittest.mock import patch
        ref=[{}]
        xyz=np.array([[x,y,1.] for x in range(5) for y in range(5)],float)
        uv=xyz[:,:2]*50
        query=dict(xyz=xyz,uv=uv,desc=np.zeros((25,32),np.uint8))
        frames=[dict(jpeg=bytes([i]),raw=xyz,excluded=[]) for i in range(3)]
        with patch('as2_agent.localization.view99.decode',return_value=query), patch('as2_agent.localization.map86.correspondences',
                side_effect=lambda refs,q: iter([(0,xyz,q['uv'],q['xyz'])])), \
             patch('as2_agent.localization.map86.solve',return_value=(None,dict(reason='SMALL_PATCH'))):
            def run(items):
                return view99.review(ref,items,np.zeros(3),[10.,10.,0.])
            self.assertEqual(run(frames)['status'],'SUPPORT')
            self.assertEqual(run([frames[0]]*3)['status'],'WEAK')
            query['uv']=uv*.1
            self.assertEqual(run(frames)['status'],'WEAK')

    def test_vision_cannot_choose_between_two_supported_places(self):
        from as2_agent.localization import view99
        from unittest.mock import patch
        xyz=np.array([[x,y,1.] for x in range(5) for y in range(5)],float)
        q=dict(xyz=xyz,uv=xyz[:,:2]*50,desc=np.zeros((25,32),np.uint8))
        frames=[dict(jpeg=bytes([i]),raw=xyz,excluded=[]) for i in range(3)]
        with patch('as2_agent.localization.view99.decode',return_value=q), patch('as2_agent.localization.map86.correspondences',
                side_effect=lambda refs,q: iter([(0,xyz,q['uv'],xyz),(1,xyz+[10,10,0],q['uv'],xyz)])), \
             patch('as2_agent.localization.map86.solve',return_value=(None,dict(reason='SMALL_PATCH'))):
            info=view99.review([{},{}],frames,np.zeros(3),[10.,10.,0.])
        self.assertEqual(info['status'],'AMBIGUOUS')

    def test_vision_never_fabricates_a_missing_lidar_pose(self):
        from as2_agent.localization import view99
        self.assertEqual(view99.review([],[],None,None)['status'],'NO_LIDAR')

    def test_repeated_pnp_contradiction_is_not_weak_vision(self):
        from as2_agent.localization import view99
        from unittest.mock import patch
        frames=[dict(jpeg=bytes([i])) for i in range(3)]
        row=dict(primary=0,other=0,competing=False,support=False,pnp=[7.,1.,0.])
        with patch('as2_agent.localization.view99.decode'),patch('as2_agent.localization.view99.compare',return_value=row):
            result=view99.review([],frames,np.zeros(3),None)
            self.assertEqual(result["status"],"SENSOR_CONFLICT")
            self.assertEqual(view99.review([],frames[:1],np.zeros(3),None)["status"],"WEAK")

    def test_rejected_prior_follows_only_same_transform_and_epoch(self):
        from as2_agent.inspection.cart99 import CartFix
        fix=CartFix(None,None)
        fix.rejected=(8,np.zeros(3),[0,6,np.pi/2])
        self.assertTrue(fix.excluded_prior([1,0,0],8,[0,7,np.pi/2]))
        self.assertFalse(fix.excluded_prior([1,0,0],9,[0,7,np.pi/2]))
        self.assertFalse(fix.excluded_prior([1,0,0],8,[0,6,np.pi/2]))

    def test_icp_keeps_measured_positions_within_voxels(self):
        from as2_agent.inspection.cart99 import scan_centroids
        # The two cells differ only in the sign of Y. Snapping their XYZ to
        # the reference lattice would erase part of a 12 mm forward step.
        scan=np.array([[.805,-.07,.51],[.817,-.08,.49],[.809,.07,.51]])
        centres=scan_centroids(scan)
        np.testing.assert_allclose(centres,[[.811,-.075,.50],[.809,.07,.51]])
        step=np.array([.012,0.,0.])
        np.testing.assert_allclose(scan_centroids(scan[::-1]+step),centres+step)
        self.assertEqual(scan_centroids(scan[:0]).shape,(0,3))

    def test_cart_setback_preserves_view_and_only_accepts_reviewed_axis(self):
        from unittest.mock import patch
        source=[-2.,0.,np.pi/2]
        goal=p.cart_photo_pose(source)
        np.testing.assert_allclose(goal,[-2.,-.60,np.pi/2],atol=1e-10)
        data=room()
        data['stations']['CART-C']=goal
        data['station_info']={'CART-C':dict(requires_edits=False,source_pose=source,
                                             kind='ADJUSTED',shift_m=.60)}
        audit={'views':{'CART-C':{'review':dict(pose=source,revision='v')}}}
        ref=(None,dict(revision='v'),None,None,data)
        with patch.object(p,'visit_reference',return_value=(ref,audit)), \
                patch.object(p.passage99,'clear',return_value=True) as clear:
            self.assertIs(p.cart_reference(ROOT,data),ref)
            clear.return_value=False
            with self.assertRaises(ValueError):p.cart_reference(ROOT,data)
            clear.return_value=True
            for other in ([-1.4,0.,source[2]],[-2.,.60,source[2]],[-2.,-.6,0.]):
                data['stations']['CART-C']=other
                with self.assertRaises(ValueError):p.cart_reference(ROOT,data)
            data['stations']['CART-C']=source
            data['station_info']['CART-C'].update(kind='RELOCALIZED',shift_m=0.)
            self.assertIs(p.cart_reference(ROOT,data),ref)

    def test_map_click_rotates_heading_with_atlas(self):
        from as2_agent.inspection.home99 import from_pixel
        import math
        np.testing.assert_allclose(from_pixel([820,480,90],[720,430],[1460,1130],90),[1.,2.,0.],atol=1e-6)
        np.testing.assert_allclose(from_pixel([770,380,-90],[720,430],[1460,1130],0),[1.,1.,math.pi/2])
        for value in ([-1,5,0],[2,3,float('nan')],[True,5,0],[5],[0,4000,0]):
            with self.assertRaises(ValueError):from_pixel(value,[720,430],[1460,1130],0)

    def test_home_command_stops_after_arrival_without_taking_a_photo(self):
        from types import SimpleNamespace
        from as2_agent.inspection.station85 import Station
        from tests57 import settings
        mission=Station(settings(),'HOME','visit',[0,0,0],None)
        self.addCleanup(mission.close)
        mission.pair=(b'jpeg',np.ones((3,3)),None,1)
        for i in range(5):
            mission.capture(dict(t_s=i),SimpleNamespace(twist=[0,0,0]),[0,0,0],{})
        self.assertEqual(mission.outcome,'RETURNED')
        self.assertEqual(mission.samples,[])

    def test_changed_marker_or_stale_atlas_cannot_launch_home(self):
        from as2_agent.inspection import lab85
        from unittest.mock import patch
        home=dict(pose=[1.,1.,0.])
        with patch.object(p,'read_home',return_value=home):
            self.assertEqual(lab85.checked_home(ROOT,{},lab85.dataset_id(home)),home)
            with self.assertRaises(ValueError):lab85.checked_home(ROOT,{},'old')

    def test_home_after_final_zone_only_and_not_on_resume(self):
        from as2_agent.inspection import lab85
        from as2_agent.inspection.report85 import Journal
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        zones=['CART','ROBOT']
        calls=[]
        def acquire(z):
            calls.append(z)
            return [dict(station=z+'-C')],dict(outcome='OBSERVED')
        def judge(z,batch):
            return dict(status='OK',count=2 if z=='CART' else 3)
        def back():
            calls.append('HOME')
            return dict(outcome='RETURNED',pose=[1.,0.,0.],goal=[1.25,0.,3.],radius_m=.30)
        with TemporaryDirectory() as directory:
            def execute(action):
                return lab85._run_round(Journal(Path(directory),zones,'field'),acquire,judge,go_home=action)
            output=execute(back)
            self.assertEqual(calls,['CART','ROBOT','HOME'])
            self.assertEqual(output['completed'],zones)
            self.assertEqual(output['return_home']['outcome'],'RETURNED')
            html=(Path(directory)/'index.html').read_text()
            self.assertIn('已返回固定点',html)
            self.assertIn('距中心约 25 厘米',html)
            execute(Mock(side_effect=AssertionError))

    def test_cancelled_or_incomplete_never_restarts_for_home(self):
        from as2_agent.inspection import lab85
        from as2_agent.inspection.report85 import Journal
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        for reason in ('CANCELLED','LOCALIZATION_LOST','NO_ROUTE'):
            with TemporaryDirectory() as directory:
                job=Journal(Path(directory),['CART'],'field')
                out=lab85._run_round(job,lambda z:([],dict(outcome=reason)),Mock(),go_home=Mock(side_effect=AssertionError))
                self.assertNotEqual(out['status'],'COMPLETE')
                self.assertNotIn('return_home',out)

    def test_failed_return_keeps_inspection_and_does_not_claim_success(self):
        from as2_agent.inspection import lab85
        from as2_agent.inspection.report85 import Journal
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            job=Journal(Path(directory),['CART'],'field')
            out=lab85._run_round(job,lambda z:([dict(station='CART-C')],{}),
                                 lambda z,b:dict(status='OK',count=2),
                                 go_home=lambda:dict(outcome='LOCALIZATION_LOST'))
            self.assertEqual(out['completed'],['CART'])
            self.assertEqual(out['status'],'PARTIAL')
            self.assertEqual(out['return_home']['outcome'],'LOCALIZATION_LOST')

    def test_supervised_atlas_visit_checks_each_exterior_reference(self):
        from as2_agent.inspection import lab85
        import tempfile
        from unittest.mock import patch
        from as2_agent.inspection.assets85 import ZONE_NAMES
        data=room()
        data.update(stage=8,revision='a'*64)
        for zone in ZONE_NAMES:
            data['zones'].setdefault(zone,dict(polygon=[[0,1],[1,1],[0,2]]))
            data['stations'].setdefault(zone+'-C',[-1,0,0])
        with tempfile.TemporaryDirectory() as tmp, patch.object(p,'station_reference') as check:
            base=Path(tmp)
            for zone in ZONE_NAMES:
                key=zone+'-C'
                with self.assertRaises(ValueError):lab85.authorize(data,base,key)
                scope=lab85.authorize(data,base,key,auto_station=True)
                self.assertIn(scope,('cart_auto','station_auto'))
                check.assert_called_with(base,data,key)
            for key in ('MEETING-L','MEETING-R','ROBOT-R','HOME'):
                with self.assertRaises(ValueError):lab85.authorize(data,base,key,auto_station=True)
            with self.assertRaises(ValueError):lab85.authorize(data,base,'ROBOT-C',auto_cart=True)
            self.assertEqual(check.call_count,6)
            check.side_effect=ValueError('changed reference')
            with self.assertRaisesRegex(ValueError,'changed reference'):
                lab85.authorize(data,base,'ROBOT-C',auto_station=True)
            self.assertFalse(list(base.glob('validation-*.json')))

    def test_meeting_offset_uses_the_stopped_robot_axes_and_preserves_field_view(self):
        import json,math,tempfile
        from unittest.mock import patch
        data=room()
        data['zones']['MEETING']['access']='door'
        source=data['stations']['MEETING-C']
        info=dict(view='MEETING-C',kind='FIELD',requires_edits=False,requires_open=False)
        data['station_info']={'MEETING-C':info}
        field=dict(pose=source,sha256=['a','b','c'])
        audit=dict(field={'MEETING-C':field},meeting={})
        grid=np.zeros((200,200),np.int8)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            np.savez(folder/'before.npz',grid_xy=grid)
            row=dict(pose=source,field=field,revision='parent')
            (folder/'MEETING-C.json').write_text(json.dumps(row))
            reference=(folder,dict(revision='parent'),grid,np.array([-100,-100]),data)
            with patch.object(p,'visit_reference',return_value=(reference,audit)):
                self.assertIs(p.station_reference(folder,data,'MEETING-C'),reference)
                # Facing north puts the left of this robot to the west.
                anchor=[-1.,.1,math.pi/2]
                change=dict(anchor=anchor,offset_body_m=[-.30,.25])
                target=p.meeting_photo_pose(source,change)
                np.testing.assert_allclose(target,[-1.25,-.20,0.])
                data['stations']['MEETING-C']=target
                info.update(kind='ADJUSTED',source_pose=source,shift_m=round(math.dist(source[:2],target[:2]),4))
                with self.assertRaises(ValueError):p.station_reference(folder,data,'MEETING-C')
                audit['meeting']['exterior_adjustment']=change
                self.assertIs(p.station_reference(folder,data,'MEETING-C'),reference)
                self.assertEqual(field['pose'],[-1,0,0])
                target[0]+=.05
                with self.assertRaises(ValueError):p.station_reference(folder,data,'MEETING-C')

    def test_shared_indoor_turn_uses_end_of_entry_arc_and_original_photo_headings(self):
        import json,tempfile
        from copy import deepcopy
        data=room()
        data["revision"]="map"
        data["parent_revision"]="parent"
        source=deepcopy(data["stations"])
        left,right=p.ROOM[1:]
        centre=[1.,-.15]
        grid=np.zeros((220,220),np.int8)
        lo=np.array([-100,-110])
        data["station_info"]={}
        audit=dict(revision="map",field={},meeting={})
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for key in (left,right):
                observed=source[key]
                field=audit["field"][key]=dict(pose=observed,sha256=["a","b","c"])
                (folder/(key+".json")).write_text(json.dumps(dict(revision="parent",pose=observed,field=field)))
                data["station_info"][key]=dict(kind="ADJUSTED",view=key,source_pose=observed,
                                                shift_m=.15,requires_open=True)
                data["stations"][key]=[*centre,observed[2]]
            path=[source["MEETING-C"],[0,0,0],[*centre,0],data["stations"][left],data["stations"][right]]
            gate=audit["meeting"]["open_only"]=dict(poses=path,stations=data["stations"])
            ref=(folder,dict(revision="parent"),grid,lo,data)
            def load():
                (folder/"inspection99.json").write_text(json.dumps(audit))
                return p.meeting_visit(folder,ref)
            with self.assertRaises(ValueError):load()
            audit["meeting"]["interior_adjustment"]=dict(method="ENTRY_ARC_END",xy_m=centre)
            visit=load()
            # Offline planning has the verified atlas but no live survey metadata.
            preview=p.meeting_visit(folder,(None,None,grid,lo,data))
            np.testing.assert_allclose(preview.entry_plan,visit.entry_plan)
            self.assertEqual(visit.path[-2:,:2].tolist(),[centre,centre])
            self.assertEqual(visit.path[-2:,2].tolist(),[.45,-.45])
            self.assertEqual(visit.entry_plan[-1].tolist(),[*centre,.45])
            self.assertEqual(audit["field"][left]["pose"],[1,0,.45])
            for i in (1,2):
                gate["poses"][-1][i]+=.03
                with self.assertRaises(ValueError):load()
                gate["poses"][-1][i]=[*centre,-.45][i]
            audit["field"][right]["sha256"][0]="other"
            with self.assertRaises(ValueError):load()

    def test_device_stop_is_bound_to_pose_image_and_reviewed_floor(self):
        from unittest.mock import patch
        import tempfile
        data=room()
        pose=[-1.,0.,0.]
        data['zones']['ROBOT']=dict(access='open')
        data['stations']['ROBOT-C']=pose
        info=dict(kind='KEYFRAME',view='0',source_pose=pose,shift_m=0.,requires_edits=True)
        data['station_info']={'ROBOT-C':info}
        frame=dict(pose=pose)
        grid=np.zeros((200,200),np.int8)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            np.savez(folder/'before.npz',grid_xy=np.full_like(grid,100))
            (folder/'photos').mkdir()
            image=folder/'photos/0.jpg'
            image.write_bytes(b'recorded')
            audit=dict(views={'0':dict(frame,image_sha256=p.digest(image))})
            reference=(folder,dict(frames=[frame]),grid,np.array([-100,-100]),data)
            with patch.object(p,'visit_reference',return_value=(reference,audit)):
                self.assertIs(p.station_reference(folder,data,'ROBOT-C'),reference)
                grid[:]=100
                with self.assertRaises(ValueError):p.station_reference(folder,data,'ROBOT-C')
                grid[:]=0
                info['requires_edits']=False
                with self.assertRaises(ValueError):p.station_reference(folder,data,'ROBOT-C')
                info['requires_edits']=True
                data['stations']['ROBOT-C']=[-.8,0.,0.]
                with self.assertRaises(ValueError):p.station_reference(folder,data,'ROBOT-C')
                data['stations']['ROBOT-C']=pose
                image.write_bytes(b'different')
                with self.assertRaises(ValueError):p.station_reference(folder,data,'ROBOT-C')

    def test_visit_token_binds_only_one_exterior_goal(self):
        from as2_agent.inspection.assets85 import visit_scope
        token='a'*32
        env={'AS2_STATION_VISIT':token,'AS2_STATION_GOAL':'ROBOT-C'}
        self.assertEqual(visit_scope(env,token,'ROBOT-C'),'station_auto')
        self.assertIsNone(visit_scope(env,'b'*32,'ROBOT-C'))
        for key in ('EXT-C-C','CART-C','MEETING-C','MEETING-L','HOME'):
            self.assertIsNone(visit_scope(env,token,key))
        for key in ('MEETING-L','MEETING-R','HOME','CART-C'):
            self.assertIsNone(visit_scope(dict(env,AS2_STATION_GOAL=key),token,key))

    def test_auto_cart_is_only_an_explicit_single_stage8_visit(self):
        from as2_agent.inspection import lab85
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        data=dict(stage=8,revision='a'*64,stations={'CART-C':[1,0,0],'CART-L':[1,1,0]},
                  zones={'CART':dict(polygon=[[0,1],[1,1],[0,2]])})
        with TemporaryDirectory() as tmp, patch.object(p,'cart_reference') as check:
            base=Path(tmp)
            with self.assertRaises(ValueError):lab85.authorize(data,base,'CART-C')
            with self.assertRaises(ValueError):lab85.authorize(data,base,'CART-L',auto_cart=True)
            check.assert_not_called()
            self.assertEqual(lab85.authorize(data,base,'CART-C',auto_cart=True),'cart_auto')
            check.assert_called_once_with(base,data)
            self.assertFalse(list(base.glob('validation-*.json')))
            check.side_effect=ValueError('changed reference')
            with self.assertRaises(ValueError):lab85.authorize(data,base,'CART-C',auto_cart=True)

    def test_cart_requires_new_scans_after_registration_and_stops_on_repeated_conflict(self):
        from as2_agent.inspection.cart99 import CartFix
        from concurrent.futures import Future
        from unittest.mock import Mock,patch
        pool=Mock()
        job=pool.submit.return_value=Future()
        fix=CartFix(pool,Mock())
        def update(i,odom=0.,prior=None):
            return fix.update(i*100_000_000,1,[odom,0,0],(0,0,0),np.ones((4,3)),prior)
        for i in (1,2,3):self.assertIsNone(update(i))
        pool.submit.assert_called_once()
        job.set_result((np.array([2.,0,0]),'VERIFIED'))
        with patch.object(fix,'correct',side_effect=lambda raw,seed:seed):
            np.testing.assert_allclose(update(4),[2,0,0])
            np.testing.assert_allclose(update(5,.01),[2.01,0,0])
            for i in (6,7):
                np.testing.assert_allclose(update(i,.01,[1.,0,0]),[2.01,0,0])
            self.assertIsNone(update(8,.01,[1.,0,0]))
            self.assertEqual(fix.reason,'POSE_CONFLICT')

    def test_pose_cannot_come_from_odometry_or_repeated_frames_alone(self):
        from as2_agent.inspection.cart99 import CartFix
        from concurrent.futures import Future
        from unittest.mock import Mock,patch
        pool=Mock()
        job=pool.submit.return_value=Future()
        fix=CartFix(pool,Mock())
        def update(i,x=0.):
            return fix.update(i*100_000_000,1,[x,0.,0.],(0,0,0),np.ones((4,3)),None)
        for i in (1,1,1,2): self.assertIsNone(update(i))
        pool.submit.assert_not_called()
        self.assertIsNone(update(3))
        job.set_result((np.zeros(3),'VERIFIED'))
        with patch.object(fix,'correct',return_value=None):
            self.assertIsNone(update(4))
            self.assertEqual(fix.reason,'LOCALIZATION_LOST')

    def test_moving_while_waiting_discards_registration(self):
        from as2_agent.inspection.cart99 import CartFix
        from concurrent.futures import Future
        from unittest.mock import Mock
        pool=Mock()
        job=pool.submit.return_value=Future()
        fix=CartFix(pool,Mock())
        for i in range(1,4):
            fix.update(i*100_000_000,1,[0,0,0],(0,0,0),np.ones((4,3)),None)
        job.set_result((np.zeros(3),'VERIFIED'))
        self.assertIsNone(fix.update(400_000_000,1,[.18,0,0],(.1,0,0),np.ones((4,3)),None))
        self.assertEqual(fix.reason,'WAIT_STILL')

    def test_inside_views_assigned_by_pose_even_if_label_says_entrance(self):
        self.assertEqual(p.meeting_slot(room(),[-1,.1,0]),'MEETING-C')
        self.assertEqual(p.meeting_slot(room(),[1.1,0,.38]),'MEETING-L')
        self.assertEqual(p.meeting_slot(room(),[1,.05,-.43]),'MEETING-R')
        with self.assertRaises(ValueError):
            p.meeting_slot(room(),[1.,0.,0.])

    def test_entry_needs_an_open_door_and_a_clear_complete_sweep(self):
        grid=np.zeros((240,240),np.int8)
        lo=np.array([-120,-120])
        samples=[[-1,0,0],[0,0,0],[1,0,0],[1,0,.45],[1,0,-.45]]
        for state in ('CLOSED','UNKNOWN'):
            self.assertIsNone(p.entry(samples,grid,lo,state))
        self.assertIsNotNone(p.entry(samples,grid,lo,'OPEN'))
        grid[120,121]=100
        self.assertIsNone(p.entry(samples,grid,lo,'OPEN'))

    def test_preview_does_not_mark_anything_as_visited(self):
        data=room()
        preview=p.stops(data,['MEETING'],'UNKNOWN')
        self.assertEqual(preview,['MEETING-C'])
        self.assertEqual(p.stops(data,['MEETING'],'OPEN'),['MEETING-C','MEETING-L','MEETING-R'])
        self.assertNotIn('visited',data)
        with self.assertRaises(ValueError):
            p.stops(data,['EXT-A'],'UNKNOWN')

    def test_each_historical_sample_keeps_its_own_time(self):
        first='2026-12-25T16:10:28.775+08:00'
        self.assertEqual(p.frame_time(first,100,600000100),'2026-12-25T16:10:29.375+08:00')
        self.assertEqual(p.frame_time(first,100,100),first)
        with self.assertRaises(ValueError):
            p.frame_time(first,100,99)

    def test_atlas_never_falls_back_to_old_lab(self):
        from as2_agent.inspection import lab85
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            with self.assertRaises((ValueError,FileNotFoundError)):
                lab85.selected_map(Path(directory))

    def test_trial_writes_only_to_selected_atlas(self):
        from as2_agent.inspection import lab85
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as path:
            selected=Path(path)
            data=dict(revision='1'*64)
            info=dict(run_id='a'*32,outcome="NO_MATCH",pose=None,first_fix_s=None)
            with patch.object(lab85,"selected_map",return_value=(selected,data)), \
                 patch.object(lab85,"station_session",return_value=([],info)) as run, \
                 patch.object(lab85.sem,"LAB",selected/"previous"):
                lab85.main(["trial","MEETING","--atlas",path,"--reference","1","2","0.1"])
                self.assertEqual(run.call_args.kwargs["atlas"],selected)
                row,=json.loads((selected/"validation-full.json").read_text())
                self.assertEqual(row["station"],"MEETING")
                self.assertFalse(row["success"])
                self.assertFalse((selected/"previous").exists())

    def test_uncertain_seat_reports_frames_instead_of_counting_people(self):
        from as2_agent.inspection.inspect85 import analyze
        item=dict(label="person",box=[500,400,620,600],confidence=.57,inside=True)
        frames=[dict(station="MEETING-L",image=None,detections=[item],covered=True)
                for i in range(3)]
        result=analyze("MEETING",frames)
        self.assertEqual(result["people"],"UNKNOWN")
        self.assertIn("3 帧疑似行人",result["reason"])

    def test_one_task_selects_only_model_supplied_location(self):
        from as2_agent.inspection import lab85 as lab
        from unittest.mock import Mock,patch
        cases={"检查小车数量":"CART","清点机器人":"ROBOT","检查路锥旁的灭火器":"EXT-A",
               "看看红箱旁的灭火器":"EXT-B","检查白门旁的灭火器":"EXT-C","检查会议室":"MEETING"}
        agent=Mock(allow_motion=True)
        with patch.object(lab,"agent_inspect",return_value=dict(status="PARTIAL",report="log")) as visit:
            for command,zone in cases.items():
                agent.model.reply.side_effect=[json.dumps(dict(tool="inspect_lab",zones=[zone]))]
                lab.agent_task(agent,command)
                visit.assert_called_with(agent,command,[zone])
                self.assertEqual(agent.model.reply.call_args.args[0][-1]["content"],command)
        with self.assertRaises(ValueError):
            lab._check_plan(dict(tool="inspect_lab",zones=["EXT-A"],room_check="light"))

    def test_single_extinguisher_does_not_require_other_two(self):
        from as2_agent.inspection import report85
        row=report85.extinguisher_summary({"EXT-B":dict(status="OK",count=1)})
        self.assertEqual((row["count"],row["expected"],row["unverified"]),(1,1,[]))

    def test_people_only_does_not_wait_for_lights(self):
        from as2_agent.inspection.inspect85 import analyze
        from as2_agent.inspection.report85 import Journal
        from tempfile import TemporaryDirectory
        item=dict(label="person",box=[500,400,620,600],confidence=.9,inside=True)
        obs=analyze("MEETING",[dict(station="MEETING-L",image=None,detections=[item],covered=True)],room_check="people")
        self.assertEqual((obs["people"],obs["status"]),("PRESENT","OK"))
        with TemporaryDirectory() as tmp:
            j=Journal(Path(tmp),["MEETING"],"v",room_check="people")
            j.record("MEETING",obs)
            report=j.finish("COMPLETE")
            self.assertEqual(report["pending"],0)
            self.assertNotIn("light",report["zones"]["MEETING"])
            self.assertNotIn("会议室照明",(Path(tmp)/"index.html").read_text())
            with self.assertRaises(ValueError):
                Journal(Path(tmp),["MEETING"],"v",room_check="light")

    def test_light_only_needs_no_person_inference(self):
        from as2_agent.inspection.inspect85 import analyze
        from tests_inspect85 import Reply
        from unittest.mock import Mock
        im=np.random.default_rng(1).integers(151,188,size=(100,160,3),dtype=np.uint8)
        detector=Mock(side_effect=AssertionError)
        frames=[dict(image=im+i,station="MEETING-C") for i in range(3)]
        result=analyze("MEETING",frames,model=Reply(view="FULL",door="OPEN"),detector=detector,room_check="light")
        detector.assert_not_called()
        self.assertEqual((result["status"],result["light"]),("OK","ON"))
        self.assertNotIn("人员",result["reason"])
        self.assertNotIn("people",result)
        self.assertFalse(any("people_evidence" in s for s in result["room_samples"]))

    def test_replay_report_distinguishes_earlier_observations(self):
        from as2_agent.inspection import report85
        self.assertIn('回放',report85._title(dict(revision='历史回放 / atlas',status='COMPLETE')))



class ArrivalEvidence(unittest.TestCase):
    """Drive and sensors are simulated. Report generation uses the real journal."""
    def setUp(self):
        import cv2,tempfile
        from unittest.mock import Mock,patch
        from as2_agent.inspection import lab85 as lab
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)
        self.data=dict(revision='b'*64,stations={'CART-C':[1.,2.,0.],'CART-L':[2.,2.,0.]})
        self.batch=[]
        for i in range(3):
            im=np.random.default_rng(i).integers(0,255,size=(180,320,3),dtype=np.uint8)
            self.batch.append(dict(station='CART-C',image=im,pose=[1.02,2.,0.01],
                                   jpeg=cv2.imencode('.jpg',im)[1].tobytes(),sensor_time=123+i,
                                   captured_at=f'2026-12-25T12:00:0{i}+08:00'))
        self.session=Mock(return_value=(self.batch,dict(outcome='OBSERVED',samples=3)))
        self.judge=Mock(return_value=dict(status='OK',count=2))
        self.run_visit=lambda **kw:lab.inspection(['CART'],Mock(),Mock(capture=True),move=True,**kw)
        for name,value in [('REPORTS',self.out),('selected_map',Mock(return_value=(self.out,self.data))),
                           ('station_session',self.session),('decide',self.judge),('authorize',Mock(return_value='cart'))]:
            change=patch.object(lab,name,value)
            change.start()
            self.addCleanup(change.stop)

    def test_inventory_location_question_visits_all_three_in_order(self):
        from as2_agent.agent.runner import Agent
        from unittest.mock import Mock,patch
        from as2_agent.inspection import finder85
        from as2_agent.inspection import lab85
        lab85.authorize.return_value = 'station_auto'
        stations = ['EXT-A-C','EXT-B-C','EXT-C-C']
        for name in stations:
            self.data['stations'][name] = [1.,2.,0.]
        def visit(data, station, operation, interface, domain, **kwargs):
            return [dict(f,station=station) for f in self.batch],dict(outcome='OBSERVED',samples=3)
        self.session.side_effect = visit
        self.judge.return_value = dict(status='OK',count=1)
        agent = Agent(Mock(),self.out,"as2",allow_motion=True)
        agent.lab_atlas = self.out
        agent.model.reply.return_value = '{"tool":"inspect_lab","zones":["EXT-A","EXT-B","EXT-C"]}'
        agent.call = Mock(side_effect=AssertionError('unexpected generic search'))
        for command in ('检查三个灭火是不是还在原地','检查三个灭火器是不是还在原地',
                        '见 检查三个灭火器是否还在原地','检查三个灭火器是否还在原地'):
            with self.subTest(command=command), patch.object(finder85,'capture',side_effect=AssertionError('unexpected manual capture')):
                self.session.reset_mock()
                result = agent.ask(command)
                self.assertEqual(result['status'],'done',result)
                self.assertEqual(result['command'],command)
                self.assertEqual([c.args[1] for c in self.session.call_args_list],stations)
                self.assertTrue(all(c.kwargs['live'] for c in self.session.call_args_list))
                step, = result['steps']
                self.assertEqual(step['result']['extinguishers']['count'],3)
                self.assertEqual(len(step['result']['arrival_photos']),3)

    def test_asset_location_does_not_override_stationary_instructions(self):
        from as2_agent.agent.runner import Agent
        from unittest.mock import Mock,patch
        from as2_agent.inspection import lab85
        agent = Agent(Mock(),self.out,"as2",allow_motion=True)
        agent.lab_atlas = self.out
        agent.model.reply.return_value = '{"tool":"inspect_lab","zones":["EXT-B"]}'
        for command,manual in [('看看红箱旁的灭火器是否还在原地',False),
                               ('原地检查红箱旁的灭火器是否还在原地',True),
                               ('只读检查红箱旁的灭火器还在原地',True),
                               ('只看当前画面，检查第二处灭火器是不是还在原地',True),
                               ('在原地检查第二处灭火器',True)]:
            with self.subTest(command=command), patch.object(lab85,'inspection',return_value=(
                    self.out,dict(zones={},completed=[],pending=1,mismatches=0,status='PARTIAL'))) as run:
                agent.ask(command)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0],['EXT-B'])
                self.assertEqual(run.call_args.kwargs['manual'],manual)
                self.assertEqual(run.call_args.kwargs['move'],not manual)
        self.session.assert_not_called()

    def test_short_form_does_not_expand_an_unrelated_tool_or_trigger_automatic_return(self):
        from as2_agent.agent.runner import Agent
        from unittest.mock import Mock,patch
        from as2_agent.inspection import lab85
        agent=Agent(Mock(),self.out,"as2",allow_motion=True)
        with patch.object(lab85,"agent_inspect",return_value=dict(status="PARTIAL",report="log")) as visit:
            for cmd in ("检查三个灭火系统","检查灭火装置是否还在原地","找一具红色灭火器"):
                agent.model.reply.return_value='{"tool":"find","target":"灭火器"}'
                self.assertIsNone(lab85.agent_task(agent,cmd))
            agent.model.reply.return_value='{"tool":"inspect_lab","zones":["EXT-A"]}'
            self.assertEqual(lab85.agent_task(agent,"不要检查三个灭火是不是还在原地")["status"],"stopped")
            visit.assert_not_called()
            cmd="帮忙对一下路锥边那具还在不在"
            lab85.agent_task(agent,cmd)
            visit.assert_called_once_with(agent,cmd,["EXT-A"])
        self.session.assert_not_called()

    def test_agent_checks_robot_with_same_point_visit_and_saves_photo(self):
        from as2_agent.agent.runner import Agent
        from unittest.mock import Mock
        from as2_agent.inspection import lab85
        lab85.authorize.return_value='station_auto'
        self.data['stations']['ROBOT-C']=[1.,2.,0.]
        for f in self.batch:f['station']='ROBOT-C'
        self.judge.return_value=dict(status='OK',count=3)
        agent=Agent(Mock(),self.out,"as2",allow_motion=True)
        agent.lab_atlas=self.out
        agent.model.reply.return_value='{"tool":"inspect_lab","zones":["ROBOT"]}'
        result=agent.ask('检车机器人数量')
        self.assertEqual(result['status'],'done',result)
        self.assertIn('3 台',result['answer'])
        self.assertNotIn('小车区',result['answer'])
        self.assertTrue(lab85.authorize.call_args.kwargs['auto_station'])
        self.assertEqual([c.args[1] for c in self.session.call_args_list],['ROBOT-C'])
        self.assertTrue(self.session.call_args.kwargs['auto_station'])
        record=result['steps'][0]['result']
        image=self.out/record['image']
        self.assertIn(image.read_bytes(),[f['jpeg'] for f in self.batch])
        page=(self.out/record['report']).read_text()
        self.assertIn('机器人区到站实拍',page)
        self.assertIn(image.name,page)
        self.assertTrue((self.out/record["daily_csv"][0]).is_file())
        self.assertIn("2026-12-25.csv",result["answer"])
        self.assertNotIn("PDF",result["answer"])
        self.assertIn('href="daily/2026-12-25.csv"',(self.out/"index.html").read_text())

    def test_preview_does_not_add_a_daily_record(self):
        from unittest.mock import Mock
        from as2_agent.inspection import lab85
        folder,result=lab85.inspection(["CART"],Mock(),Mock(capture=True),move=False)
        self.assertNotIn("daily_csv",result)
        self.assertFalse((self.out/"daily").exists())
        self.assertFalse((folder/"report.pdf").exists())

    def test_agent_reports_observed_robot_counts_even_when_they_differ(self):
        from as2_agent.agent.runner import Agent
        from unittest.mock import Mock
        from as2_agent.inspection import lab85
        lab85.authorize.return_value='station_auto'
        self.data['stations']['ROBOT-C']=[1.,2.,0.]
        for f in self.batch:f['station']='ROBOT-C'
        agent=Agent(Mock(),self.out,"as2",allow_motion=True)
        agent.lab_atlas=self.out
        agent.model.reply.return_value='{"tool":"inspect_lab","zones":["ROBOT"]}'
        self.judge.return_value=dict(status='UNKNOWN',count=None,frame_counts=[2,2,3],reason="各帧检出数量不一致")
        result=agent.ask('检查机器人数量')
        self.assertIn('2、2、3 台',result['answer'])
        self.assertIn('数量待复核',result['answer'])
        self.assertNotIn('UNKNOWN',result['answer'])
        self.judge.return_value=dict(status='MISMATCH',count=2,frame_counts=[2,2,2])
        result=agent.ask('检查机器人数量')
        self.assertIn('实见 2 台，登记 3 台，少 1 台',result['answer'])
        self.assertEqual(len((self.out/'daily/2026-12-25.csv').read_text().splitlines()),3)

    def test_multiple_devices_have_separate_arrival_images(self):
        from unittest.mock import Mock
        from as2_agent.inspection import lab85
        lab85.authorize.return_value='station_auto'
        zones=['ROBOT','EXT-A','EXT-B','EXT-C']
        for key in zones:self.data['stations'][key+'-C']=[1.,2.,0.]
        self.session.side_effect=lambda _,n,*a,**kw:(
            [dict(f,station=n) for f in self.batch],dict(outcome='OBSERVED',samples=3))
        self.judge.side_effect=lambda z,*a,**kw:dict(status='OK',count=3 if z=='ROBOT' else 1)
        folder,result=lab85.inspection(zones,Mock(),Mock(capture=True),move=True,atlas=self.out)
        self.assertEqual([c.args[1] for c in self.session.call_args_list],[z+'-C' for z in zones])
        self.assertEqual(result['extinguishers']['count'],3)
        for z in zones:
            photo=result['zones'][z]['arrival_photo']
            self.assertEqual(photo['station'],z+'-C')
            self.assertTrue((folder/photo['path']).is_file())

    def test_open_door_does_not_authorize_an_interior_visit(self):
        from unittest.mock import Mock
        from as2_agent.inspection import lab85
        lab85.authorize.return_value='station_auto'
        self.data['stations'].update(room()['stations'])
        self.data['zones']=room()['zones']
        for f in self.batch:f.update(station='MEETING-C',pose=[-1.,0.,0.])
        self.judge.return_value=dict(status='UNKNOWN',people='UNKNOWN',light='ON',door='OPEN')
        folder,result=lab85.inspection(['MEETING'],Mock(),Mock(capture=True),move=True,atlas=self.out)
        self.assertEqual([c.args[1] for c in self.session.call_args_list],['MEETING-C'])
        self.assertNotIn('arrival_photo',result['zones']['MEETING'])
        self.assertEqual(result['zones']['MEETING']['people'],'UNKNOWN')

    def test_wrong_or_incomplete_robot_burst_never_counts(self):
        from unittest.mock import Mock
        from as2_agent.inspection import lab85
        lab85.authorize.return_value='station_auto'
        self.data['stations']['ROBOT-C']=[1.,2.,0.]
        self.batch[0]['station']='ROBOT-C'
        _,result=lab85.inspection(['ROBOT'],Mock(),Mock(capture=True),move=True,atlas=self.out)
        self.assertEqual(result['zones']['ROBOT']['status'],'UNREACHED')
        self.assertNotIn('arrival_photo',result['zones']['ROBOT'])
        self.judge.assert_not_called()

    def test_saved_home_does_not_authorize_a_return(self):
        from unittest.mock import patch
        with patch.object(p,'read_home',return_value=dict(pose=[3.,4.,0.])) as marker:
            _,result=self.run_visit(atlas=self.out)
        marker.assert_not_called()
        self.assertEqual([c.args[1] for c in self.session.call_args_list],['CART-C'])
        self.assertNotIn('return_home',result)

    def test_agent_visits_cart_then_home_using_one_navigation_entry(self):
        from as2_agent.agent.runner import Agent
        from unittest.mock import Mock,patch
        from as2_agent.inspection import lab85
        agent=Agent(Mock(),self.out,"as2",allow_motion=True)
        agent.lab_atlas=self.out
        agent.model.reply.return_value='{"tool":"inspect_lab","zones":["CART"],"then":"return_home"}'
        home=dict(pose=[3.,4.,0.])
        self.session.side_effect=[self.session.return_value,
                                  ([],dict(outcome='RETURNED',pose=[3.306,4.,.14],home_entry_m=.282))]
        with patch.object(p,'read_home',return_value=home):
            result=agent.ask('检查小车数量，并返回定好的返回地点')
        self.assertEqual(result['status'],'done',result)
        self.assertEqual([c.args[1] for c in self.session.call_args_list],['CART-C','HOME'])
        self.assertEqual(self.session.call_args.kwargs['home_id'],lab85.dataset_id(home))
        self.assertEqual(result['steps'][1]['result']['outcome'],'RETURNED')
        self.assertIn('返回固定点',(self.out/'index.html').read_text())
        page=(self.out/result["steps"][0]["result"]["report"]).read_text()
        self.assertIn('入区半径 30 厘米',page)
        self.assertIn('停靠半径 40 厘米',page)
        self.assertIn('距中心约 31 厘米',page)

    def test_explicit_return_requires_saved_marker_before_departure(self):
        with self.assertRaisesRegex(ValueError,'固定返回点'):
            self.run_visit(atlas=self.out,require_home=True)
        self.session.assert_not_called()

    def test_live_arrival_keeps_exact_jpeg_and_logs_daily_count(self):
        folder,result=self.run_visit()
        self.assertEqual(self.session.call_args.args[1:3],('CART-C','visit'))
        self.assertTrue(self.session.call_args.kwargs['live'])
        photo=result['zones']['CART']['arrival_photo']
        self.assertEqual(photo['station'],'CART-C')
        frame=next(f for f in self.batch if f['sensor_time']==photo['sensor_time'])
        self.assertEqual((folder/photo['path']).read_bytes(),frame['jpeg'])
        self.assertEqual(photo['captured_at'],frame['captured_at'])
        self.assertIn(photo['path'],(folder/'index.html').read_text())
        self.assertNotIn('证据图仅保留脱敏',(folder/'index.html').read_text())
        self.assertFalse((folder/'report.pdf').exists())
        self.assertIn("实见 2 辆",(self.out/'daily/2026-12-25.csv').read_text())
        self.assertEqual(result['completed'],['CART'])
        (folder/photo['path']).unlink()
        with self.assertRaises(ValueError):
            self.run_visit(resume=folder)

    def test_blocked_device_view_needs_visible_inventory_and_valid_station(self):
        for f in self.batch:
            f["pose"]=[1.02,2.,.35]
        self.session.return_value=(self.batch,dict(station="CART-C",outcome="OBSERVED",
                                                   samples=3,blocked_view85=True,cart_entry_m=.2))
        for count,status in ((2,"OK"),(1,"MISMATCH"),(0,"UNKNOWN"),(None,"UNKNOWN")):
            self.judge.return_value=dict(status="OK" if count==2 else "MISMATCH" if count is not None else "UNKNOWN",
                                          count=count,reason="画面不完整" if count is None else "三帧核对",
                                          count_source="VISUAL_INVENTORY")
            folder,result=self.run_visit()
            row=result["zones"]["CART"]
            self.assertEqual(row["status"],status)
            self.assertEqual(row["count"],count or None)
            self.assertIn((folder/row["arrival_photo"]["path"]).read_bytes(),[f["jpeg"] for f in self.batch])
        self.batch[0]["pose"]=[1.02,2.,1.3]
        self.judge.reset_mock()
        _,result=self.run_visit()
        self.assertEqual(result["zones"]["CART"]["status"],"UNREACHED")
        self.judge.assert_not_called()

    def test_remote_or_incomplete_view_cannot_count_as_arrival(self):
        for field,bad in [('pose',[0,0,0]),('pose',[1,2,.3]),('station','START'),('jpeg',None),('sensor_time',124)]:
            with self.subTest(field=field):
                original=self.batch[0][field]
                self.batch[0][field]=bad
                folder,result=self.run_visit()
                self.batch[0][field]=original
                self.assertEqual(result['status'],'PARTIAL')
                self.assertFalse(result['completed'])
                self.assertFalse(list((folder/'evidence').glob('*.jpg')))
                self.judge.assert_not_called()

    def test_unreached_main_view_never_uses_side_or_start(self):
        self.session.return_value=([],dict(outcome='NO_ROUTE'))
        _,result=self.run_visit()
        self.session.assert_called_once()
        self.assertFalse(result['completed'])
        self.judge.assert_not_called()

    def test_explicit_opt_out_keeps_redaction(self):
        folder,result=self.run_visit(save_originals=False)
        self.assertNotIn('arrival_photo',result['zones']['CART'])
        self.assertFalse(list((folder/'evidence').glob('*.jpg')))

    def test_failed_inference_keeps_proof_in_partial_report(self):
        import json
        self.judge.side_effect=RuntimeError("offline model failed")
        with self.assertRaises(RuntimeError):
            self.run_visit()
        folder=next(self.out.glob('visit_*'))
        result=json.loads((folder/'result.json').read_text())
        self.assertEqual(result['status'],'PARTIAL')
        self.assertIsNone(result['zones']['CART']['count'])
        self.assertTrue((folder/result['zones']['CART']['arrival_photo']['path']).is_file())


if __name__=='__main__':
    unittest.main()
