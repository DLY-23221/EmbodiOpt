"""Point visits exercise the common planner and offline command verifier, without DDS."""
import sys
import unittest
from copy import deepcopy
from unittest.mock import patch
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'src'), str(root/'core'), str(root)]
from tests_lab85 import _VisitFixture
from tests65 import scene, door
from as2_agent.app.drive56 import verified
from as2_agent.navigation.nav50 import Local, rollout
from as2_agent.navigation.lattice50 import sweep, corridor56
from as2_agent.navigation.grid50 import M, rot
from path6 import MID
from as2_agent.inspection.semantic85 import StationRoute
from as2_agent.inspection.station85 import PointVisit


class StructuralEdges(unittest.TestCase):
    def test_flat_lab_retires_only_reobserved_pure_drop_history(self):
        from as2_agent.navigation.grid50 import Map
        from as2_agent.inspection.semantic85 import WallMap
        ground=np.array([[x,y] for x in (.45,.50,.55) for y in (-.05,0.,.05)])
        hit=np.array([[.5,0.]])
        empty=np.empty((0,2))
        for case in ("flat","unknown","mixed","persistent","gap","partial","rebind","unbound","guard"):
            model=WallMap(np.zeros((40,40),bool),np.array([-20,-20]),
                          floor=np.full((40,40),case!="unknown"))
            binding=object()
            grid=Map()
            for i in range(3):
                if case=="rebind" and i==2:
                    binding=object()
                ctx=(model,np.zeros(3),binding,{})
                if case=="unbound" or (case=="gap" and i==1):
                    ctx=None
                obs=hit if i==0 or case=="persistent" else empty
                neg=np.ones(len(obs),bool)
                if case=="mixed" and i==0:
                    obs=np.vstack((obs,hit))
                    neg=np.array([True,False])
                v=grid.update(np.zeros(3),1.+.1*i,obs,ground if case!="partial" else hit,
                              obs,guard=hit if case=="guard" else empty,
                              floor_context=ctx,negative=neg)
                self.assertEqual(v.occ[M+10,M],case!="flat" or i<2,(case,i))

    def setUp(self):
        from as2_agent.inspection.semantic85 import WallMap
        wall=np.zeros((40,40),bool)
        wall[21:38,22]=True
        self.floor=~wall
        self.model=WallMap(wall,np.array([-20,-20]),floor=self.floor)
        self.point=PointVisit()
        self.point.bind(np.zeros(3),np.zeros(3),4,100000000,np.zeros(3))
        self.group=dict(kind42="BULK",points=700,decision="CONFIRMED",sign=1,
                        cells=[[x,2] for x in range(3,16)]+[[10,0]],centre_mm=[500,80,400])
        self.info=dict(registered=True,map47=dict(epoch=4),scan_ns=200000000,
                       evidence19=dict(clusters=[self.group],range64={}))

    def test_no_unregistered_unknown_unrelated_or_independent_obstacle(self):
        for what in ("valid","no_fix","epoch","stale","pole","negative","unknown","other"):
            with self.subTest(what=what):
                self.setUp()
                if what=="no_fix":self.point.origin=None
                if what=="epoch":self.info["map47"]["epoch"]=5
                if what=="stale":self.info["scan_ns"]=750000000
                if what=="pole":self.group["kind42"]="POLE"
                if what=="negative":self.group["sign"]=-1
                if what=="unknown":self.model.floor[30,20]=False
                if what=="other":self.group["cells"]=[[10,0]]
                edge=self.model.edge_cells(self.point,np.zeros(3),self.info)
                self.assertEqual(edge,{(10,0)} if what=="valid" else set())

    def test_surveyed_wall_tip_review_follows_a_contiguous_return_not_a_nearby_object(self):
        self.group["cells"]=[[x,2] for x in range(3,16)]+[[10,y] for y in range(1,-6,-1)]
        edge=self.model.edge_cells(self.point,np.zeros(3),self.info)
        self.assertIn((10,-4),edge)
        self.assertNotIn((10,-5),edge)
        self.group["cells"].remove([10,-1])
        self.assertNotIn((10,-4),self.model.edge_cells(self.point,np.zeros(3),self.info))
        self.group["cells"].append([10,-1])
        self.model.floor[30,19]=False
        self.assertNotIn((10,-4),self.model.edge_cells(self.point,np.zeros(3),self.info))

    def test_registered_jamb_attached_bulk_is_nominated_only_for_ray_review(self):
        # Most of this group is on the open leaf, not on surveyed walls.
        self.model.jambs=np.array([[.5,.1],[.5,-.7]])
        self.group["cells"]=[[x,2] for x in range(7,12)]+[[10,y] for y in range(1,-5,-1)]
        def candidates():
            return self.model.edge_cells(self.point,np.zeros(3),self.info,door_bound=True)
        self.assertIn((10,-3),candidates())
        self.assertNotIn((10,2),candidates())
        self.assertNotIn((10,-3),self.model.edge_cells(self.point,np.zeros(3),self.info))
        self.group["cells"].remove([10,0])
        self.assertNotIn((10,-3),candidates())

    def test_dense_mapped_tip_needs_three_same_height_scans_and_all_endpoints(self):
        from as2_agent.navigation.grid50 import Map
        from types import SimpleNamespace
        empty=np.empty((0,2))
        for case in ("verified","no_atlas","one_obscured","gap","hit"):
            grid=Map()
            for i in range(1,5):
                pts=([[500,0,0,400,1]]*22 if i==1 else [[1100,0,0,400,1],[1050,0,0,400,1]])
                if i==1 and case=="one_obscured":
                    pts[-1]=[500,0,0,460,1]
                if i==3 and case=="hit":
                    pts.append([500,0,0,400,1])
                diag=dict(evidence19=dict(clusters=[self.group] if i==1 else [],range64={}),
                          registered=True,scan_ns=i*100000000,plane=[0.,0.,-.4])
                if case=="gap" and i==3:diag["scan_ns"]+=80000000
                w=SimpleNamespace(diag=diag,points64=np.array(pts),
                    scan64=dict(origin=np.zeros((len(pts),3)),ring=np.arange(len(pts))))
                hits=np.array([[.5,0.]]) if i==1 else empty
                edge={(10,0)} if case!="no_atlas" else set()
                scene=grid.update(np.zeros(3),i*.1,hits,empty,hits,ray_world=w,atlas_edges=edge)
                self.assertEqual(scene.occ[M+10,M],case!="verified" or i<4,case)
                if i==1 and case=="verified":
                    self.assertEqual(diag["evidence19"]["range64"]["atlas_tracked85"],1)

    def test_only_independent_same_height_rays_can_retire_a_previous_wall_extension(self):
        from as2_agent.navigation.grid50 import Map
        from types import SimpleNamespace
        empty=np.empty((0,2))
        edge=self.model.edge_cells(self.point,np.zeros(3),self.info)
        for case in ("through","no_map","above","hit","mixed","drop","one_ring"):
            grid=Map()
            for i in range(1,5):
                pts=[[500,0,0,400,1]] if i==1 else [[1100,0,0,400,1],[1050,0,0,400,1]]
                if i>1 and case=="above":
                    pts=[[x,y,z+200,h+200,k] for x,y,z,h,k in pts]
                if case=="hit" and i==3:pts.append([500,0,0,400,1])
                groups=[self.group] if i==1 else []
                if i==1 and case in ("mixed","drop"):
                    groups.append(dict(self.group,sign=-1 if case=="drop" else 1))
                diag=dict(evidence19=dict(clusters=groups,range64={}),registered=True,
                          scan_ns=i*100000000,plane=[0.,0.,-.4])
                w=SimpleNamespace(diag=diag,points64=np.array(pts),
                    scan64=dict(origin=np.zeros((len(pts),3)),
                                ring=np.zeros(len(pts)) if case=="one_ring" else np.arange(len(pts))))
                hits=np.array([[.5,0.]]) if i==1 else empty
                scene=grid.update(np.zeros(3),i*.1,hits,empty,hits,ray_world=w,
                                  atlas_edges=edge if case!="no_map" else set())
                self.assertEqual(scene.occ[M+10,M],case!="through" or i<4,case)


class StationRearExtent(unittest.TestCase):
    def check(self,xy,*,rows=11,kind="station",obstacle=None,native=None):
        from as2_agent.following.trail58 import Trail
        from as2_agent.inspection.semantic85 import project_fixed
        from as2_agent.navigation.recovery57 import linear_exit,straight
        live=scene([])
        live.live_grid62=dict(occ=[],weak=[],drops=[])
        live.history63=dict(rear=[[x,y] for x in range(-rows,-7) for y in range(-5,6)],
                            rear_brake63=[[-14,0]] if rows>=15 else [])
        if obstacle=="rolling":
            live.occ[M-14,M+3]=True
            live.refresh70()
        elif obstacle:
            live.live_grid62[obstacle]=[[-14,3]]
        s=project_fixed(live,np.zeros(3),np.array([xy]))
        r=dict(task=1,seq=10,stamp_ns=123,back57=True,trail58=True,gap_ms=5,
               mission78=dict(kind=kind),strips57=dict(rear=dict(raw_ok58=True,stamp58=123)),
               path=dict(registered=True,map47=dict(epoch=1),scan_ns=123,
                         odom30=[0.,0.,0.],evidence19=dict(clusters=[])))
        if native is not None:
            s.native85=(np.empty((0,2)),np.array([native]),.02)
        self.trail,self.row,self.scene=Trail(),r,s
        ok=self.trail.check(r,s,None)
        self.audit=r["rear58"]
        if ok:
            s.rear=s.exit57=True
            self.assertTrue(linear_exit(s,straight(s,-s.probe58),receding=True))
        return ok

    def test_short_retreat_excludes_only_atlas_cells_beyond_braking_strip(self):
        self.assertTrue(self.check([-.7482,.2548]),self.audit)
        self.assertAlmostEqual(self.audit["required_m"],.17)
        self.assertAlmostEqual(self.audit["limit_m"],.15)
        self.assertTrue(self.check([-.7482,.2548],rows=15),self.audit)
        self.assertAlmostEqual(self.audit["required_m"],.22)
        self.assertAlmostEqual(self.audit["limit_m"],.20)
        self.assertFalse(self.check([-.7482,.2548],kind="approach"))

    def test_exit_staging_tries_shorter_braking_strips_before_binding(self):
        # HOME, after stopping in the room. Online ground covers all 66 cells.
        for x,probe,length in ((-.6923,.17,.15),(-.62,.12,.10),(-.57,.07,.05)):
            with self.subTest(x=x):
                self.assertTrue(self.check([x,.269],rows=13),self.audit)
                self.assertEqual((self.scene.probe58,self.scene.trail_limit58),(probe,length))
                self.assertEqual(self.trail.segment[1]["required_m"],probe)
                self.assertNotIn("blocked_by",self.audit)
                checks=self.audit["retreat_checks85"]
                self.assertEqual([v["probe_m"] for v in checks],
                                 [v for v in (.22,.17,.12,.07) if v>=probe])
                self.assertEqual(checks[0]["blocked_by"],"ATLAS")
                self.assertEqual(checks[-1]["status"],"CLEAR")

    def test_shorter_strip_rechecks_floor_edges_and_reuses_stamped_handoff(self):
        from as2_agent.following.trail58 import PROBE85
        self.assertTrue(self.check([-.6923,.269],rows=13))
        s=self.scene
        s.history63["rear"]=[(x,y) for x,y in s.history63["rear"]
                             if abs(x+12)>1 or abs(y)>1]
        s.history63["rear_brake63"]=[[-14,0]]
        # The isolated hole at x=-12 is on the edge of a 17 cm probe.
        self.assertTrue(self.trail.check(self.row,s,None))
        self.assertEqual(s.trail_limit58,.10)
        self.assertEqual(self.row["rear58"]["options58"][0],dict(need=.17,map=False))
        calls=[]
        measured=PROBE85[PROBE85[:,0]>=-13]
        info=dict(supported=True,known=len(measured),measured=measured,
                  epoch=1,stamp=123,probe_m=.22)
        s.rear_floor85=lambda: calls.append(1) or info
        self.assertTrue(self.trail.check(self.row,s,None))
        self.assertEqual(calls,[1])
        self.assertEqual(self.row["rear58"]["floor_source85"],"ATLAS_RECENT")
        self.assertEqual(s.trail_limit58,.15)
        info["stamp"]=122
        self.assertTrue(self.trail.check(self.row,s,None))
        self.assertNotIn("floor_source85",self.row["rear58"])
        self.assertEqual(s.trail_limit58,.10)

    def test_invalid_stopping_distance_never_gets_a_segment(self):
        with patch("as2_agent.following.trail58.reverse_vx",return_value=-.45):
            self.assertFalse(self.check([-1.,0.],rows=13))
        self.assertEqual(self.audit["reason"],"BRAKE_VETO")
        self.assertIsNone(self.trail.segment)

    def test_full_braking_strip_includes_outer_atlas_cell_corner(self):
        self.assertTrue(self.check([-.78,.269],rows=15),self.audit)
        self.assertEqual(self.audit["required_m"],.22)
        self.assertEqual(self.audit["limit_m"],.20)
        self.assertEqual(self.audit["retreat_checks85"][0]["status"],"MAP_OCCUPIED")

    def test_swept_native_cell_also_triggers_shorter_probe(self):
        self.assertTrue(self.check([-1.,0.],rows=13,native=[-.61,0.]),self.audit)
        self.assertEqual(self.audit["retreat_checks85"][0]["status"],"SWEEP_VETO")
        self.assertEqual(self.scene.trail_limit58,.15)

    def test_running_leg_cannot_switch_to_shorter_strip(self):
        from as2_agent.navigation.nav50 import Retreat
        self.assertTrue(self.check([-1.,0.],rows=13))
        back=Retreat(np.zeros(2),np.array([-1.,0.]),.2,0.,"NO_ROUTE",10)
        self.scene.atlas85[1][0]=[-.6923,.269]
        self.row["seq"]+=1
        self.assertFalse(self.trail.check(self.row,self.scene,back))
        self.assertEqual(self.row["rear58"]["reason"],"MAP_OCCUPIED")
        self.assertTrue(self.row["rear58"]["locked63"])
        self.assertEqual(self.trail.segment[1]["required_m"],.22)

    def test_locked_strip_tracks_endpoint_and_includes_measured_stop(self):
        from as2_agent.navigation.nav50 import Retreat
        self.assertTrue(self.check([-.6923,.269],rows=13))
        back=Retreat(np.zeros(2),np.array([-1.,0.]),.15,0.,"NO_ROUTE",10)
        self.scene.atlas85[1][0]=[-.5923,.269]
        self.row["path"]["odom30"]=[-.10,0.,0.]
        self.row["seq"]+=1
        self.scene.reverse_stop85=.05
        self.assertTrue(self.trail.check(self.row,self.scene,back),self.row["rear58"])
        self.assertAlmostEqual(self.scene.probe58,.07)
        self.assertEqual(self.row["rear58"]["required_m"],.17)
        self.assertTrue(self.row["rear58"]["locked63"])
        # At the same position, a longer measured stopping path must veto.
        self.scene.reverse_stop85=.15
        self.assertFalse(self.trail.check(self.row,self.scene,back))
        self.assertEqual(self.row["rear58"]["blocked_by"],"ATLAS")

    def test_short_retreat_still_checks_cell_edges_and_live_rear(self):
        self.assertFalse(self.check([-.56,0.],rows=13))
        self.assertEqual(self.audit["blocked_by"],"ATLAS")
        self.assertIsNone(self.trail.segment)
        self.assertEqual(len(self.audit["retreat_checks85"]),4)
        for obstacle in ("rolling","occ","weak","drops"):
            self.assertFalse(self.check([-.7482,.2548],obstacle=obstacle))
        self.assertFalse(self.check([-.7482,.2548],rows=0))
        self.assertEqual(self.audit["reason"],"NO_MAP_SUPPORT")


class SweptCells(unittest.TestCase):
    def test_station_nose_reprojection_preserves_original_edge_and_current_scan(self):
        from as2_agent.navigation.grid50 import Map, Observations
        from as2_agent.inspection.semantic85 import WallMap,project_fixed
        from tests50 import case
        from path6 import N
        # HOME 449. A 45 cm scan square rounded into a rotated bin at
        # (43.2, -0.2) cm. Its corner falsely protruded into the nose.
        grid=Map()
        empty=np.empty((0,2))
        grid.update(np.array([.0017,-.00048,0.]),.9,empty,empty,empty)
        pose=np.array([0.,0.,-.6157])
        obs=Observations()
        floor=np.ones((41,41),bool)
        model=WallMap(np.zeros_like(floor),np.array([-20,-20]),floor=floor)
        def read(seq,hit,protected=False):
            row=case(seq,kind="EDGE")
            row["path"]["odom30"]=pose.tolist()
            ev=row["path"]["evidence19"]
            ev["clusters"][0].update(decision="CONFIRMED" if hit else "PENDING",
                                     count=10 if hit else 1,cells=[[9,0]],protect=protected)
            ev["confirmed"]=[[9,0]] if hit else []
            p,hits,raw,_,_=obs.update(row)
            live=grid.update(p,seq*.1,hits,empty,raw,fringe62=np.zeros(len(hits),bool),
                             source62=obs.source62,edge85=obs.edge85)
            live.occupied63=np.zeros((N,N),bool)
            live.occupied63[MID+9,MID]=hit
            live.warning63=np.zeros_like(live.occupied63)
            return live
        def check(live,advance=0.):
            line=np.array([[0.,0.,pose[2]],[*(advance*rot(pose[2])[:,0]),pose[2]]])
            return sweep(project_fixed(model.reconcile(live,pose,{}),pose,empty),line)
        for seq in (10,11):
            live=read(seq,seq==10)
            self.assertFalse(live.scan_sources63)
            self.assertEqual(sweep(live,np.array([[0.,0.,pose[2]]])),"COLLISION")
            self.assertEqual(check(live),"CLEAR")
            self.assertEqual(check(live,.03),"COLLISION")
            live.warning63[MID+8,MID]=True
            self.assertEqual(check(live),"COLLISION")
            live.warning63[:]=False
            model.floor[:]=False
            self.assertEqual(check(live),"COLLISION")
            model.floor[:]=True
            live.room_mask85=live.occ.copy()
            self.assertEqual(check(live),"COLLISION")
        self.assertEqual(check(read(12,True,protected=True)),"COLLISION")
        self.assertEqual(check(read(13,True)),"COLLISION")

    def test_jamb_fringe_uses_original_square_only_with_complete_history_and_known_floor(self):
        from as2_agent.inspection.semantic85 import WallMap
        from path6 import N
        live=scene([])
        k=(M+13,M+4)
        live.occ[k]=True
        live.pose62=np.zeros(3)
        live.current70=np.zeros_like(live.occ)
        live.occupied63=np.zeros((N,N),bool)
        live.warning63=np.zeros_like(live.occupied63)
        live.scan_sources63={k:([(.664,.22,.1)],False,.9)}
        floor=np.ones((41,41),bool)
        def boxes(ends):
            atlas=WallMap(np.zeros_like(floor),np.array([-20,-20]),floor=floor,door=ends)
            return atlas.original_layer(live,np.zeros(3))
        ends=[[.67,.4],[.67,-.4]]
        self.assertIsNone(boxes(None))
        self.assertIsNone(boxes([[2.,.4],[2.,-.4]]))
        np.testing.assert_allclose(boxes(ends)[1],[[.664,.22]])
        live.current70[k]=True
        self.assertIsNone(boxes(ends))
        live.current70[k]=False
        floor[:]=False
        self.assertIsNone(boxes(ends))
        self.assertTrue(live.occ[k])

    def test_revisit_1412_uses_full_original_boxes_and_respects_new_occupancy(self):
        from as2_agent.inspection.semantic85 import WallMap,project_fixed
        from as2_agent.navigation.recovery57 import yaw_path,assess
        from path6 import N
        v=scene([])
        v.yaw=2.953
        v.offset=np.array([-.0085,-.0242])
        key=(M-9,M-2)
        v.occ[key]=True
        v.refresh70()
        v.pose62=np.zeros(3)
        v.current70=np.zeros_like(v.occ)
        v.occupied63=np.zeros((N,N),bool)
        v.warning63=np.zeros_like(v.occupied63)
        boxes=[(.448,.2,-.002)]
        v.scan_sources63={key:(boxes,False,.99)}
        floor=np.ones((41,41),bool)
        wall=np.zeros_like(floor)
        wall[30,25]=True
        fixed=np.array([[.50,.25]])
        model=WallMap(wall,np.array([-20,-20]),floor=floor)
        pose=np.zeros(3)
        def view():
            return project_fixed(model.reconcile(v,pose,{}),pose,fixed)
        arc=yaw_path(v,.282)
        self.assertEqual(assess(project_fixed(v,pose,fixed),arc),"COLLISION")
        self.assertEqual(assess(view(),arc),"CLEAR")
        for mask,k in ((v.current70,key),(v.occupied63,(MID+8,MID+4)),(v.warning63,(MID+8,MID+4))):
            mask[k]=True
            self.assertEqual(assess(view(),arc),"COLLISION")
            mask[k]=False
        v.room_mask85=v.occ.copy()
        self.assertEqual(assess(view(),arc),"COLLISION")
        del v.room_mask85
        boxes.append((.418,.19,0.))
        self.assertEqual(assess(view(),arc),"COLLISION")
        self.assertTrue(v.occ[key])

    def test_mapped_wall_uses_its_measured_extent_but_cannot_clear_a_live_obstacle(self):
        from as2_agent.inspection.semantic85 import WallMap,project_fixed
        from as2_agent.navigation.grid50 import D
        fixed=np.array([[0.,.25]])
        walls=np.zeros((31,31),bool)
        walls[15,20]=True
        fine=np.zeros((100,100),np.int8)
        fine[50,63]=100                  # Actual wall starts at y=.26.
        v=scene([])
        pose=np.array([0.,.02,0.])
        arc=np.array([[0.,0.,0.]])
        self.assertEqual(sweep(project_fixed(v,pose,fixed),arc),"COLLISION")
        def view():
            model=WallMap(walls,np.array([-15,-15]),fine=fine,origin=np.array([-50,-50]))
            return project_fixed(model.reconcile(v,pose,{}),pose,fixed)
        self.assertEqual(sweep(view(),arc),"CLEAR")
        from as2_agent.navigation.recovery57 import source_clear
        from sweep16 import DEFAULT
        self.assertTrue(source_clear(view(),arc,0.,DEFAULT))
        self.assertGreater(corridor56(view(),arc),.42)
        self.assertTrue(view().occ[M,M+round(.23/D)])   # Search raster stays conservative.
        for value in (-1,100):
            fine[50,61]=value
            self.assertEqual(sweep(view(),arc),"COLLISION")
            self.assertFalse(source_clear(view(),arc,0.,DEFAULT))
        fine[50,61]=0
        v.occ[M,M+4]=True
        v.refresh70()
        self.assertEqual(sweep(view(),arc),"COLLISION")
        self.assertIsNone(v.atlas85)

    def test_reverse_braking_uses_verified_nonwall_source_cells(self):
        from as2_agent.inspection.semantic85 import WallMap,project_fixed
        from as2_agent.navigation.recovery57 import braking_exit
        from follow17 import LIMIT
        # Same projection as the doorway stop: only a corner of a 5 cm
        # square intersects a 2 cm occupied source cell.
        pose=np.array([0.,.02,0.])
        walls=np.zeros((31,31),bool)
        occupied=walls.copy()
        occupied[15,20]=True
        fine=np.zeros((100,100),np.int8)
        fine[50,63]=100
        def view():
            model=WallMap(walls,np.array([-15,-15]),fine=fine,origin=np.array([-50,-50]),
                          occupied=occupied)
            self.assertFalse(model.walls.any())
            live=scene([])
            live.rear=live.exit57=True
            return project_fixed(model.reconcile(live,pose,{}),pose,np.array([[0.,.25]]))
        audit={}
        self.assertTrue(braking_exit(view(),[-.02,.035,.088],LIMIT,audit=audit))
        self.assertEqual(audit,{})
        for hazard in (100,-1):
            fine[50,61]=hazard
            audit={}
            self.assertFalse(braking_exit(view(),[-.02,.035,.088],LIMIT,audit=audit))
            self.assertEqual(audit,dict(source="ATLAS",cell_m=.02))
        fine[50,61]=0
        fine[50,63]=0  # no corresponding hit in the source map
        audit={}
        self.assertFalse(braking_exit(view(),[-.02,.035,.088],LIMIT,audit=audit))
        self.assertEqual(audit,dict(source="ATLAS",cell_m=.05))

    def test_door_sweep_reaches_source_cells_beyond_normal_near_field(self):
        from as2_agent.inspection.semantic85 import WallMap,project_fixed
        from as2_agent.inspection.meeting85 import DoorRoute
        from as2_agent.navigation.lattice50 import dense
        # The 5 cm wall cell touches the route at x=1.40, but only its
        # outermost two centimetres contain a measured obstacle.
        pose=np.zeros(3)
        walls=np.zeros((60,60),bool)
        walls[38,14]=True
        fine=np.zeros((160,160),np.int8)
        fine[90,31]=100
        fixed=np.array([[1.40,.20]])
        path=dense(np.array([pose,[1.32,0.,0.]]))
        route=DoorRoute(path,fixed,exit_index=1)
        def view():
            model=WallMap(walls,np.array([-10,-10]),fine=fine,origin=np.array([-20,-20]))
            return model.reconcile(scene([]),pose,{})
        self.assertEqual(sweep(project_fixed(view(),pose,fixed),path,half_width=.19),"COLLISION")
        self.assertEqual(sweep(route.local_scene(view(),pose),path,half_width=.19),"CLEAR")
        for value in (-1,100):
            fine[90,29]=value
            self.assertEqual(sweep(route.local_scene(view(),pose),path,half_width=.19),"COLLISION")

    def test_missing_or_unclassified_fixed_wall_keeps_full_extent(self):
        from as2_agent.inspection.semantic85 import WallMap,project_fixed
        pose=np.array([0.,.02,0.])
        for wall in (False,True):
            fine=np.zeros((100,100),np.int8)
            walls=np.full((31,31),wall)
            if not wall:
                fine[50,63]=100
            model=WallMap(walls,np.array([-15,-15]),fine=fine,origin=np.array([-50,-50]))
            v=project_fixed(model.reconcile(scene([]),pose,{}),pose,np.array([[0.,.25]]))
            self.assertEqual(sweep(v,np.array([[0.,0.,0.]])),"COLLISION")

    def test_meeting_1120_all_three_checks_accept_the_same_turn(self):
        from as2_agent.navigation.pivot61 import free
        from as2_agent.navigation.recovery57 import assess, yaw_path
        v = scene([])
        v.yaw = 1.8424813374876976
        v.hits = np.array([[-.33711964, .36281999]])
        arc = yaw_path(v, 1.320193242520266)
        self.assertEqual(assess(v, arc), 'CLEAR')
        self.assertTrue(free(v.hits, arc))
        self.assertGreaterEqual(corridor56(v, arc), .42)
        # A different, closer return invalidates the same turn immediately.
        v.hits = np.vstack((v.hits, [-.33711964, .31281999]))
        self.assertEqual(assess(v, arc), 'COLLISION')
        self.assertFalse(free(v.hits, arc))
        self.assertLess(corridor56(v, arc), .42)

    def test_grid_axis_separates_oblique_corners_but_touch_is_occupied(self):
        from as2_agent.navigation.pivot61 import free
        v = scene([])
        pose = np.array([[0., 0., np.pi/4]])
        for axis in (0, 1):
            corner = np.array([(.4+.21)/np.sqrt(2)+.025, (.4-.21)/np.sqrt(2)])
            if axis:
                corner = corner[::-1]
            v.hits = corner[None].copy()
            self.assertEqual(sweep(v, pose), 'COLLISION')
            self.assertLess(corridor56(v, pose), .42)
            v.hits[0,axis] += .001
            self.assertEqual(sweep(v, pose), 'CLEAR')
            self.assertTrue(free(v.hits, pose, 0.))
            self.assertFalse(free(v.hits, pose, .002))
            self.assertGreaterEqual(corridor56(v, pose), .42)

    def test_departure_omits_only_real_receding_overlap(self):
        from as2_agent.inspection.departure85 import Departure
        step = Departure(np.zeros(3),'FORWARD',1)
        hits = np.array([[-.43,.1],[-.424,.1],[-.40,.237],[.40,.1]])
        np.testing.assert_array_equal(step.receding(hits), [False,True,False,False])

    def test_sampling_covers_motion_between_clear_endpoints(self):
        from as2_agent.navigation.pivot61 import free
        v = scene([])
        for path, hit in (([[0.,0.,-.7],[0.,0.,.7]], [.47,0.]),
                          ([[0.,0.,0.],[1.,0.,0.]], [.5,0.])):
            v.hits = np.array([hit])
            path = np.array(path)
            for q in path:
                self.assertEqual(sweep(v,q[None]), 'CLEAR')
            self.assertEqual(sweep(v,path), 'COLLISION')
            self.assertFalse(free(v.hits,path))
            self.assertLess(corridor56(v,path), .42)

    def test_straight_narrow_gap_keeps_actual_cell_area_and_width(self):
        from as2_agent.navigation.lattice50 import dense
        from as2_agent.navigation.recovery57 import assess
        v = scene([])
        path = dense(np.array([[0.,0.,0.],[.5,0.,0.]]))
        v.hits = np.array([[.45,.217],[.45,-.217]])
        self.assertEqual(assess(v,path,.38),'CLEAR')
        self.assertEqual(assess(v,path,.42),'COLLISION')
        self.assertAlmostEqual(corridor56(v,path), .384, delta=.00011)
        v.hits[0,1] = .215
        self.assertEqual(assess(v,path,.38),'COLLISION')
        self.assertLess(corridor56(v,path), .38)

    def test_turn_before_door_does_not_widen_straight_segment(self):
        from as2_agent.navigation.lattice50 import dense
        from as2_agent.navigation.recovery57 import assess
        v = scene([])
        path = dense(np.array([[0.,0.,-.20],[0.,0.,0.],[1.2,0.,0.]]))
        v.hits = np.array([[.90,.217],[.90,-.217]])
        self.assertEqual(assess(v,path,.38),'CLEAR')
        self.assertAlmostEqual(corridor56(v,path), .384, delta=.00011)
        self.assertEqual(assess(v,path,.42),'COLLISION')
        v.hits = np.vstack((v.hits, [.36,-.25]))
        self.assertEqual(assess(v,path,.38),'COLLISION')


class AtlasWalls(unittest.TestCase):
    def test_static_square_keeps_its_native_centre_and_angle(self):
        from as2_agent.inspection.semantic85 import project_fixed
        # The two rolling offsets round to opposite sides of the true edge.
        v = scene([])
        v.offset[0] = .015
        v.refresh70()
        pose = np.zeros((1,3))
        fixed = np.array([[.45, 0.]])
        view = project_fixed(v,[.02,0.,0.],fixed)
        self.assertTrue(view.occ[M+8,M])
        self.assertEqual(sweep(view,pose),'CLEAR')
        self.assertGreaterEqual(corridor56(view,pose),.42)
        v.offset[0] = -.009
        v.refresh70()
        view = project_fixed(v,[.025,0.,0.],fixed)
        self.assertTrue(view.occ[M+9,M])
        self.assertEqual(sweep(view,pose),'COLLISION')
        self.assertLess(corridor56(view,pose),.42)
        # A rotated atlas square extends further than an unrotated square.
        view = project_fixed(v,[0.,0.,np.pi/4],np.array([[.305,.305]]))
        self.assertEqual(sweep(view,pose),'COLLISION')
        # An overlapping rolling return cannot be overwritten by that wall.
        v.occ[M+8,M] = True
        v.refresh70()
        view = project_fixed(v,[.02,0.,0.],fixed)
        self.assertEqual(sweep(view,pose),'COLLISION')

    def test_history_requires_pure_confirmed_wall_and_clear_current_cell(self):
        from as2_agent.navigation.grid50 import Map
        q = np.array([[.3, .3], [.3,.35], [.3,.4], [.3,.45], [.3,.5]])
        hits = np.vstack((q, q[2]))
        grid = Map()
        p = np.zeros(3)
        grid.update(p,0.,hits,q[:0],hits,structural=np.array([1,1,1,1,0,0],bool))
        # Rolling a cell, then seeing a pending patch and a warning must not
        # promote them or the mixed or non-wall cells to old wall duplicates.
        p[0] = .05
        v = grid.update(p,.1,q[:0],q[:0],q[1:2],guard=q[3:4])
        np.testing.assert_array_equal(np.argwhere(v.wall_history85)-M,[[5,6]])
        v = grid.update(p,.2,q[:0],q[:0],q[:0],reset=True)
        self.assertFalse(v.wall_history85.any())

    def test_precise_recovery_cannot_lose_an_atlas_square_to_rounding(self):
        from as2_agent.navigation.recovery57 import measured_clear, linear_exit, straight
        from as2_agent.inspection.semantic85 import project_fixed
        from follow17 import LIMIT
        v = scene([])
        v.offset[0] = -.009
        v.refresh70()
        view = project_fixed(v,[.026,0.,0.],np.array([[.45,0.]]))
        self.assertFalse(measured_clear(view,[0.,.05,0.],LIMIT,travel=.1))
        v.offset[0] = .009
        v.refresh70()
        view = project_fixed(v,[-.027,0.,0.],np.array([[-.65,0.]]))
        view.rear = view.exit57 = True
        self.assertFalse(linear_exit(view,straight(view,-.20)))

    def test_fusion_needs_fresh_same_wall_and_never_moves_an_intrusion(self):
        from as2_agent.inspection.semantic85 import WallMap
        v = scene([])
        v.current70 = np.zeros_like(v.occ)
        v.wall_live85 = np.zeros_like(v.occ)
        v.wall_history85 = np.zeros_like(v.occ)
        v.occ[M+1:M+11,M+6] = True
        v.occ[M+5,M+5] = True
        v.occ[M+6,M+7] = True
        v.wall_live85[M+1:M+11,M+6] = True
        v.wall_live85[M+5,M+6] = False
        v.current70[:] = v.wall_live85
        v.current70[M+5,M+5] = True
        v.wall_history85[M+5,M+6] = True
        v.wall_history85[M+6,M+7] = True
        v.refresh70()
        structural = np.zeros_like(v.occ)
        structural[M+1:M+11,M+6] = True
        walls = WallMap(structural,np.array([-M,-M]))
        for pose, status in (([0.,0.,0.],'UNVERIFIED'),([0.,.25,0.],None)):
            diag = dict(alignment85=dict(status=status)) if status else {}
            view = walls.reconcile(v,pose,diag)
            np.testing.assert_array_equal(view.occ,v.occ)
        diag = {}
        view = walls.reconcile(v,np.zeros(3),diag)
        self.assertEqual(diag['walls85']['duplicates'],1)
        self.assertFalse(view.occ[M+5,M+6])
        self.assertTrue(view.occ[M+5,M+5] and view.occ[M+6,M+7])
        self.assertTrue(v.occ[M+5,M+6])
        self.assertTrue(view.occ[v.current70].all())
        v.wall_live85[:] = False
        np.testing.assert_array_equal(walls.reconcile(v,np.zeros(3),{}).occ,v.occ)


class StationWidths(_VisitFixture, unittest.TestCase):
    def registration_run(self, offset, *, overlap=True):
        from tests57 import scanframe
        from as2_agent.localization import lidar86
        from depth43 import ROT, TL
        fix = self.point_mode([3.,0.,0.])
        for _ in range(14):
            self.point_tick()
        rng = np.random.default_rng(61)
        xyz = rng.uniform([1.1,-3.,.25],[6.,3.,2.15],(1400,3))
        raw = (xyz-TL) @ ROT["CAD_Z90"]
        mapped = xyz + [0.,offset,0.]
        fix.reference = (None,None,None,None,dict(zones={'MEETING':dict(polygon=[])}))
        fix.index = lidar86.Index([mapped,mapped])
        walls = np.zeros((141,121),bool)
        walls[55:70,48 if overlap else 105] = True
        path = StationRoute([[0.,0.],[3.,0.]],np.ones(walls.shape),
                            np.array([-50,-60]),occupied=walls)
        self.m.route = path
        def measured(*args):
            r,g=scanframe(*args)
            g.floor[:,:MID-13]=False
            return r,g
        statuses = []
        with patch('tests_lab85.scanframe',side_effect=measured):
            for _ in range(12):
                p=self.tick(False,raw=raw)
                self.m.pool.submit(lambda:None).result(timeout=2)
                self.m.review_pool.submit(lambda:None).result(timeout=2)
                statuses.append(self.r["seek57"].get("alignment85",{}).get("status"))
                self.assertTrue(p['valid'],p['why'])
        self.assertEqual(fix.register.call_count,1)
        np.testing.assert_allclose(self.m.goal_pose,[3.,0.,0.])
        self.assertEqual(len(path.fixed),15)
        return statuses

    def test_consistent_independent_scans_correct_a_small_map_offset(self):
        statuses=self.registration_run(.098)
        self.assertIn('APPLIED',statuses)
        self.assertGreater(statuses.index('APPLIED'),1)
        self.assertAlmostEqual(self.m.last_pose[1],.098,delta=.01)
        self.assertAlmostEqual(self.m.point_visit.destination[1],-.098,delta=.015)

    def test_floor_alone_cannot_shift_the_map(self):
        statuses=self.registration_run(0.)
        self.assertNotIn('APPLIED',statuses)
        self.assertIn('UNCHANGED',statuses)
        np.testing.assert_allclose(self.m.last_pose,np.zeros(3))

    def test_inconsistent_local_scan_cannot_move_a_station(self):
        statuses=self.registration_run(-.10)
        self.assertNotIn('APPLIED',statuses)
        np.testing.assert_allclose(self.m.last_pose,np.zeros(3))

    def test_correct_route_before_walls_overlap_floor(self):
        statuses=self.registration_run(.082,overlap=False)
        self.assertIn('APPLIED',statuses)
        self.assertAlmostEqual(self.m.last_pose[1],.082,delta=.01)

    def test_slide_on_a_single_wall_preserves_odometry_along_the_wall(self):
        from as2_agent.inspection.route_review85 import constrain_axis
        from types import SimpleNamespace
        index=SimpleNamespace(height_ok=lambda points,pose,info:info.update(support=.99) or True)
        for deg in (0.,45.,90.):
            along,across=rot(np.deg2rad(deg)).T
            seed=np.array([2.,.7,.1])
            raw=seed+np.r_[.09*along+.03*across,.005]
            info=dict(weak_axes_deg=[deg],support=.99,shift_margin=.012)
            fit=constrain_axis(index,None,seed,raw,info)
            np.testing.assert_allclose(fit-seed,np.r_[.03*across,.005],atol=1e-7)
            info['weak_axes_deg']=[0.,90.]
            self.assertIsNone(constrain_axis(index,None,seed,raw,info))

    def test_larger_perpendicular_shift_still_needs_structural_confirmation(self):
        from as2_agent.inspection.route_review85 import register
        from types import SimpleNamespace
        from scipy.spatial import cKDTree
        from depth43 import ROT,TL
        cloud=np.random.default_rng(24).uniform([1.,-3.,.25],[6.,3.,2.15],(1400,3))
        raw=(cloud-TL)@ROT["CAD_Z90"]
        q=np.array([.06,.08,0.])
        idx=SimpleNamespace(tree=cKDTree(cloud+[0.,.08,0.]),
                            refine_3d=lambda points,seed:q,
                            height_ok=lambda points,pose,info:info.update(support=.98) or True)
        fix=SimpleNamespace(index=idx,route_tree=object(),start_issue=lambda pose:None,
                            reference=(None,None,None,None,dict(zones={'MEETING':dict(polygon=[])})))
        def weak(tree,points,fit,info):
            info.update(weak_axes_deg=[0.],shift_margin=.02)
            return False
        with patch("as2_agent.mapping.survey87.ViewHistory.distinct",weak),patch("as2_agent.inspection.route_review85.compare_structure") as review:
            review.return_value=False
            self.assertIsNone(register(fix,raw,np.zeros(3))[0])
            review.return_value=True
            pose,diag=register(fix,raw,np.zeros(3))
            np.testing.assert_allclose(pose,[0.,.08,0.])
            self.assertEqual(diag["held_axis_deg"],0.)

    def approach_door(self, yaw=0., width=.45, *, overlay_only=False):
        self.point_mode([2.65,0.,0.])
        view = scene(door(width), (0.,0.,yaw))
        def geometry(live, odom):
            if overlay_only:
                live = deepcopy(live)
            live.occ = view.occ.copy()
            live.known[:] = True
            live.offset = np.array([0.,0. if yaw else .02])
            live.yaw = yaw
            live.refresh70()
            return live
        self.m.point_visit.planning_scene = geometry
        for _ in range(16):
            packet = self.point_tick()
        return packet

    def test_station_straight_verifies_the_whole_door(self):
        p = self.approach_door()
        self.assertTrue(p['valid'], (p['why'],self.r['nav50'].get('result')))
        self.assertEqual(p['cmd'][1:], [0.,0.])
        self.assertLessEqual(p['cmd'][0], .12)
        self.assertEqual(p['proof57'].get('envelope68'), .38)
        self.assertLess(p['proof57']['width'], .42)
        for key, value in [('width',.3799), ('opening68',.35), ('envelope68',.35)]:
            bad = deepcopy(p)
            bad['proof57'][key] = value
            self.assertFalse(verified(bad, auto_search=True))

    def test_station_curved_door_needs_matching_curvature(self):
        p = self.approach_door(.25)
        self.assertTrue(p['valid'], (p['why'],self.r['nav50'].get('result')))
        self.assertLess(p['cmd'][2],0.)
        self.assertEqual(p['proof57'].get('envelope68'), .38)
        self.assertTrue(verified(p,auto_search=True))
        p['proof57'].pop('curvature68')
        self.assertFalse(verified(p,auto_search=True))

    def test_35cm_opening_cannot_authorize_motion(self):
        p = self.approach_door(width=.4)
        self.assertNotIn('envelope68',p.get('proof57',{}))

    def test_atlas_alone_cannot_authorize_narrow_motion(self):
        p = self.approach_door(overlay_only=True)
        self.assertNotIn('envelope68',p.get('proof57',{}))

    def test_room_to_step_away_before_overlap(self):
        self.point_mode([2.5,0.,0.])
        h, step = self.point_actuator()
        def flank(row, world):
            h.recovery_scan(row,world)
            cells = [[i, 6] for i in range(-6,18)]
            world.occupied[tuple((np.asarray(cells)+MID).T)] = True
            world.diag['evidence19'].update(confirmed=cells,clusters=[dict(
                decision='CONFIRMED',points=1200,count=10,cells=cells,
                centre_mm=[300,300,310],kind42='BULK',sign=1)])
        for _ in range(26):
            p = step([1.,.95],configure=flank)
            if h.guard.last[1]:
                break
        self.assertLess(h.guard.last[1],0.,self.m.phase)
        self.assertEqual(p['proof57']['strip']['sign'],-1)
        def missing(row, world):
            flank(row, world)
            row['strips57']['right']['raw_ok58'] = False
        step([1.,.95],configure=missing)
        self.assertFalse(any(h.guard.last))


class DoorObservation(unittest.TestCase):
    # Travel parallel to a wall, then look left. The surveyed opening is
    # centred at x=.5, the oncoming lidar sees it at x=.1.
    door=[[.1,1.05],[.9,1.05]]
    goal=[.59,0.,np.pi/2]

    def test_retarget_cannot_undo_the_earlier_camera_stop(self):
        from as2_agent.inspection.doorway85 import DoorView
        from as2_agent.inspection.lab85 import station_arrival
        stop=[.05,0.,np.pi/2]
        lock=dict(along_m=0.,depth_m=.05,width_m=.8,frames=3)
        for ends in (self.door,self.door[::-1]):
            view=DoorView(ends,stop,source_pose=self.goal)
            self.assertTrue(view.restore(lock))
            np.testing.assert_allclose(view.target,stop)
            heading=view.heading(stop)
            self.assertLess(heading,stop[2])
            frames=[dict(station="MEETING-C",pose=[*stop[:2],heading],sensor_time=i,
                         captured_at="today",jpeg=b"jpg",image=np.zeros((48,64,3),np.uint8))
                    for i in (1,2,3)]
            info=dict(station="MEETING-C",outcome="OBSERVED",samples=3,door85=lock,
                      station_entry_m=.1)
            self.assertIsNotNone(station_arrival(frames,info,stop,"MEETING-C",
                                                door=ends,source_pose=self.goal))
            for frame in frames:
                frame["pose"]=self.goal
            self.assertIsNone(station_arrival(frames,info,stop,"MEETING-C",
                                             door=ends,source_pose=self.goal))
        # Jambs observed before the new waypoint can still bring it closer.
        view=DoorView(self.door,stop,source_pose=self.goal)
        self.assertTrue(view.restore(dict(lock,along_m=-.53)))
        self.assertAlmostEqual(view.target[0],-.03)

    def scan(self, x, *, floor=True, right=True, closed=False):
        from path6 import N
        v=scene([])
        v.observed63=np.zeros((N,N),bool)
        v.occupied63=np.zeros_like(v.observed63)
        v.warning63=np.zeros_like(v.observed63)
        if floor:
            v.observed63[MID+round((.1-x)/.05)-3:MID+round((.1-x)/.05)+4,MID+22:MID+31]=True
        for i in range(-23,28):
            if i<=-6 or (i>=10 and right) or closed:
                j=i-round(x/.05)
                v.occ[M+j,M+16]=True
                v.occupied63[MID+j,MID+16]=True
        v.refresh70()
        return v

    def test_observed_jambs_move_only_the_visit_endpoint(self):
        from as2_agent.inspection.doorway85 import DoorView
        view=DoorView(self.door,self.goal)
        for i,x in enumerate([-.4,-.35,-.30,-.25,-.20]):
            view.observe(self.scan(x),[x,0.,0.],(i+1)*100_000_000)
            if i<2:
                self.assertIsNone(view.lock)
        self.assertIsNotNone(view.lock)
        np.testing.assert_allclose(view.target,[.1,0.,np.pi/2],atol=.03)
        self.assertAlmostEqual(self.goal[0],.59)
        self.assertAlmostEqual(view.heading([.1,0.,0.]),np.pi/2,delta=.03)
        self.assertGreater(view.heading([.26,0.,0.]),np.pi/2+.1)

    def test_closed_door_single_edge_or_missing_floor_cannot_retarget(self):
        from as2_agent.inspection.doorway85 import DoorView
        for options in (dict(floor=False),dict(right=False),dict(closed=True)):
            view=DoorView(self.door,self.goal)
            for i,x in enumerate([-.4,-.35,-.30,-.25,-.20]):
                view.observe(self.scan(x,**options),[x,0.,0.],(i+1)*100_000_000)
            self.assertIsNone(view.lock)

    def test_interrupted_door_observations_need_fresh_confirmation(self):
        from as2_agent.inspection.doorway85 import DoorView
        view=DoorView(self.door,self.goal)
        for i,closed in enumerate((False,False,True,False,False)):
            self.assertFalse(view.observe(self.scan(-.2,closed=closed),[-.2,0.,0.],i*100_000_000))
        self.assertFalse(view.observe(self.scan(-.2),[-.2,0.,0.],400_000_000))
        self.assertTrue(view.observe(self.scan(-.2),[-.2,0.,0.],500_000_000))

    def test_report_rechecks_measured_door_not_old_wall_or_unbounded_offset(self):
        from as2_agent.inspection.lab85 import station_arrival
        lock=dict(along_m=-.4,depth_m=.25,width_m=.8,frames=3)
        info=dict(station="MEETING-C",outcome="OBSERVED",samples=3,door85=lock,
                  station_entry_m=.1)
        frames=[dict(station="MEETING-C",pose=[.1,0.,np.pi/2],sensor_time=i,
                     captured_at="today",jpeg=b"jpg",image=np.zeros((48,64,3),np.uint8))
                for i in (1,2,3)]
        def check():
            return station_arrival(frames,info,self.goal,"MEETING-C",door=self.door)
        self.assertIsNotNone(check())
        lock["along_m"]=-.9
        self.assertIsNone(check())
        lock["along_m"]=-.4
        frames[-1]["pose"]=self.goal
        self.assertIsNone(check())


class FaceStation(_VisitFixture, unittest.TestCase):
    # Clear when stationary, but a left turn swings the nose into this cell.
    corner = [.40,.25]

    def test_return_run_in_precedes_radius_and_keeps_real_goal(self):
        # c838df approached the arrow almost head on. A centre-only route
        # left 136 degrees to turn after the first entry.
        self.m.label="HOME"
        goal=np.array([2.1,0.,np.pi])
        self.point_mode(goal)
        route=StationRoute([[0.,0.],goal[:2]],np.full((151,151),1.),np.array([-75,-75]))
        self.m.planner.side_effect=lambda *_:route
        h,step=self.point_actuator()
        stages=[]
        first=None
        for _ in range(450):
            step()
            d=h.row["seek57"]
            if "run_in85" in d:
                stages.append(d["run_in85"]["via"])
                np.testing.assert_allclose(self.m.point_visit.destination,goal[:2])
                np.testing.assert_allclose(self.m.point_visit.remaining[-1],
                    (goal[:2]-self.m.last_pose[:2])@rot(self.m.last_pose[2]),atol=.001)
            if self.m.entry_m is not None and first is None:
                first=abs(d["heading85"])
            if self.m.outcome:break
        self.assertTrue(stages)
        np.testing.assert_allclose(stages,np.tile(stages[0],(len(stages),1)))
        self.assertGreater(stages[0][0],goal[0])
        self.assertEqual(self.m.outcome,"RETURNED")
        self.assertLess(first,np.pi/2)

    def test_equipment_run_in_yields_to_new_lidar_hit(self):
        self.m.label="ROBOT-C"
        self.point_mode([2.,0.,np.pi])
        route=StationRoute([[0.,0.],[2.,0.]],np.full((151,151),1.),np.array([-75,-75]))
        self.m.planner.side_effect=lambda *_:route
        h,step=self.point_actuator()
        for _ in range(15):step()
        self.assertIn("run_in85",h.row["seek57"])
        via=h.row["seek57"]["run_in85"]["via"]
        step(np.asarray(via)*.78)
        self.assertNotIn("run_in85",h.row["seek57"])
        self.assertIsNone(self.m.entry_m)

    def test_run_in_never_cuts_unknown_floor_or_overrides_direct_aligned_visit(self):
        from as2_agent.inspection.rolling85 import StationApproach
        origin=np.zeros(2)
        goal=np.array([2.,0.])
        room=np.full((151,151),1.)
        route=StationRoute([origin,goal],room,np.array([-75,-75]))
        guide=StationApproach()
        self.assertIsNone(guide.guide(route,origin,goal,0.,room))
        room[122:,:]=0.  # Direct to the centre is legal, behind the centre is unknown.
        self.assertTrue(route.clear_chord(origin,goal))
        self.assertIsNone(guide.guide(route,origin,goal,np.pi,room))
        room[122:,:]=1.
        via=guide.guide(route,origin,goal,np.pi,room)
        self.assertIsNotNone(via)
        self.assertIsNone(guide.guide(route,via,goal,np.pi,room))
        self.assertIsNone(guide.guide(route,origin,goal,np.pi,room))

    def test_turns_to_visible_meeting_door_before_old_stop(self):
        from as2_agent.inspection.doorway85 import DoorView
        self.m.label="MEETING-C"
        fix=self.point_mode(DoorObservation.goal)
        fix.clear_pose=lambda p:True
        view=self.m.door_view=DoorView(DoorObservation.door,DoorObservation.goal)
        view.candidate=lambda s,p:np.array([-.4,.25,.8])
        h,step=self.point_actuator()
        for _ in range(150):
            step()
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertLess(h.xy[0],.15)
        self.assertAlmostEqual(h.yaw,view.heading(h.xy),delta=.061)
        self.assertAlmostEqual(self.m.result()["door85"]["along_m"],-.4)
        np.testing.assert_allclose(self.m.point_visit.destination,[.1,0.],atol=.001)

    def test_checked_turn_escape_can_leave_photo_radius_and_replan(self):
        self.m.label="MEETING-C"
        self.point_mode([.29,0.,1.3])
        self.m.turn_recovery.fixed=np.empty((0,2))
        h,step=self.point_actuator()
        h.guard.side63=False
        for _ in range(60):
            step(self.corner)
            if self.m.planner.called:
                break
        self.assertAlmostEqual(h.xy[0],-.20,delta=.015)
        self.assertTrue(self.m.planner.called)
        self.assertAlmostEqual(self.m.planner.call_args.args[0][0],h.xy[0],delta=.015)
        self.assertFalse(self.m.samples)

    def test_shorter_reverse_reaches_a_clear_pivot_between_two_corners(self):
        self.m.label="MEETING-C"
        self.point_mode([.15,0.,1.3])
        self.m.turn_recovery.fixed=np.array([[-.50,-.30]])
        h,step=self.point_actuator()
        h.guard.side63=False
        lengths=[]
        for _ in range(165):
            step([.35,.25])
            if h.guard.last[0]<0:
                self.assertAlmostEqual(h.guard.reverse_limit_m,.10)
            status=h.row["seek57"].get("turn_recovery85",{})
            if "distance_m" in status:
                lengths.append(status["distance_m"])
            if self.m.outcome:
                break
        self.assertEqual(len(lengths),1)
        self.assertAlmostEqual(lengths[0],.10)
        self.assertAlmostEqual(h.xy[0],-.10,delta=.012)
        self.assertEqual(self.m.outcome,"OBSERVED")

    def test_first_step_does_not_need_to_free_the_whole_turn(self):
        self.m.label="MEETING-C"
        self.point_mode([0.,0.,1.3])
        self.m.turn_recovery.fixed=np.array([[.20,.25]])
        h,step=self.point_actuator()
        h.guard.side63=False
        legs=set()
        for _ in range(170):
            p=step([.20,.25])
            if h.guard.last[0]<0:
                legs.add(p["proof57"]["leg_seq"])
            if self.m.outcome:
                break
        self.assertEqual(len(legs),2)
        self.assertEqual(self.m.outcome,"OBSERVED")

    def test_adaptive_retreat_reaches_original_short_endpoint_before_replan(self):
        for rear,goal in ((.57,.05),(.62,.10),(.67,.15),(.6923,.15),(.72,.20),(.78,.20)):
            with self.subTest(rear=rear):
                self._check_retreat_endpoint(rear,goal)

    def _check_retreat_endpoint(self,rear,goal):
        self.m.label="MEETING-C"
        self.point_mode([0.,0.,1.3])
        self.m.turn_recovery.fixed=np.array([[.20,.25],[-rear,.269]])
        h,step=self.point_actuator()
        h.guard.side63=False
        legs=set()
        for _ in range(50):
            p=step([.20,.25])
            if p.get("valid") and p["action57"]=="BACKUP":
                proof=p["proof57"]
                legs.add(proof["leg_seq"])
                self.assertAlmostEqual(proof["trail58"]["required_m"],goal+.02)
                self.assertLessEqual(proof["remaining"],goal)
                self.assertLessEqual(p["reach"],goal+.0200001)
            if self.m.phase=="STATION_REPLAN":
                break
        self.assertEqual(len(legs),1)
        self.assertAlmostEqual(h.xy[0],-goal,delta=.012)
        self.assertEqual(self.m.phase,"STATION_REPLAN")
        self.assertIsNone(self.m.turn_recovery.retreat)

    def test_second_step_requires_another_rear_check(self):
        self.m.label="MEETING-C"
        self.point_mode([0.,0.,1.3])
        self.m.turn_recovery.fixed=np.array([[.20,.25]])
        h,step=self.point_actuator()
        h.guard.side63=False
        for _ in range(50):
            step([.20,.25])
            if self.m.phase=="STATION_REPLAN":
                break
        self.assertAlmostEqual(h.xy[0],-.20,delta=.012)
        # The centre is now 20 cm back. Even 5 cm must be vetoed at 55 cm.
        self.m.turn_recovery.fixed=np.array([[.20,.25],[-.75,0.]])
        for _ in range(15):
            self.assertFalse(step([.20,.25])["valid"])
        self.assertEqual(h.row["seek57"]["turn_recovery85"]["checks"]["BACKUP"],"MAP_OCCUPIED")
        # At 65 cm only a 10 cm step can be issued, with a new segment proof.
        self.m.turn_recovery.fixed=np.array([[.20,.25],[-.85,0.]])
        p=step([.20,.25])
        self.assertTrue(p["valid"])
        self.assertEqual(p["proof57"]["remaining"],.10)
        self.assertEqual(p["proof57"]["leg_seq"],h.row["seq"])

    def test_no_future_pivot_needed_to_escape_a_front_obstruction(self):
        from as2_agent.inspection.semantic85 import project_fixed
        from as2_agent.inspection.turn_recovery85 import TurnRecovery
        self.m.label="MEETING-C"
        self.point_mode([.15,0.,1.3])
        # The flanking wall extends beyond two retreat lengths. It catches
        # the nose on a left turn but leaves the straight rear strip clear.
        wall=np.array([[i*.05,.30] for i in range(-10,6)])
        self.m.turn_recovery.fixed=wall
        v=project_fixed(scene([]),np.zeros(3),wall)
        for cm in range(0,41):
            self.assertEqual(TurnRecovery.preview(v,"BACKUP",cm/100,1.3,np.zeros(3),
                             np.array([.15,0.]),.4,allow_exit=True),"TURN_STILL_BLOCKED")
        h,step=self.point_actuator()
        h.guard.side63=False
        for _ in range(45):
            step([.20,.30])
            if self.m.phase=="STATION_REPLAN":
                break
        self.assertAlmostEqual(h.xy[0],-.20,delta=.012)
        self.assertEqual(self.m.phase,"STATION_REPLAN")
        self.assertFalse(self.m.samples)

    def test_reverse_strip_uses_native_atlas_centres(self):
        self.point_mode([.15,0.,1.3])
        self.m.turn_recovery.fixed=np.array([[-.754,-.258],[-.731,-.302]])
        h,step=self.point_actuator()
        h.guard.side63=False
        for _ in range(30):
            step(self.corner)
            if h.guard.last[0]<0:
                break
        self.assertLess(h.guard.last[0],0.,h.row["seek57"])

    def test_transient_brake_does_not_spend_the_retreat(self):
        self.m.label="MEETING-C"
        self.point_mode([.15,0.,1.3])
        self.m.turn_recovery.fixed=np.empty((0,2))
        h,step=self.point_actuator()
        h.guard.side63=False
        corner=[.35,.25]  # The turn is still obstructed after the first few cm.
        for _ in range(25):
            step(corner)
            if h.xy[0]<-.02:
                break
        self.assertLess(h.xy[0],-.02)
        def brake(row,world):
            h.recovery_scan(row,world)
            world.twist=row["path"]["twist"]=[0.,0.,.8]
        self.assertFalse(step(corner,configure=brake)["valid"])
        self.assertEqual(h.row["seek57"]["turn_recovery85"]["mode"],"BACKUP_BRAKE")
        self.assertFalse(any(h.guard.last))
        for _ in range(45):
            step(corner)
            if self.m.phase=="STATION_REPLAN":
                break
        self.assertAlmostEqual(h.xy[0],-.2,delta=.015)

    def test_braked_retreat_is_not_resumed_after_a_station_face_turn(self):
        self.m.label="MEETING-C"
        self.point_mode([.15,0.,1.3])
        self.m.turn_recovery.fixed=np.empty((0,2))
        h,step=self.point_actuator()
        h.guard.side63=False
        corner=[.35,.25]
        for _ in range(25):
            step(corner)
            if h.xy[0]<-.02:
                break
        def brake(row,world):
            h.recovery_scan(row,world)
            world.twist=row["path"]["twist"]=[0.,0.,.8]
        step(corner,configure=brake)
        self.assertIsNotNone(self.m.turn_recovery.retreat)
        stopped=h.row["seek57"]["turn_recovery85"]
        self.assertEqual(stopped["brake63"]["cause"],"YAW")
        self.assertLess(stopped["origin_seq"],h.row["seq"])
        # A rejected turn is still a pause in the original reverse leg.
        with patch("as2_agent.inspection.station85.mission_clear",return_value=False):
            for _ in range(4):
                step()
        self.assertEqual(h.yaw,0.)
        self.assertIsNotNone(self.m.turn_recovery.retreat)
        for _ in range(20):
            step()
            if h.yaw>.14:
                break
        self.assertGreater(h.yaw,.1)
        self.assertIsNone(self.m.turn_recovery.retreat)
        for _ in range(20):
            step(corner)
            checks=h.row["seek57"].get("turn_recovery85",{}).get("checks",{})
            self.assertNotEqual(checks.get("BACKUP"),"BACKUP_DEVIATION")
            if h.guard.last[0]<0:
                break
        self.assertLess(h.guard.last[0],0.)
        self.assertGreater(h.row["seek57"]["turn_recovery85"]["origin_seq"],stopped["origin_seq"])

    def test_recheck_interrupted_retreat_only_to_original_endpoint(self):
        self.point_mode([.15,0.,1.3])
        h,step=self.point_actuator()
        h.guard.side63=False
        corner=[.35,.25]
        for _ in range(35):
            step(corner)
            if h.xy[0]<-.02:
                break
        self.assertLess(h.xy[0],-.02)
        # A new atlas obstacle must stop the current leg. Its later absence
        # requires a fresh check, including distance moved while stopping.
        # Leave less than the shortest stopping strip after the initial travel.
        self.m.turn_recovery.fixed=np.array([[-.58,-.12]])
        for _ in range(7):
            self.assertFalse(step(corner)["valid"])
            self.assertFalse(any(h.guard.last))
        self.m.turn_recovery.fixed=None
        for _ in range(140):
            step(corner)
            if h.guard.last[0]<0:
                self.assertLess(h.guard.reverse_limit_m,.18)
            if self.m.outcome:
                break
        self.assertAlmostEqual(h.xy[0],-.20,delta=.015)
        self.assertEqual(self.m.outcome,'OBSERVED')

    def test_step_right_then_turn_at_the_observation_point(self):
        self.m.label='MEETING-C'
        self.point_mode([0.,0.,1.3])
        h,step=self.point_actuator()
        commands=[]
        for _ in range(150):
            step([.40,.30])
            commands.append(tuple(h.guard.last))
            if self.m.outcome:
                break
        self.assertTrue(any(cmd[1]<0 for cmd in commands), self.m.phase)
        self.assertAlmostEqual(h.xy[1],-.08,delta=.012)
        self.assertTrue(all(cmd[0]==0 for cmd in commands))
        self.assertTrue(any(cmd[2]>0 for cmd in commands))
        self.assertEqual(self.m.outcome,'OBSERVED')
        self.assertEqual(len(self.m.samples),3)
        np.testing.assert_allclose(self.m.point_visit.destination,[0.,0.])

    def test_turn_rechecks_live_geometry_after_a_step(self):
        self.m.label='ROBOT-C'
        self.point_mode([0.,0.,1.3])
        h,step=self.point_actuator()
        legs=[]
        for _ in range(185):
            p=step(self.corner)
            if any(h.guard.last[:2]):
                leg=(p['action57'],p['proof57']['leg_seq'])
                if not legs or leg!=legs[-1]:
                    legs.append(leg)
            if self.m.outcome:
                break
        self.assertEqual([k for k,_ in legs],['SIDESTEP','BACKUP'])
        self.assertEqual(self.m.outcome,'OBSERVED')

    def drift_from_home(self,goal=(-.29,.015,.40),offset=(.12,0.),*,label="HOME"):
        self.m.label=label
        self.point_mode(goal)
        self.m.turn_recovery.fixed=np.empty((0,2))
        h,feed=self.point_actuator()
        def scan(row,world):
            h.recovery_scan(row,world)
            row["map17"].update(occ=[],weak=[],drops=[])
        def step():
            return feed(configure=scan)
        for _ in range(22):
            step()
            if self.m.phase=="STATION_FACE":
                break
        self.assertLessEqual(self.m.entry_m,.30)
        # Feed measured drift in small increments while the base turns.
        for _ in range(10):
            h.xy+=np.asarray(offset)/10
            step()
        self.assertEqual(self.m.phase,"STATION_DRIFT")
        return h,step

    def test_home_overshoot_uses_checked_reverse_without_turning_back(self):
        h,step=self.drift_from_home()
        legs=set()
        for _ in range(70):
            p=step()
            if h.guard.last[0]<0:
                proof=p["proof57"]
                self.assertTrue(proof["trail58"])
                self.assertLessEqual(proof["remaining"],.15)
                legs.add(proof["leg_seq"])
            self.assertLessEqual(h.yaw,.45)
            if self.m.outcome:break
        self.assertEqual(len(legs),1)
        self.assertEqual(self.m.outcome,"RETURNED")
        self.assertAlmostEqual(self.m.entry_m,np.hypot(.29,.015))
        self.assertLessEqual(np.linalg.norm(h.xy-[-.29,.015]),.4)
        self.m.planner.assert_not_called()

    def test_second_drift_after_progress_can_start_a_fresh_verified_leg(self):
        h,step=self.drift_from_home((-.29,.015,.83))
        h.guard.side63=False
        turns=0
        legs=set()
        for _ in range(190):
            p=step()
            if h.guard.last[0]<0:
                self.assertTrue(p["proof57"]["trail58"])
                legs.add(p["proof57"]["leg_seq"])
            if len(legs)==1 and h.guard.last[2] and turns<19:
                turns+=1
                if turns>9:
                    h.xy+=rot(h.yaw)[:,0]*.0135
            if self.m.outcome:break
        self.assertEqual(len(legs),2)
        self.assertEqual(self.m.outcome,"RETURNED")
        self.m.planner.assert_not_called()

    def test_recheck_requires_reentry_and_heading_progress_and_remains_bounded(self):
        from as2_agent.inspection.turn_recovery85 import TurnRecovery,MAX_RECENTER_REPEATS
        recovery=TurnRecovery(None)
        start=np.zeros(3)
        dock=np.array([-.42,0.])
        for i in range(MAX_RECENTER_REPEATS+1):
            recovery.used.update(("BACKUP","SIDESTEP"))
            recovery.correction=("BACKUP",start,dock,.71)
            recovery.recheck_adjustment(np.array([0.,0.,.25]),.46,{})
            self.assertIn("BACKUP",recovery.used)
            recovery.note_reentry(np.array([-.10,0.,0.]))
            for yaw,angle in ((.01,.46),(.25,.70),(-.25,.46)):
                recovery.recheck_adjustment(np.array([0.,0.,yaw]),angle,{})
                self.assertIn("BACKUP",recovery.used)
            recovery.recheck_adjustment(np.array([0.,0.,.25]),.46,{})
            self.assertIn("SIDESTEP",recovery.used)
            self.assertEqual("BACKUP" in recovery.used,i==MAX_RECENTER_REPEATS)

    def test_close_heading_with_no_verified_reverse_does_not_pivot_away(self):
        h,step=self.drift_from_home()
        h.guard.reverse57=h.guard.side63=False
        for _ in range(14):
            step()
            self.assertFalse(any(h.guard.last))
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"HOME_ADJUST_BLOCKED")
        self.m.planner.assert_not_called()

    def test_equipment_recenter_keeps_photo_and_sweep_requirements(self):
        h,step=self.drift_from_home((-.29,.015,.62),label="EXT-A-C")
        backed=False
        for _ in range(120):
            p=step()
            if h.guard.last[0]<0:
                self.assertTrue(p["proof57"]["trail58"])
                backed=True
            if self.m.outcome:break
        self.assertTrue(backed)
        self.assertEqual(self.m.outcome,"OBSERVED")
        self.assertEqual(len(self.m.samples),3)
        self.m.planner.assert_not_called()

    def test_home_overshoot_selects_verified_side_when_goal_is_lateral(self):
        h,step=self.drift_from_home((0.,-.29,.40),(0.,.125))
        moves=[]
        for _ in range(65):
            step()
            if any(h.guard.last[:2]):
                moves.append(tuple(h.guard.last[:2]))
            if self.m.outcome:break
        self.assertTrue(moves)
        self.assertTrue(all(x==0 and y<0 for x,y in moves))
        self.assertEqual(self.m.outcome,"RETURNED")
        self.m.planner.assert_not_called()

    def test_home_adjustment_must_not_back_over_atlas_obstacle(self):
        h,step=self.drift_from_home()
        self.m.turn_recovery.fixed=np.array([[-.42,0.]])
        veto=[]
        for _ in range(18):
            step()
            checks=h.row["seek57"].get("turn_recovery85",{}).get("checks",{})
            if "BACKUP" in checks:veto.append(checks["BACKUP"])
            self.assertGreaterEqual(h.guard.last[0],0.)
            self.assertNotEqual(self.m.outcome,"RETURNED")
        self.assertTrue(veto)
        self.assertNotIn("CLEAR",veto)

    def test_home_hold_odometry_keeps_goal_and_checks_local_trail(self):
        h,step=self.drift_from_home()
        point=self.m.point_visit
        point.registration.ambiguous=True
        goal=point.destination.copy()
        reverse=[]
        for _ in range(65):
            packet=step()
            if h.guard.last[0]<0:
                proof=packet["proof57"]["trail58"]
                reverse.append(proof["source"])
                self.assertNotEqual(proof.get("floor_source85"),"ATLAS_RECENT")
            np.testing.assert_array_equal(goal,point.destination)
            if self.m.outcome:break
        self.assertTrue(reverse)
        self.assertEqual(self.m.outcome,"RETURNED")
        self.m.planner.assert_not_called()

    def test_home_no_second_u_turn_after_failed_reapproach(self):
        h,step=self.drift_from_home()
        self.m.home_retried=True
        h.guard.reverse57=False
        for _ in range(12):
            step()
            self.assertFalse(any(h.guard.last))
            if self.m.outcome:break
        self.assertEqual(self.m.outcome,"HOME_ADJUST_BLOCKED")
        self.m.planner.assert_not_called()

    def test_missing_side_evidence_uses_one_checked_reverse_then_faces_home(self):
        self.m.label='HOME'
        self.point_mode([.15,0.,1.3])
        h,step=self.point_actuator()
        h.guard.side63=False
        legs=set()
        for _ in range(146):
            p=step(self.corner)
            if h.guard.last[0]<0:
                legs.add(p['proof57']['leg_seq'])
            if self.m.outcome:
                break
        self.assertEqual(len(legs),1,self.m.phase)
        self.assertAlmostEqual(h.xy[0],-.10,delta=.012)
        self.assertEqual(self.m.outcome,'RETURNED')
        self.assertFalse(self.m.samples)

    def test_home_short_reverse_then_turn_instead_of_leaving_return_zone(self):
        # The saved goal is 23 cm away. A 20 cm retreat would put it 42.5 cm away.
        self.m.label="HOME"
        self.point_mode([.217,-.079,-.736])
        self.m.turn_recovery.fixed=np.empty((0,2))
        h,step=self.point_actuator()
        h.guard.side63=False
        legs=set()
        turned=False
        for _ in range(130):
            packet=step([.45,0.])
            if h.guard.last[0]<0:
                proof=packet["proof57"]
                legs.add(proof["leg_seq"])
                self.assertLessEqual(proof["remaining"],.10)
                self.assertAlmostEqual(h.guard.reverse_limit_m,.10)
                self.assertLessEqual(packet["reach"],.12)
                self.assertLessEqual(packet["reach"],proof["trail58"]["required_m"])
                self.assertFalse(turned)
            if h.guard.last[2]<0:
                turned=True
                self.assertAlmostEqual(h.xy[0],-.10,delta=.012)
            self.assertLessEqual(np.linalg.norm(h.xy-[.217,-.079]),.40)
            if self.m.outcome:
                break
        self.assertEqual(len(legs),1)
        self.assertTrue(turned)
        self.assertEqual(self.m.outcome,"RETURNED")
        self.assertFalse(self.m.planner.called)

    def test_home_needs_longer_retreat_if_short_pivot_still_hits_map(self):
        self.m.label="HOME"
        self.point_mode([.19,0.,1.3])
        self.m.turn_recovery.fixed=np.array([[.35,.25]])
        h,step=self.point_actuator()
        h.guard.side63=False
        selected=[]
        for _ in range(145):
            step([.35,.25])
            status=h.row["seek57"].get("turn_recovery85",{})
            if "distance_m" in status:
                selected.append(status["distance_m"])
            if self.m.outcome:
                break
        self.assertEqual(selected,[.15])
        self.assertAlmostEqual(h.xy[0],-.15,delta=.012)
        self.assertEqual(self.m.outcome,"RETURNED")

    def test_home_short_retreat_keeps_rear_veto(self):
        self.m.label="HOME"
        self.point_mode([.217,-.079,-.736])
        self.m.turn_recovery.fixed=np.array([[-.56,0.]])
        h,step=self.point_actuator()
        h.guard.side63=False
        for _ in range(18):
            self.assertFalse(step([.45,0.])["valid"])
        self.assertEqual(h.row["seek57"]["turn_recovery85"]["checks"]["BACKUP"],"MAP_OCCUPIED")
        self.assertIsNone(self.m.turn_recovery.retreat)
        self.assertFalse(any(h.guard.last))

    def test_home_short_retreat_brake_keeps_original_limit(self):
        self.m.label="HOME"
        self.point_mode([.217,-.079,-.736])
        self.m.turn_recovery.fixed=np.empty((0,2))
        h,step=self.point_actuator()
        h.guard.side63=False
        for _ in range(30):
            step([.45,0.])
            if h.xy[0]<-.015:
                break
        self.assertLess(h.xy[0],-.015)
        origin=self.m.turn_recovery.retreat[2]
        def brake(row,world):
            h.recovery_scan(row,world)
            world.twist=row["path"]["twist"]=[0.,0.,.8]
        self.assertFalse(step([.45,0.],configure=brake)["valid"])
        self.assertFalse(any(h.guard.last))
        self.assertEqual(self.m.turn_recovery.retreat[2],origin)
        for _ in range(110):
            step([.45,0.])
            self.assertGreaterEqual(h.xy[0],-.105)
            if self.m.outcome:
                break
        self.assertEqual(self.m.outcome,"RETURNED")

    def test_home_tight_fit_stays_inside_radius_including_braking(self):
        from as2_agent.inspection.turn_recovery85 import TurnRecovery
        live=scene([])
        live.hits=np.array([[.45,0.]])
        # 7.5 cm would fit at rest but its braking reserve would leave the zone.
        status={}
        length=TurnRecovery.home_retreat(live,-.74,np.zeros(3),np.array([.32,0.]),.4,status)
        self.assertEqual(length,.05)
        rows=status["reverse_candidates"]
        self.assertEqual(rows[0]["result"],"TIGHT")
        self.assertTrue(all(c["result"]=="OUTSIDE_STATION" for c in rows[1:]))

    def test_home_never_backs_out_of_zone_if_no_clear_turn_inside(self):
        self.m.label="HOME"
        self.point_mode([.29,0.,1.3])
        self.m.turn_recovery.fixed=np.array([[.25,.25]])
        h,step=self.point_actuator()
        h.guard.side63=False
        for _ in range(16):
            self.assertFalse(step([.25,.25])["valid"])
        self.assertIsNone(self.m.turn_recovery.retreat)
        self.assertFalse(any(h.guard.last))

    def test_no_recovery_through_atlas_or_unverified_side(self):
        self.point_mode([.15,0.,1.3])
        self.m.turn_recovery.fixed=np.array([[-.55,-.20]])
        h,step=self.point_actuator()
        def unseen(row, world):
            h.recovery_scan(row,world)
            row['strips57']['right']['raw_ok58']=False
        for _ in range(24):
            self.assertFalse(step(self.corner,configure=unseen)['valid'])
        checks=h.row['seek57']['turn_recovery85']['checks']
        self.assertEqual(checks['BACKUP'],'MAP_OCCUPIED')
        self.assertEqual(checks['RIGHT'],'SIDE_SCAN')
        self.assertIsNone(self.m.outcome)
        self.assertEqual(self.m.phase,'TURN_BLOCKED')
        self.assertFalse(any(h.guard.last))
        # The missing right scan must not authorize a sidestep. Once a short
        # reverse fits, the controller can choose that verified action alone.
        self.m.turn_recovery.fixed=np.array([[-.58,-.20]])
        p=step(self.corner,configure=unseen)
        self.assertEqual(p["action57"],"BACKUP")
        self.assertEqual(p["proof57"]["remaining"],.05)

    def test_escape_never_chases_a_point_outside_the_station(self):
        self.point_mode([.29,0.,1.3])
        h,step=self.point_actuator()
        h.guard.side63=False
        for _ in range(22):
            self.assertFalse(step(self.corner)['valid'])
        self.assertEqual(h.row['seek57']['turn_recovery85']['checks']['BACKUP'],'OUTSIDE_STATION')
        self.assertFalse(any(h.guard.last))

    def test_free_rear_strip_is_not_a_reason_to_reverse_if_turn_stays_blocked(self):
        self.point_mode([.15,0.,1.3])
        h,step=self.point_actuator()
        h.guard.side63=False
        for _ in range(20):
            self.assertFalse(step([.05,.30])['valid'])
        self.assertEqual(h.row['seek57']['turn_recovery85']['checks']['BACKUP'],'TURN_STILL_BLOCKED')
        self.assertIsNone(self.m.route80.local.back)

    def test_turn_failure_shows_independent_reasons_for_side_and_rear(self):
        from as2_agent.navigation.field56 import cue
        row=dict(follow6=dict(why='TURN_BLOCKED'),mission78=dict(kind='station',target='MEETING-C'),
                 seek57=dict(phase='TURN_BLOCKED',turn_recovery85=dict(checks=dict(
                     LEFT='SIDE_SCAN',RIGHT='SIDE_SCAN',BACKUP='MAP_OCCUPIED'))))
        _,msg=cue(row,{})
        self.assertIn('侧方',msg)
        self.assertIn('后方',msg)
        self.assertIn('占用',msg)

    def test_new_obstacle_interrupts_step_even_after_validation(self):
        self.point_mode([.15,0.,1.3])
        h,step=self.point_actuator()
        h.guard.reverse57=False
        for _ in range(30):
            step(self.corner)
            if h.guard.last[1]:
                break
        self.assertLess(h.guard.last[1],0.)
        def occupied(row,world):
            h.recovery_scan(row,world)
            row['strips57']['right']['raw_ok58']=False
        self.assertFalse(step(self.corner,configure=occupied)['valid'])
        self.assertFalse(any(h.guard.last))
        self.assertIsNone(self.m.route80.side.anchor)

    def test_post_step_turn_uses_actual_pose_on_both_maps(self):
        self.point_mode([.15,0.,1.3])
        h,step=self.point_actuator()
        h.guard.reverse57=False
        for _ in range(42):
            step([.40,.30])
            if self.m.phase=='STATION_REPLAN':
                break
        self.assertEqual(self.m.phase,'STATION_REPLAN')
        # The predicted turn was free, but a projected obstacle now conflicts.
        self.m.turn_recovery.fixed=np.array([[.40,.17]])
        for _ in range(10):
            self.assertFalse(step([.40,.30])['valid'])
        self.assertEqual(self.m.phase,'TURN_BLOCKED')
        self.assertIsNone(self.m.outcome)

    def test_side_scan_reports_height_outliers_separately_from_missing_data(self):
        from as2_agent.navigation.recovery57 import observe
        from types import SimpleNamespace
        raw=np.array([[0.,.30,-.40],[0.,.31,-.32],[.1,.31,np.nan]])
        world=SimpleNamespace(diag=dict(scan_ns=234,plane=[0.,0.,-.40]))
        strips=observe(world,raw,defer_rear=True,defer_front=True,sides=True)
        self.assertFalse(strips['left']['raw_ok58'])
        self.assertEqual(strips['left']['height_outliers'],1)
        self.assertEqual(strips['left']['invalid_points'],1)
        self.assertAlmostEqual(strips['left']['max_abs_height_m'],.08)
        self.assertEqual(strips['right']['points'],0)
        self.assertFalse(strips['right']['raw_ok58'])
        self.assertIsNone(strips['right']['max_abs_height_m'])


class SideHeight(unittest.TestCase):
    @staticmethod
    def scan(points, plane=(0.,0.,0.)):
        from as2_agent.navigation.recovery57 import observe
        from types import SimpleNamespace
        world=SimpleNamespace(diag=dict(scan_ns=234,plane=plane))
        return observe(world,np.array(points,float),defer_rear=True,defer_front=True,sides=True)

    def test_signed_boundaries_with_independent_ground(self):
        for key,sign in (("left",1),("right",-1)):
            for h,ok in ((-.091,False),(-.09,True),(-.08,True),(.08,True),
                         (.199,True),(.20,False),(.95,False),(.951,True),
                         (3.12,True),(np.nan,False),(np.inf,False)):
                with self.subTest(key=key,h=h):
                    strip=self.scan([[0.,sign*.25,0.],[.1,sign*.30,h]])[key]
                    self.assertEqual(strip["raw_ok58"],ok)

    def test_plane_relative_ceiling_does_not_create_floor(self):
        plane=(.1,-.03,-.40)
        ground=.1*.2-.03*.30-.40
        for h in (-.08,.15,.951,3.10):
            self.assertFalse(self.scan([[.2,.30,ground+h]],plane)["left"]["raw_ok58"])
        pts=[[.2,.30,ground],[.2,.30,ground+.96],[.2,.30,ground+3.10]]
        info=self.scan(pts,plane)["left"]
        self.assertTrue(info["raw_ok58"])
        self.assertEqual(info["overhead_points"],2)
        self.assertEqual(info["floor_candidates"],1)
        self.assertFalse(self.scan(pts+[[.2,.30,ground+.94]],plane)["left"]["raw_ok58"])

    def test_sweep_includes_brake_reserve_and_cell_edge(self):
        for y,ok in ((.30,False),(.35,False),(.39,True)):
            info=self.scan([[0.,.3,0.],[.15,y,.40]])["left"]
            self.assertEqual(info["raw_ok58"],ok)
            self.assertEqual(info["sweep_hits"],int(not ok))
        sides=self.scan([[0.,.3,0.],[0.,.30,-.12],[.5,0.,2.],[-.5,0.,2.]])
        self.assertEqual(sides["left"]["drop_points"],1)
        for key in ("front","rear","left"):
            self.assertFalse(sides[key]["raw_ok58"])

    def escape_fixture(self):
        from as2_agent.navigation.side63 import SideStep
        from as2_agent.navigation.grid50 import Scene,N,M
        occ=np.zeros((N,N),bool)
        occ[M+9,M]=True
        s=Scene(occ,np.ones_like(occ))
        s.floor63=np.ones((2*MID+1,2*MID+1),bool)
        s.advised_side85=True
        side=SideStep()
        def tick(n, *, veto=False, ack=None, request="LEFT", y=0.):
            s.departure85=request
            s.live_grid62=dict(occ=[[8 if veto else 9,0]],weak=[],drops=[])
            strips={key:dict(sign=k,raw_ok58=True,stamp58=n,points=5)
                    for key,k in (("left",1),("right",-1))}
            r=dict(seq=n,t_s=n*.1,stamp_ns=n,gap_ms=0,side63=True,identity_check="LOST",state="LOST",
                   path=dict(registered=True,scan_ns=n,map47=dict(epoch=1),twist=[0.]*3,evidence19=dict(clusters=[])),
                   mission78=dict(kind="station",confirmed=True,obstacle_source="LIDAR",lidar85=dict(stamp=n)),
                   strips57=strips,side_ack63=ack)
            plan=dict(mode="START_OVERLAP",person=[1.,0.])
            side.consider(r,s,plan,np.array([0.,y,0.]),(7,None,1),0.,approach=True,point_goal=True)
            return plan
        return side,tick

    def test_unacknowledged_starts_do_not_exhaust_the_opposite_direction(self):
        side,tick=self.escape_fixture()
        for n in (1,4,7):
            self.assertEqual(tick(n)["mode"],"PREPARE_SIDE")
            self.assertEqual(tick(n+1)["mode"],"SIDESTEP")
            self.assertEqual(tick(n+2,veto=True)["mode"],"SIDE_REPLAN")
        self.assertEqual(side.trial.attempts,0)
        self.assertEqual(tick(10)["side63"]["checks"]["left"],"NO_START_LIMIT")
        self.assertEqual(tick(11,request="RIGHT")["mode"],"PREPARE_SIDE")

    def test_retry_limits_belong_to_one_direction_and_one_acknowledged_leg(self):
        side,tick=self.escape_fixture()
        for n in (1,5,9):
            self.assertEqual(tick(n)["mode"],"PREPARE_SIDE")
            self.assertEqual(tick(n+1,ack=[8,n])["mode"],"SIDESTEP")
            self.assertEqual(side.trial.attempts,(n-1)//4)
            self.assertEqual(tick(n+2,ack=[7,n])["mode"],"SIDESTEP")
            self.assertEqual(tick(n+3,ack=[7,n],veto=True)["mode"],"SIDE_REPLAN")
            self.assertEqual(side.trial.attempts,(n-1)//4+1)
        self.assertEqual(tick(13)["side63"]["reason"],"RETRY_LIMIT")
        self.assertEqual(tick(14,request="RIGHT",y=.02)["side63"]["reason"],"WRONG_DIRECTION")
        right=tick(15,request="RIGHT")
        self.assertEqual((right["mode"],right["side63"]["sign"]),("PREPARE_SIDE",-1))
        self.assertEqual(tick(16,request="RIGHT",ack=[7,9])["side63"]["attempts"],0)

    def test_sidestep_checks_full_cells_in_the_direction_of_motion(self):
        from as2_agent.navigation.side63 import side_strip
        from as2_agent.navigation.tune63 import SIDE_SPEED
        s=scene([])
        s.floor63=np.ones((2*MID+1,2*MID+1),bool)
        row=dict(strips57=self.scan([[0.,.30,0.],[0.,-.30,0.]]),
                 path=dict(scan_ns=234,map47=dict(epoch=1),evidence19=dict(clusters=[])))
        def checks(x,y,source):
            grid=s.live_grid62=dict(occ=[],weak=[],drops=[])
            row["path"]["evidence19"]["clusters"]=[]
            if source=="clusters":
                row["path"]["evidence19"]["clusters"]=[dict(cells=[[x,y]])]
            else:
                grid[source]=[[x,y]]
            return [side_strip(row,s,side,[0.,side*SIDE_SPEED,0.])[1] for side in (1,-1)]
        for source in ("occ","weak","drops","clusters"):
            veto="SIDE_CLUSTER" if source=="clusters" else "SIDE_OCCUPIED"
            with self.subTest(source=source):
                for sign in (1,-1):
                    self.assertEqual(checks(9*sign,0,source),["CLEAR","CLEAR"])
                    self.assertEqual(checks(8*sign,0,source),[veto,veto])
                # The 5 cm square at y=.35 reaches into the .21+.12 swept band.
                self.assertEqual(checks(8,7,source),[veto,"CLEAR"])
                self.assertEqual(checks(-8,-7,source),["CLEAR",veto])
                self.assertEqual(checks(0,8,source),["CLEAR","CLEAR"])

    def test_overhead_and_low_returns_do_not_override_map_or_missing_ground(self):
        from as2_agent.navigation.side63 import side_strip
        from as2_agent.navigation.tune63 import SIDE_SPEED
        s=scene([])
        s.live_grid62=dict(occ=[],weak=[],drops=[])
        s.floor63=np.zeros((2*MID+1,2*MID+1),bool)
        strips=self.scan([[0.,.30,0.],[.2,.30,3.1],[.1,.30,.16]])
        row=dict(strips57=strips,path=dict(scan_ns=234,map47=dict(epoch=1),
                                           evidence19=dict(clusters=[])))
        def check():
            return side_strip(row,s,1,[0.,SIDE_SPEED,0.])[1]
        self.assertEqual(check(),"SIDE_GROUND")
        s.floor63[MID-8:MID+9,MID+5:MID+8]=True
        self.assertEqual(check(),"CLEAR")
        for key in ("occ","weak","drops"):
            s.live_grid62[key]=[[0,6]]
            self.assertEqual(check(),"SIDE_OCCUPIED")
            s.live_grid62[key]=[]
        row["path"]["evidence19"]["clusters"]=[dict(cells=[[0,6]])]
        self.assertEqual(check(),"SIDE_CLUSTER")


class Space(unittest.TestCase):
    def test_short_waypoint_can_preview_only_a_clear_bend(self):
        for blocked in (False, True):
            view = scene([(1.28,.30,1.5,.30)] + ([(.9,-.8,1.1,.05)] if blocked else []))
            pt = PointVisit()
            odom = np.array([.1,-.1,np.pi/2])
            pt.bind(np.zeros(3),odom,1,1,[2.5,0.,0.])
            pt.rolling = {}
            pt.guide_mode = "LIVE_DETOUR"
            pt.remaining = [[0.,0.],[.23,-.06],[1.35,-.13],[2.5,0.]]
            pt.target = pt.to_odom(np.array(pt.remaining[1]))
            pt.range_m = np.linalg.norm(pt.target-odom[:2])
            pt.preview_bend(view,odom,np.array([.16,0.]))
            if blocked:
                self.assertLess(pt.range_m,.25)
            else:
                self.assertGreater(pt.range_m,1.)
                self.assertGreater(pt.target[0],odom[0])
                self.assertGreater(pt.target[1],odom[1]+1.)
            np.testing.assert_allclose(pt.destination,[.1,2.4])

    def test_no_cost_shortcut_keeps_first_clear_segment_of_live_path(self):
        from as2_agent.inspection.rolling85 import shortcut
        xy = np.array([[0.,0.],[.075,-.02],[.145,-.02],[.215,-.02]])
        room = np.full((41,41),.30)
        cost = np.full_like(room,5.)
        cost[11,19:22] = 7.
        cost[13,19:22] = 8.
        # Interior cells off the grid centre line make the chord costlier.
        cost[12,20] = 12.
        self.assertEqual(shortcut(xy,room,cost,np.array([-10,-20]),2.7),2)
        room[12,20] = .15
        self.assertIsNone(shortcut(xy,room,cost,np.array([-10,-20]),2.7))

    def test_only_new_confirmed_returns_can_renew_a_blocked_approach(self):
        from path6 import N
        start = np.zeros(3)
        goal = [3.,0.,0.]
        path = StationRoute([[0.,0.],goal[:2]],np.ones((141,121)),np.array([-50,-60]))
        visit = PointVisit()
        visit.bind(start,start,1,1,goal)
        seen = scene([])
        seen.occupied63 = np.zeros((N,N),bool)
        seen.occupied63[MID+18,MID-18:MID+3] = True
        visit.remember_retreat(path,start,scene=seen,now=1.)
        # Same wall seen from 10 cm farther away.
        seen.occupied63 = np.roll(seen.occupied63,2,axis=0)
        back=np.array([-.1,0.,0.])
        visit.guide(path,back,back,scene=seen,now=14.)
        visit.guide(path,start,start,scene=scene([]),now=19.)
        self.assertGreater(visit.target[1],.3)
        seen.occupied63 = np.roll(seen.occupied63,30,axis=1)
        visit.guide(path,start,start,scene=seen,now=24.)
        visit.guide(path,start,start,scene=scene([]),now=31.)
        np.testing.assert_allclose(visit.target,[2.7,0.])

    def test_first_scan_of_retreat_is_retained_when_the_wall_leaves_view(self):
        from path6 import N
        visit=PointVisit()
        visit.bind(np.zeros(3),np.zeros(3),1,1,[3.,0.,0.])
        view=scene([])
        view.occupied63=np.zeros((N,N),bool)
        view.occupied63[MID+16,MID]=True
        visit.begin_retreat(view,np.zeros(3),67)
        view.occupied63[:]=False
        visit.remember_retreat(None,[-.2,0.,0.],scene=view,now=2.,leg=67)
        np.testing.assert_allclose(visit.avoided,[[.8,0.]])
        visit.bind(np.zeros(3),np.zeros(3),2,2,[3.,0.,0.])
        self.assertFalse(len(visit.avoided))

    def test_shortcut_does_not_shave_a_corner_for_a_few_centimetres(self):
        from as2_agent.inspection.rolling85 import shortcut
        # A shallow bend around the corner costs only 2 cm more.
        path = np.array([[0.,0.],[.5,.1],[1.,0.]])
        room = np.ones((41,41))
        room[20,20] = .30
        pick = shortcut(path,room,np.ones_like(room),np.array([-10,-20]),2.7)
        self.assertEqual(pick,1)

    def test_door_link_checks_its_whole_width_with_observed_jambs(self):
        from as2_agent.inspection.rolling85 import GoalGrid
        # The atlas has one already swept, axial door link. Floor on
        # either side is disconnected in the ordinary clearance grid.
        dist = np.ones((101,101))
        dist[50,:] = .25
        line = [(i,50) for i in range(35,66)]
        graph = GoalGrid(dist,np.array([-30,-50]),{
            line[0]:{line[-1]:line}, line[-1]:{line[0]:line[::-1]}})
        view = scene(door(.5))
        self.assertIsNotNone(graph.solve(np.zeros(3),np.array([2.,0.]),view))
        view.occ[M+20,M+4] = True
        self.assertIsNone(graph.solve(np.zeros(3),np.array([2.,0.]),view))

    def test_link_uses_each_obstacle_grids_actual_orientation(self):
        from as2_agent.inspection.rolling85 import GoalGrid
        line = np.array([[0,0],[30,0]])
        graph = GoalGrid(np.ones((42,42)),np.zeros(2,int),{})
        hits = np.array([[.75,.22]])
        # A 5 cm square clears the side by 5 mm until rotated 45 degrees.
        self.assertTrue(graph.clear_link(line,[(hits,0.)]))
        self.assertFalse(graph.clear_link(line,[(hits,np.pi/4)]))
        self.assertFalse(graph.clear_link(line,[(hits,0.),(hits,np.pi/4)]))
        self.assertFalse(graph.clear_link(line,[(np.array([[1.92,0.]]),0.)]))
        self.assertTrue(graph.clear_link(line,[(np.array([[1.93,0.]]),0.)]))

    def test_failed_passage_outlives_disappearing_returns_without_writing_the_map(self):
        from path6 import N
        start = np.zeros(3)
        goal = [3.,0.,0.]
        path = StationRoute([[0.,0.],goal[:2]],np.ones((141,121)),np.array([-50,-60]))
        visit = PointVisit()
        visit.bind(start,start,1,1,goal)
        seen = scene([])
        seen.occupied63 = np.zeros((N,N),bool)
        seen.occupied63[MID+18,MID-18:MID+3] = True
        visit.remember_retreat(path,start,scene=seen,now=1.)
        fresh = scene([])
        visit.guide(path,start,start,scene=fresh,now=6.)
        self.assertGreater(visit.target[1],.3)
        self.assertTrue(np.all(path.distance==1.))
        visit.guide(path,start,start,scene=fresh,now=30.)
        np.testing.assert_allclose(visit.target,[2.7,0.])

    def test_disappearing_returns_do_not_block_the_only_route_permanently(self):
        from path6 import N
        start = np.zeros(3)
        goal = [3.,0.,0.]
        dist = np.ones((141,121))
        dist[:, :54] = dist[:,67:] = 0.
        path = StationRoute([[0.,0.],goal[:2]],dist,np.array([-50,-60]))
        visit = PointVisit()
        visit.bind(start,start,1,1,goal)
        seen = scene([])
        seen.occupied63 = np.zeros((N,N),bool)
        seen.occupied63[MID+18,MID-6:MID+7] = True
        visit.remember_retreat(path,start,scene=seen,now=1.)
        self.assertTrue(visit.guide(path,start,start,scene=scene([]),now=5.))
        self.assertGreater(visit.target[0],1.)

    def test_early_bend_instead_of_brushing_a_pillar(self):
        for sign in (-1,1):
            v = scene([(1.28,.30*sign,1.5,.30*sign)])
            self.assertEqual(sweep(v,rollout(v,.16,0.,.56),True),'CLEAR')
            local = Local(point_goal=True)
            local.prev[:]=[.16,0.]
            n = local.decide(v,np.zeros(3),.1,np.array([2.5,0.]),np.zeros(2),
                             np.empty((0,2)),np.array([.16,0.,0.]))
            self.assertEqual(n['mode'],'DRIVE')
            self.assertLess(sign*n['cmd'][2],0.)
            arc = rollout(v,n['cmd'][0],n['cmd'][2],1.1)
            self.assertGreater(corridor56(v,arc),.55)

    def test_clear_path_is_still_straight(self):
        view = scene([])
        n = Local(point_goal=True).decide(view,np.zeros(3),.1,np.array([2.,0.]),
                                        np.zeros(2),np.empty((0,2)),np.zeros(3))
        self.assertGreater(n['cmd'][0],0.)
        self.assertEqual(n['cmd'][1:],[0.,0.])


if __name__ == '__main__':
    unittest.main()
