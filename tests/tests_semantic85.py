"""Offline tests with disposable schema 47 maps only."""

import base64
import contextlib
import io
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
import place47
from as2_agent.inspection import semantic85 as sem


class SemanticMap(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.base = self.folder / "current.npz"
        self.layer = self.folder / "semantic.json"
        self.rows = np.array([[x, y, 8, 0, 0] for x in range(-40, 41)
                              for y in range(-25, 36)], np.int32)
        place47.atomic(self.base, self.rows)

    def cli(self, *args, ok=True):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = sem.main(["--folder", str(self.folder), *map(str, args)])
        self.assertEqual(result == 0, ok)

    def test_tight_station_start_connects_in_body_axes_and_preserves_obstacles(self):
        from as2_agent.navigation.grid50 import Scene,M
        from as2_agent.inspection.station85 import PointVisit
        for cell,heading,expected in [((-4,0),0.,"FORWARD"),((4,0),0.,"BACKUP"),
                                       ((0,4),0.,"RIGHT"),((0,-4),0.,"LEFT"),
                                       ((0,-4),math.pi/2,"FORWARD")]:
            with self.subTest(cell=cell,heading=heading):
                rows=self.rows.copy()
                rows[(rows[:,:2]==cell).all(1),3]=1
                place47.atomic(self.base,rows)
                original=self.base.read_bytes()
                start=[0.,0.,heading]
                goal=[1.30,1.,0.]
                route=sem.plan(self.folder,start,goal,rolling=True)
                self.assertEqual(route.departure.mode,expected)
                self.assertEqual(route[0],start[:2])
                self.assertEqual(route[-1],goal[:2])
                self.assertGreater(np.linalg.norm(route[1]-np.array(cell)*.05),.20)
                self.assertTrue(route.route_clearance[0]<sem.CLEARANCE)
                self.assertGreaterEqual(route.route_clearance[route.departure.steps],sem.CLEARANCE)
                visit=PointVisit()
                visit.bind(start,np.zeros(3),1,1,goal)
                self.assertTrue(visit.guide(route,np.array(start),np.zeros(3)))
                self.assertEqual(visit.guide_mode,"START_"+expected)
                # Live occupancy, including a hit at exactly the same grid index, wins.
                occ=np.zeros((2*M+1,2*M+1),bool)
                occ[M+cell[0],M+cell[1]]=occ[M+11,M]=True
                live=Scene(occ,~occ,yaw=heading)
                overlay=route.local_scene(live,start)
                self.assertTrue(overlay.occ[occ].all())
                self.assertTrue(live.occ[occ].all())
                self.assertEqual(len(route.fixed),1)
                self.assertEqual(self.base.read_bytes(),original)

    def test_blocked_rear_can_use_receding_side_exit_at_nose(self):
        # A right front corner overlaps the atlas. A straight sideways
        # translation clears it in three steps without approaching any cell.
        rows=self.rows.copy()
        rows[(rows[:,:2]==[8,-1]).all(1),3]=1
        place47.atomic(self.base,rows)
        route=sem.plan(self.folder,[0.,0.,0.],[-1.,1.,0.],rolling=True,excluded=("BACKUP",))
        self.assertEqual(route.departure.mode,"LEFT")
        self.assertEqual(route.departure.steps,3)
        # A second overlap on the other side rules out that translation.
        rows[(rows[:,:2]==[8,1]).all(1),3]=1
        place47.atomic(self.base,rows)
        with self.assertRaises(sem.StartBlocked):
            sem.plan(self.folder,[0.,0.,0.],[-1.,1.,0.],rolling=True,excluded=("BACKUP",))

    def test_tight_start_never_crosses_unknown_or_new_obstacle(self):
        start=[0.,0.,0.]
        self.rows[(self.rows[:,:2]==[-4,0]).all(1),4]=1
        for layer in (2,3):
            rows=self.rows.copy()
            rows[(rows[:,:2]==[10,0]).all(1),layer]=0 if layer==2 else 1
            place47.atomic(self.base,rows)
            with self.assertRaisesRegex(ValueError,"起点"):
                sem.plan(self.folder,start,[1.4,0.,0.],rolling=True)
        place47.atomic(self.base,self.rows)
        fine=np.zeros((220,220),np.int8)
        fine[135,110]=100
        with self.assertRaisesRegex(ValueError,"起点"):
            sem.plan(self.folder,start,[1.4,0.,0.],rolling=True,
                     start_grid=(fine,np.array([-110,-110])))
        with self.assertRaises(ValueError):
            sem.plan(self.folder,start,[-.25,0.,0.],rolling=True)

    def test_teach_cli_help(self):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as error:
            sem.main(["teach", "--help"])
        self.assertEqual(error.exception.code, 0)

    def test_visit_looks_past_grid_bend_on_clear_floor_only(self):
        from as2_agent.inspection.station85 import PointVisit
        start=np.array([-1.5,0.,0.])
        goal=[1.5,.65,0.]
        def aim(path):
            point=PointVisit()
            point.bind(start,start,1,1,goal)
            self.assertTrue(point.guide(path,start,start))
            return point.target
        path=sem.plan(self.folder,start.tolist(),goal,rolling=True)
        self.assertGreater(aim(path)[0],1.)
        self.assertLessEqual(np.linalg.norm(aim(path)-start[:2]),2.701)
        # Same destination, now a wall with the passable end at the top.
        self.rows[(self.rows[:,0]==-12)&(self.rows[:,1]<10),4]=1
        place47.atomic(self.base,self.rows)
        detour=sem.plan(self.folder,start.tolist(),goal,rolling=True)
        target=aim(detour)
        self.assertTrue(target[0]<-.6 or (target[1]*.9/(target[0]+1.5))>.7,target)

    def test_visit_line_cannot_cut_diagonal_across_blocked_grid_corner(self):
        floor=np.ones((50,50),np.float32)
        path=sem.StationRoute([[0.,0.],[.5,0.],[.5,.5]],floor,np.array([-10,-10]))
        self.assertTrue(path.clear_chord([0.,0.],[.5,.5],sem.CLEARANCE))
        floor[14,15]=0.
        self.assertFalse(path.clear_chord([0.,0.],[.5,.5],sem.CLEARANCE))
        self.assertFalse(path.clear_chord([-2.,0.],[.5,.5],sem.CLEARANCE))

    def test_smooth_station_plan_removes_grid_steps_and_keeps_pillar_clearance(self):
        # Off-grid endpoints and an oblique run past a column.
        x,y=self.rows[:,:2].T
        self.rows[(abs(x)<=2)&(abs(y+4)<=2),3]=1
        place47.atomic(self.base,self.rows)
        start=[-1.423,-.193,0.]
        goal=[1.335,.534,0.]
        path=sem.plan(self.folder,start,goal,rolling=True)
        self.assertEqual(path[0],start[:2])
        self.assertEqual(path[-1],goal[:2])
        self.assertEqual(list(path),sem.plan(self.folder,start,goal))
        steps=np.diff(path.xy,axis=0)
        angle=np.unwrap(np.arctan2(steps[:,1],steps[:,0]))
        self.assertLess(max(abs(np.diff(angle))),math.radians(10))
        self.assertGreaterEqual(min(path.route_clearance[abs(path.xy[:,0])<.5]),.58)
        self.assertTrue(all(path.clear_chord(a,b) for a,b in zip(path,path[1:])))

    def test_open_pillar_detour_survives_direct_and_rolling_shortcuts(self):
        from as2_agent.inspection.station85 import PointVisit
        # The straight chord is legal but passes within 35 cm of the pillar.
        x,y=self.rows[:,:2].T
        self.rows[(abs(x)<=3)&(y>=7)&(y<=13),3]=1
        place47.atomic(self.base,self.rows)
        start=np.array([-1.5,0.,0.])
        goal=[1.5,0.,0.]
        path=sem.plan(self.folder,start,goal,rolling=True)
        self.assertTrue(path.clear_chord(start[:2],goal[:2]))
        self.assertGreaterEqual(min(path.route_clearance[abs(path.xy[:,0])<.6]),.59)
        visit=PointVisit()
        visit.bind(start,start,1,1,goal)
        for pose in (start,np.array([-.9,-.08,0.])):
            self.assertTrue(visit.guide(path,pose,pose))
            self.assertEqual(visit.guide_mode,"MAP_DETOUR")
            self.assertTrue(path.clear_chord(pose[:2],visit.target,.54))
            self.assertLess(visit.target[1],-.18)

    def test_recovery_avoids_failed_approach_without_writing_an_obstacle(self):
        from as2_agent.inspection.station85 import PointVisit
        start=np.array([-1.5,0.,0.])
        goal=[1.5,0.,0.]
        visit=PointVisit()
        visit.bind(start,start,1,1,goal)
        initial=sem.plan(self.folder,start,goal,rolling=True)
        visit.remember_retreat(initial,np.array([-.90,0.,0.]))
        self.assertEqual(len(visit.failed_approaches),1)
        path=sem.plan(self.folder,start,goal,rolling=True,avoid=visit.failed_approaches)
        self.assertTrue(visit.guide(path,start,start))
        self.assertGreater(abs(visit.target[1]),.35)
        self.assertTrue(path.clear_chord(start[:2],goal[:2]))
        self.assertFalse(len(path.fixed))
        visit.bind(start,start,2,2,goal)
        self.assertFalse(visit.failed_approaches)
        fresh=sem.plan(self.folder,start,goal,rolling=True)
        self.assertTrue(visit.guide(fresh,start,start))
        self.assertEqual(visit.guide_mode,"DIRECT")

    def test_rolling_cursor_does_not_cut_corner_before_diagonal(self):
        from as2_agent.inspection.station85 import PointVisit
        # Reproduce the turn at the pillar. The cursor is already on the
        # diagonal while the actual body is still 15 cm before its start.
        grid=np.ones((100,100),np.uint8)
        grid[24,51]=0
        distance=cv2.distanceTransform(grid,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*sem.CELL
        route=[[0.,-.05*i] for i in range(3)]+[[.05*i,-.15-.05*i] for i in range(32)]
        path=sem.StationRoute(route,distance,np.array([-10,-50]))
        visit=PointVisit()
        pose=np.zeros(3)
        visit.bind(pose,pose,1,1,[*route[-1],0.])
        self.assertTrue(visit.guide(path,pose,pose))
        self.assertTrue(path.clear_chord(pose[:2],visit.target,.58),visit.target)
        self.assertGreater(visit.range_m,.24)
        # Once aligned with the diagonal, a cursor a few cells farther out
        # must not force a succession of very short targets.
        for xy in route[4:12]:
            pose=np.r_[xy,0.]
            self.assertTrue(visit.guide(path,pose,pose))
            self.assertGreater(visit.range_m,.6,xy)

    def test_preferred_clearance_dip_does_not_make_a_short_stop_on_a_straight(self):
        # The route itself passes a post with 62 cm of centre clearance.
        # An equally clear straight chord should not end at the first cell
        # below the 70 cm preferred distance.
        xy=[[.05*i,0.] for i in range(61)]
        room=np.ones((90,25))
        room[17:30,10]=.62
        route=sem.StationRoute(xy,room,np.array([-10,-10]))
        self.assertGreaterEqual(xy[route.ahead(0,np.zeros(3),2.7)][0],.85)
        room[21,10]=0.
        self.assertLess(xy[route.ahead(0,np.zeros(3),2.7)][0],.55)

    def test_visit_keeps_extending_before_the_last_aim_is_reached(self):
        from as2_agent.inspection.station85 import PointVisit
        start=np.zeros(3)
        goal=[5.,0.,0.]
        path=sem.StationRoute([[i*.05,0.] for i in range(101)],
                              np.ones((130,30)),np.array([-10,-10]))
        visit=PointVisit()
        visit.bind(start,start,1,1,goal)
        for x in (0.,.25,.55,1.,2.,3.,4.8):
            pose=np.array([x,0.,0.])
            self.assertTrue(visit.guide(path,pose,pose))
            self.assertAlmostEqual(visit.target[0],min(5.,x+2.70),delta=.051)
            self.assertLessEqual(visit.range_m,2.701)

    def test_visit_does_not_extend_checked_chord_into_unsafe_bend(self):
        from as2_agent.inspection.station85 import PointVisit
        start=np.zeros(3)
        floor=np.ones((50,50))
        # A one-cell jog at the very end would pass a 6 cm straightness test.
        # Its diagonal from the start crosses an occupied cell.
        floor[23,11]=0.
        path=sem.StationRoute([[i*.05,0.] for i in range(21)]+[[1.,.05]],
                              floor,np.array([-10,-10]))
        visit=PointVisit()
        visit.bind(start,start,1,1,[1.,.05,0.])
        self.assertTrue(visit.guide(path,start,start))
        np.testing.assert_allclose(visit.target,[1.,0.])

    def test_visit_aims_at_final_station_from_current_pose_when_map_clears(self):
        from as2_agent.inspection.station85 import PointVisit
        start=np.zeros(3)
        grid=np.ones((140,60))
        # Even if the cost-optimal A* path swings wide, a clear chord wins.
        xy=[[i*.05,.65*np.sin(i*np.pi/100)] for i in range(101)]
        route=sem.StationRoute(xy,grid,np.array([-10,-20]))
        visit=PointVisit()
        visit.bind(start,start,1,1,[5.,0.,0.])
        for x,y in ((0.,0.),(.5,.2),(1.,-.35)):
            pose=np.array([x,y,0.])
            self.assertTrue(visit.guide(route,pose,pose))
            self.assertEqual(visit.guide_mode,"DIRECT")
            v=np.array([5.-x,-y])
            np.testing.assert_allclose(visit.target-pose[:2],2.7*v/np.linalg.norm(v),atol=1e-8)
            np.testing.assert_allclose(visit.remaining[-1],v)
        # A wall or unobserved floor farther away than the local window.
        grid[90,15:22]=0.
        self.assertTrue(visit.guide(route,pose,pose))
        self.assertEqual(visit.guide_mode,"MAP_DETOUR")

    def test_fixed_goal_shortcut_ignores_the_old_side_and_a_tight_dock(self):
        from as2_agent.navigation.grid50 import Scene, N
        from as2_agent.inspection.station85 import PointVisit
        # The old route starts diagonally, the dock has less than the
        # preferred room, and the entire straight run remains usable.
        start=np.zeros(3)
        goal=[5.,1.7,0.]
        dist=np.ones((150,140))
        dist[119:122,83:86]=.62
        via=[[0.,0.],[1.,-1.],[4.,-.2],goal[:2]]
        route=sem.StationRoute(via,dist,np.array([-20,-50]))
        scene=Scene(np.zeros((N,N),bool),np.ones((N,N),bool))
        visit=PointVisit()
        visit.bind(start,start,1,1,goal)
        self.assertTrue(visit.guide(route,start,start,scene=scene))
        np.testing.assert_allclose(visit.target,2.7*np.array(goal[:2])/math.hypot(5.,1.7))
        np.testing.assert_allclose(visit.remaining,[[0.,0.],goal[:2]])

    def test_live_bridge_keeps_lidar_route_when_no_grid_shortcut_is_safe(self):
        from as2_agent.navigation.grid50 import M,N,Scene
        from as2_agent.inspection.station85 import PointVisit
        from as2_agent.inspection.rolling85 import shortcut
        start=np.zeros(3)
        goal=[3.,0.,0.]
        direct=sem.StationRoute([[0.,0.],goal[:2]],np.ones((130,130)),np.array([-30,-40]))
        # Only the pre-checked narrow link to the left avoids a new obstacle.
        line=np.array([[0.,i*.05] for i in range(21)]+[[i*.05,1.] for i in range(1,61)]
                      +[[3.,1.-i*.05] for i in range(1,21)])
        room=direct.distance.copy()
        room[29:32,41:52]=.24
        room[32:56,38:52]=0.
        cost=np.ones_like(room)
        self.assertIsNone(shortcut(line,room,cost,direct.lo,2.7))
        direct.rolling_path=lambda *args: (line,room,cost)
        occ=np.zeros((N,N),bool)
        occ[M+20,M]=True
        point=PointVisit()
        point.bind(start,start,1,1,goal)
        self.assertTrue(point.guide(direct,start,start,scene=Scene(occ,~occ)))
        self.assertEqual(point.guide_mode,"LIVE_DETOUR")
        np.testing.assert_allclose(point.remaining,line)
        np.testing.assert_allclose(point.target,[0.,1.])
        np.testing.assert_allclose(point.destination,goal[:2])

    def test_confirmed_scan_drives_route_even_if_rolling_raster_is_empty(self):
        from types import SimpleNamespace
        from as2_agent.navigation.grid50 import N,Scene
        from path6 import MID,N as RAW
        from as2_agent.inspection.station85 import PointVisit
        from as2_agent.inspection.visit_scan85 import VisitScan
        occ=np.zeros((N,N),bool)
        scene=Scene(occ,~occ)
        start=np.zeros(3)
        goal=[3.,0.,0.]
        route=sem.StationRoute([[0.,0.],goal[:2]],np.ones((140,140)),np.array([-30,-60]))
        point=PointVisit()
        point.bind(start,start,1,1,goal)
        hits=np.zeros((RAW,RAW),bool)
        hits[MID+20,MID-16:MID+2]=True
        scan=VisitScan()
        row=dict(seq=1,task=1,stamp_ns=55,mission78={})
        world=SimpleNamespace(occupied=hits,diag=dict(registered=True,scan_ns=54))
        self.assertIsNone(scan.bind(row,world,scene))
        world.diag["scan_ns"]=55
        current=scan.bind(row,world,scene)
        self.assertTrue(point.guide(route,start,start,scene=current))
        self.assertEqual(point.guide_mode,"LIVE_DETOUR")
        self.assertGreater(point.target[1],.3)
        self.assertFalse(scene.occ[1:-1,1:-1].any())
        row.update(seq=2,stamp_ns=56)
        world.diag["scan_ns"]=56
        world.occupied=np.zeros_like(hits)
        clear=scan.bind(row,world,scene)
        self.assertTrue(point.guide(route,start,start,scene=clear))
        self.assertEqual(point.guide_mode,"DIRECT")
        np.testing.assert_array_equal(route.distance,np.ones_like(route.distance))

    def test_missing_confirmed_cell_respects_grid_rotation_and_existing_cost(self):
        from types import SimpleNamespace
        from as2_agent.navigation.grid50 import M,N,Scene
        from path6 import MID,N as RAW
        from as2_agent.inspection.visit_scan85 import VisitScan
        empty=np.zeros((N,N),bool)
        scene=Scene(empty,~empty,yaw=math.pi/2,offset=np.array([.05,0.]))
        scene.cost[M+20,M+20]=9.
        scene.occupied63=np.zeros((RAW,RAW),bool)
        scene.floor63=~scene.occupied63
        hits=scene.occupied63.copy()
        hits[MID+20,MID]=True
        row=dict(seq=1,task=1,stamp_ns=55,mission78={})
        world=SimpleNamespace(occupied=hits,diag=dict(registered=True,scan_ns=55))
        bound=VisitScan().bind(row,world,scene)
        self.assertTrue(bound.occ[M-1,M+20])
        self.assertFalse(bound.known[M-1,M+20])
        self.assertFalse(bound.floor63[MID+20,MID])
        self.assertTrue(scene.floor63[MID+20,MID])
        self.assertFalse(scene.occ[M-1,M+20])
        self.assertEqual(bound.cost[M+20,M+20],9.)

    def test_rolling_barrier_changes_side_after_rotation_and_clears(self):
        from as2_agent.navigation.grid50 import M,N,Scene
        from path6 import MID,N as RAW
        from as2_agent.inspection.station85 import PointVisit
        from as2_agent.inspection.rolling85 import obstacle_points
        start=np.array([.30,-.40,math.pi/2])
        goal=[.30,3.,0.]
        route=sem.StationRoute([start[:2].tolist(),[-1.,1.],goal[:2]],
                               np.ones((140,140)),np.array([-70,-40]))
        occ=np.zeros((N,N),bool)
        occ[M+3,M+20]=True
        live=Scene(occ,~occ,yaw=math.pi/2,offset=np.array([.05,0.]))
        live.occupied63=np.zeros((RAW,RAW),bool)
        live.occupied63[MID+20,MID]=True
        np.testing.assert_allclose(obstacle_points(live,start),[[.50,.60],[.30,.60]])
        visit=PointVisit()
        odom=np.array([2.,-1.,0.])
        visit.bind(start,odom,1,1,goal)
        for sign in (-1,1):
            live.occupied63[:]=False
            live.occupied63[MID+20,MID+sign*np.arange(19)]=True
            self.assertTrue(visit.guide(route,start,odom,scene=live))
            self.assertLess(sign*(visit.target[1]+1),-.30)
            np.testing.assert_allclose(visit.remaining[-1],[3.4,0.],atol=.001)
        fresh=Scene(np.zeros_like(occ),np.ones_like(occ),yaw=math.pi/2)
        self.assertTrue(visit.guide(route,start,odom,scene=fresh))
        np.testing.assert_allclose(visit.target,[4.7,-1.])

    def test_live_link_respects_door_and_never_tunnels_through_a_new_wall(self):
        from as2_agent.navigation.grid50 import M,N,Scene
        x,y=self.rows[:,:2].T
        self.rows[(abs(x)<=1)&(abs(y)>=5),2:]=[0,8,0]
        place47.atomic(self.base,self.rows)
        start=np.array([-1.,0.,0.])
        goal=[1.,0.,0.]
        route=sem.plan(self.folder,start,goal,rolling=True)
        occ=np.zeros((N,N),bool)
        xy,_,_=route.rolling_path(start,goal[:2],Scene(occ,~occ),(),0)
        np.testing.assert_allclose(xy[abs(xy[:,0])<.45,1],0.)
        occ[M+20,M]=True
        live=Scene(occ,~occ)
        self.assertIsNone(route.rolling_path(start,goal[:2],live,(),0))
        from as2_agent.inspection.station85 import PointVisit
        visit=PointVisit()
        visit.bind(start,start,1,1,goal)
        self.assertTrue(visit.guide(route,start,start,scene=live))
        self.assertEqual(visit.remaining,[],"do not display a route through a blocked door")
        np.testing.assert_allclose(visit.destination,goal[:2])

    def test_retreat_keeps_observed_shape_briefly_without_a_phantom_on_the_old_route(self):
        from as2_agent.navigation.grid50 import M,N,Scene
        from as2_agent.inspection.station85 import PointVisit
        visit=PointVisit()
        start=np.zeros(3)
        goal=[3.,0.,0.]
        dist=np.ones((140,120))
        saved=sem.StationRoute([[0.,0.],[.6,0.],goal[:2]],dist,np.array([-45,-60]))
        visit.bind(start,start,1,1,goal)
        occ=np.zeros((N,N),bool)
        occ[M+17,M-15:M+2]=True
        scene=Scene(occ,~occ)
        visit.remember_retreat(saved,start,scene=scene,now=5.)
        occluded=Scene(np.zeros_like(occ),np.ones_like(occ))
        self.assertTrue(visit.guide(saved,start,start,scene=occluded,now=5.1))
        self.assertGreater(visit.target[1],.3)
        self.assertFalse(visit.failed_approaches)
        self.assertTrue(visit.guide(saved,start,start,scene=occluded,now=7.))
        np.testing.assert_allclose(visit.target,[2.7,0.])
        self.assertTrue(np.all(dist==1.))

    def test_local_detours_query_rotated_atlas_without_erasing_live_evidence(self):
        from as2_agent.navigation.grid50 import Scene,M
        self.rows[(self.rows[:,0]==12)&(self.rows[:,1]==-8),3]=1
        self.rows[(self.rows[:,0]==16)&(self.rows[:,1]==-3),2]=0
        place47.atomic(self.base,self.rows)
        route=sem.plan(self.folder,[0.,0.,0.],[0.,1.,0.],rolling=True)
        # Only the initial plan reads the archive. These cells are relative
        # to a moving local grid whose x points along the map's y.
        self.base.unlink()
        occ=np.zeros((2*M+1,2*M+1),bool)
        occ[M+5,M]=True
        live=Scene(occ,~occ,yaw=.24,offset=np.array([.05,0.]))
        copy=route.local_scene(live,[.10,-.10,math.pi/2+.24])
        self.assertTrue(copy.occ[M-7,M-10])
        self.assertTrue(copy.occ[M+5,M])
        self.assertFalse(live.occ[M-7,M-10])
        self.assertFalse(copy.occ[M-2,M-14])
        self.assertGreater(copy.cost[M-2,M-14],live.cost[M-2,M-14])
        np.testing.assert_array_equal(copy.known,live.known)

    def room(self,door=None):
        data=sem.load(self.folder)
        data["zones"]["MEETING"].update(polygon=[[0,-1],[1.7,-1],[1.7,1.5],[0,1.5]],door=door or [])
        self.layer.write_text(json.dumps(data))

    def test_equipment_cost_survives_live_replanning_and_straight_shortcuts(self):
        from as2_agent.navigation.grid50 import M
        from types import SimpleNamespace
        data=sem.load(self.folder)
        data["zones"]["CART"]["polygon"]=[[-.4,-.35],[.4,-.35],[.4,.35],[-.4,.35]]
        data["stations"]["EXT-A-C"]=[1.45,0.,0.]
        self.layer.write_text(json.dumps(data))
        start,goal=[-1.45,0.,0.],data["stations"]["EXT-A-C"]
        path=sem.plan(self.folder,start,goal,rolling=True)
        self.assertFalse(path.direct_to_goal(start[:2]))
        live=SimpleNamespace(occ=np.zeros((2*M+1,2*M+1),bool),offset=np.zeros(2),yaw=0.)
        xy,room,cost=path.rolling_path(np.array(start),np.array(goal[:2]),live,(),0)
        for line in (path,xy):
            self.assertTrue(all(y>.65 for x,y in line if abs(x)<.4))
            np.testing.assert_allclose(line[-1],goal[:2])
        # The region is not a wall. Both solvers must be able to cross
        # it if there is only one aisle.
        self.assertTrue(np.array_equal(room,path.distance))
        self.assertEqual(len(path.fixed),0)
        self.rows[np.abs(self.rows[:,1])>=9,3]=1
        place47.atomic(self.base,self.rows)
        self.layer.unlink()
        data["revision"]=sem.load(self.folder)["revision"]
        self.layer.write_text(json.dumps(data))
        path=sem.plan(self.folder,start,goal,rolling=True)
        self.assertIsNotNone(path.rolling_path(np.array(start),np.array(goal[:2]),live,(),0))

    def test_start_inside_another_equipment_zone_still_gets_a_smooth_exit(self):
        data=sem.load(self.folder)
        data["zones"]["CART"]["polygon"]=[[-1.7,-.35],[-1.2,-.35],[-1.2,.35],[-1.7,.35]]
        self.layer.write_text(json.dumps(data))
        start,goal=[-1.45,.01,0.],[1.43,.52,0.]
        path=sem.plan(self.folder,start,goal,rolling=True)
        steps=np.diff(path.xy,axis=0)
        angle=np.unwrap(np.arctan2(steps[:,1],steps[:,0]))
        self.assertLess(max(abs(np.diff(angle))),math.radians(10))
        self.assertTrue(all(path.clear_chord(a,b) for a,b in zip(path,path[1:])))
        np.testing.assert_allclose(path.xy[[0,-1]],np.array([start,goal])[:,:2])

    def test_only_the_destination_equipment_is_exempt_from_the_detour_cost(self):
        for key in ("CART","ROBOT","EXT-A","EXT-B","EXT-C"):
            with self.subTest(zone=key):
                data=sem.load(self.folder)
                for zone in data["zones"].values():
                    zone["polygon"]=[]
                data["zones"][key]["polygon"]=[[-.4,-.35],[.4,-.35],[.4,.35],[-.4,.35]]
                start,station,home=[-1.45,0.,0.],[.8,0.,0.],[1.45,0.,0.]
                data["stations"]={key+"-C":station}
                self.layer.write_text(json.dumps(data))
                approach=sem.plan(self.folder,start,station,rolling=True)
                returning=sem.plan(self.folder,start,home,rolling=True)
                self.assertIsNone(approach.equipment)
                self.assertIsNotNone(returning.equipment)
                self.assertFalse(returning.direct_to_goal(start[:2]))
                np.testing.assert_allclose(approach.distance,returning.distance,atol=1.e-6)
                np.testing.assert_array_equal(approach.distance>=sem.CLEARANCE,
                                              returning.distance>=sem.CLEARANCE)

    def test_only_meeting_perimeter_blocks_even_when_floor_is_continuous(self):
        for key in ("CART","ROBOT","EXT-A","EXT-B","EXT-C"):
            data=sem.load(self.folder)
            data["zones"][key]["polygon"]=[[0,-1],[1.7,-1],[1.7,1.5],[0,1.5]]
            self.layer.write_text(json.dumps(data))
            self.assertTrue(sem.plan(self.folder,[-1,0,0],[1,0,0]))
        self.room()
        with self.assertRaises(ValueError):sem.plan(self.folder,[-1,0,0],[1,0,0])

    def test_door_is_only_crossing_in_both_directions(self):
        self.room([[.01,.05],[-.01,1.05]])
        outside,inside=[-.8,-.5,0],[.8,-.5,0]
        for a,b in ((outside,inside),(inside,outside)):
            route=sem.plan(self.folder,a,b)
            at_wall=[y for x,y in route if abs(x)<.01]
            self.assertTrue(at_wall)
            self.assertTrue(all(.3<y<.8 for y in at_wall))
        self.rows[self.rows[:,0]==0,4]=1
        place47.atomic(self.base,self.rows)
        data=json.loads(self.layer.read_text())
        data["revision"]=sem.hashlib.sha256(place47.unpack(self.base).tobytes()).hexdigest()
        self.layer.write_text(json.dumps(data))
        with self.assertRaises(ValueError):sem.plan(self.folder,outside,inside)

    def test_bad_door_and_indoor_primary_station_rejected(self):
        for door in ([[0,.2],[.5,-1]],[[0,0],[0,0]],[[0,0]]):
            self.layer.unlink(missing_ok=True)
            self.room(door)
            with self.assertRaises(ValueError):sem.load(self.folder)
        self.layer.unlink()
        self.room([[0,0],[0,1]])
        with self.assertRaises(ValueError):sem.teach(self.folder,"MEETING-C",[.8,.2,0])
        with self.assertRaises(ValueError):sem.teach(self.folder,"CART-C",[.8,.2,0])
        sem.teach(self.folder,"MEETING-L",[.8,.2,0])

    def test_blank_is_read_only_and_init_is_idempotent(self):
        data = sem.load(self.folder)
        self.assertEqual(data["site"], "lab")
        self.assertEqual(set(data["zones"]), {"CART", "ROBOT", "EXT-A", "EXT-B", "EXT-C", "MEETING"})
        self.assertTrue(all(zone["polygon"] == [] for zone in data["zones"].values()))
        self.assertEqual(data["stations"], {})
        self.assertTrue(data["revision"])
        self.assertFalse(self.layer.exists())
        self.cli("init")
        self.assertTrue(self.layer.exists())
        self.cli("teach", "CART-C", "-1", "0", "1.2")
        self.cli("init")
        self.assertEqual(sem.load(self.folder)["stations"], {"CART-C": [-1, 0, 1.2]})

    def test_upgrade_adds_only_empty_ext_c_and_preserves_existing_teaching(self):
        data=sem.teach(self.folder,"EXT-B-C",[-1,0,0])
        data["zones"].pop("EXT-C")
        self.layer.write_text(json.dumps(data))
        before=self.layer.read_bytes()
        base=self.base.read_bytes()
        self.assertEqual(sem.load(self.folder)["zones"]["EXT-C"],dict(polygon=[],access="open"))
        self.assertEqual(self.layer.read_bytes(),before)
        self.cli("init")
        updated=json.loads(self.layer.read_text())
        self.assertEqual(updated["zones"].pop("EXT-C"),dict(polygon=[],access="open"))
        self.assertEqual(updated["zones"],data["zones"])
        self.assertEqual(updated["stations"],data["stations"])
        self.assertEqual(self.base.read_bytes(),base)

    def test_teach_all_views_preserves_geometry_and_snapshot(self):
        original = self.base.read_bytes()
        stations = {}
        for n, name in enumerate("CART-C CART-L CART-R ROBOT-C ROBOT-L ROBOT-R EXT-A-C EXT-A-L EXT-A-R EXT-B-C EXT-B-L EXT-B-R EXT-C-C EXT-C-L EXT-C-R MEETING-C MEETING-L MEETING-R".split()):
            stations[name] = [-1 + n / 6, .5, -1.7]
            snapshot = sem.teach(self.folder, name, stations[name])
            self.assertEqual(snapshot["stations"], stations)
        self.assertEqual(self.base.read_bytes(), original)
        snapshot["stations"].clear()
        place47.atomic(self.folder / "run_1.npz", self.rows[:5])
        np.savez(self.base, schema=47, cell=.05, cells=self.rows)
        restored = sem.load(self.folder)
        self.assertEqual(restored["stations"], stations)
        self.assertEqual(restored["revision"], snapshot["revision"])

    def test_changed_geometry_freezes_every_consumer(self):
        before = sem.teach(self.folder, "CART-C", [0, 0, 0])
        old = self.layer.read_bytes()
        place47.atomic(self.base, self.rows[1:])
        with self.assertRaises(ValueError):
            sem.load(self.folder)
        with self.assertRaises(ValueError):
            sem.teach(self.folder, "ROBOT-C", [0, 0, 0])
        with self.assertRaises(ValueError):
            sem.plan(self.folder, [0, 0, 0], [1, 0, 0])
        self.assertEqual(self.layer.read_bytes(), old)
        self.layer.unlink()
        with self.assertRaises(ValueError):
            sem.plan(self.folder, [0, 0, 0], [1, 0, 0], expected_revision=before["revision"])

    def test_invalid_teach_does_not_create_layer(self):
        for name, pose in [("CART", [0, 0, 0]), ("EXT-A-C", [0, 0]), ("CART-C", [0, 0, math.nan]),
                           ("CART-C", [0, True, 0]), ("CART-R", [5, 0, 0])]:
            with self.subTest(name=name, pose=pose), self.assertRaises(ValueError):
                sem.teach(self.folder, name, pose)
        self.assertFalse(self.layer.exists())

    def test_blank_export_cannot_initialize_layer(self):
        src = self.folder / "empty.json"
        src.write_text(json.dumps(sem.load(self.folder)))
        self.cli("import", src, ok=False)
        self.assertFalse(self.layer.exists())

    def test_import_polygon_preserves_stations_and_rejects_stale_edits(self):
        data = sem.teach(self.folder, "CART-C", [0, 0, 0])
        polygon = [[0, 0], [1, .1], [1, 1], [0, 1]]
        data["zones"]["CART"]["polygon"] = polygon
        src = self.folder / "export.json"
        src.write_text(json.dumps(data))
        self.cli("import", src)
        self.assertEqual(sem.load(self.folder)["zones"]["CART"]["polygon"], polygon)
        sem.teach(self.folder, "CART-L", [-.4, .3, .2])
        self.cli("import", src, ok=False)
        self.assertIn("CART-L", sem.load(self.folder)["stations"])

    def test_import_checks_map_site_names_and_polygon_geometry(self):
        self.cli("init")
        old = self.layer.read_bytes()
        src = self.folder / "export.json"
        for patch in [dict(revision="other"), dict(site="home"), dict(zones={}),
                      dict(stations={"UNKNOWN": [0, 0, 0]}), dict(stations={"EXT-A-C": [0, 0, "0"]})]:
            src.write_text(json.dumps({**json.loads(old), **patch}))
            self.cli("import", src, ok=False)
        data = json.loads(old)
        for polygon in [[[0, 0]], [[0, 0], [0, .5], [0, 1]], [[0, 0], [1, 1], [0, 1], [.5, 0]],
                        [[0, 0], [1, 0], [1, 25]]]:
            data["zones"]["ROBOT"]["polygon"] = polygon
            src.write_text(json.dumps(data))
            self.cli("import", src, ok=False)
        self.assertEqual(self.layer.read_bytes(), old)

    def test_render_embeds_map_and_layer_without_initializing(self):
        out = self.folder / "map.html"
        self.cli("render", out)
        html = out.read_text()
        self.assertFalse(self.layer.exists())
        self.assertIn(sem.load(self.folder)["revision"], html)
        self.assertIn("EXT-B-C", html)
        self.assertIn("EXT-C-C", html)
        png = base64.b64decode(re.search(r"data:image/png;base64,([A-Za-z0-9+/=]+)", html)[1])
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape[:2], (93, 73))
        self.assertFalse(np.array_equal(image[0, 0], image[46, 41]))

    def test_path_detours_with_clearance_in_lab_metres(self):
        x, y = self.rows[:, :2].T
        self.rows[(x == 0) & (y < 10), 4] = 1
        place47.atomic(self.base, self.rows)
        path = sem.plan(self.folder, [-1.02, 0, 0], [1.01, 0, 1])
        self.assertEqual(path[0], [-1.02, 0])
        self.assertEqual(path[-1], [1.01, 0])
        self.assertTrue(all(len(p) == 2 for p in path))
        self.assertTrue(all(math.dist(a, b) < .12 for a, b in zip(path, path[1:])))
        self.assertGreater(min(y for x, y in path if abs(x) < .05), .65)
        self.assertFalse(self.layer.exists())

    def test_unknown_structure_occupied_and_narrow_gaps_block_path(self):
        x, y = self.rows[:, :2].T
        for votes in (None, [1, 0, 0], [8, 3, 0], [8, 0, 1]):
            rows = self.rows.copy()
            if votes is None:
                rows = rows[x != 0]
            else:
                rows[(x == 0) & (abs(y) >= 3), 2:] = votes
            place47.atomic(self.base, rows)
            with self.subTest(votes=votes), self.assertRaises(ValueError):
                sem.plan(self.folder, [-1, 0, 0], [1, 0, 0])

    def test_door_bridge_between_clear_regions(self):
        x,y=self.rows[:,:2].T
        for radius,expected in ((5,True),(4,False)):
            rows=self.rows.copy()
            rows[(abs(x)<=1)&(abs(y)>=radius),2:]=[0,8,0]
            place47.atomic(self.base,rows)
            if expected:
                route=sem.plan(self.folder,[-1,0,0],[1,0,0])
                self.assertLess(max(np.linalg.norm(np.diff(route,axis=0),axis=1)),.08)
                self.assertTrue(all(abs(y)<1e-6 for x,y in route if abs(x)<.45))
            else:
                with self.assertRaises(ValueError):
                    sem.plan(self.folder,[-1,0,0],[1,0,0])
        rows=self.rows.copy()
        rows[(abs(x)<=1)&(abs(y)>=5),2:]=[0,8,0]
        rows[(x==3)&(y==1),2:]=[0,0,0]
        place47.atomic(self.base,rows)
        with self.assertRaises(ValueError):
            sem.plan(self.folder,[-1,0,0],[1,0,0])

    def test_no_snapping_unsafe_endpoints(self):
        for point in [[2.01, 0, 0], [-5, 0, 0], [0, 0, math.inf]]:
            with self.assertRaises(ValueError):
                sem.plan(self.folder, [0, 0, 0], point)
        self.assertEqual(sem.plan(self.folder, [0, 0, 0], [0, 0, 1]), [[0, 0]])

    def test_candidate_cannot_be_imported_as_operational_map(self):
        draft = sem.load(self.folder)
        draft.update(candidate_only=True, stations={'CART-C': [0, 0, 0]})
        file = self.folder/'review.json'
        file.write_text(json.dumps(draft))
        self.cli("import", file, ok=False)
        self.assertFalse(self.layer.exists())

    def test_equipment_position_is_not_the_observation_point(self):
        from as2_agent.mapping import draft97
        xyz = np.array([[2., .25, .4]] * 12 + [[5., 1., 1.]])
        point = draft97.estimate(xyz, [1., 2., math.pi/2])
        np.testing.assert_allclose(point["xy"], [.75, 4.])
        self.assertEqual(point["support"], 12)

    def test_uncertain_depth_produces_no_landmark(self):
        from as2_agent.mapping import draft97
        for samples in ([], [[1, 0, 0]], [[1, 0, 0], [3, 0, 0]]*12):
            self.assertIsNone(draft97.estimate(np.array(samples), [0, 0, 0])["xy"])

    def test_editing_draft_leaves_source_untouched_and_rejects_other_atlas(self):
        from as2_agent.mapping import draft97
        layer = sem.load(self.folder)
        key = dict(revision='first', places91='a', fusion92='b')
        layer.update(candidate_only=True, atlas=key, stations={'ROBOT-C':[0., 0., 0.]})
        before = self.base.read_bytes()
        self.assertEqual(draft97.validate(self.folder, key, layer)['stations']['ROBOT-C'], [0.,0.,0.])
        with self.assertRaises(ValueError):
            draft97.validate(self.folder, dict(key, places91='other'), layer)
        self.assertEqual(before,self.base.read_bytes())
        self.assertFalse(self.layer.exists())

    def test_unreachable_draft_station_is_not_counted_as_route(self):
        from as2_agent.mapping import draft97
        data = sem.load(self.folder)
        data.update(candidate_only=True, stations={'CART-C':[0,0,0], 'EXT-A-C':[1.,0,0],
                                                   'ROBOT-C':[1.95,0,0]})
        results = draft97.check_paths(self.folder,data)
        self.assertEqual(results['EXT-A-C']['length_m'],1.)
        self.assertIn('reason',results['ROBOT-C'])
        self.assertFalse(self.layer.exists())

    def test_untrusted_edit_cannot_load_external_photo(self):
        from as2_agent.mapping import draft97
        data = sem.load(self.folder)
        key = {'revision':'first'}
        data.update(candidate_only=True, atlas=key)
        data['zones']['CART']['photo']='https://example.org/x.jpg'
        with self.assertRaises(ValueError):
            draft97.validate(self.folder,key,data)

    def test_door_clear_requires_both_maps_all_heights_and_no_repeat_hit(self):
        from as2_agent.inspection import portal98 as portal
        rays=np.full((3,5,3),10)
        rays[0,1,2]=0
        hits=np.array([[0,0,1,0,0],[0,0,0,4,0],[1,0,1,0,0]])
        self.assertEqual(portal.recheck([-1,2,3],rays,hits).tolist(),[True,False,False,False,True])
        self.assertFalse(portal.recheck([1,2,3],rays,hits).any())

    def test_rays_need_farther_return_at_correct_height(self):
        from as2_agent.inspection import portal98 as portal
        cells=np.array([[1.,0.],[0.,1.]])
        raw=np.array([[2,0,.2],[1,0,.2],[.8,0,.1],[2,0,1.2],[2,.1,.1]])
        passing,hits=portal.rays(cells,np.zeros(3),raw)
        self.assertEqual(passing.tolist(),[[0,1,0],[0,0,0]])
        self.assertEqual(hits.tolist(),[1,0])

    def test_portal_plan_for_open_door_only_and_preserve_input(self):
        from as2_agent.inspection import portal98 as portal
        floor=np.ones((121,121),np.uint8)
        floor[:,60]=0
        floor[53:68,60]=1
        args=(floor,np.array([-60,-60]),np.array([[-.4,0],[.4,0]]),np.array([[.1,2],[1.5,2]]))
        saved=floor.copy()
        for door in ("CLOSED","UNKNOWN"):
            self.assertIsNone(portal.crossing(*args,door=door))
        plan=portal.crossing(*args,door="OPEN")
        self.assertGreater(plan["margin_m"],0)
        self.assertLess(plan["poses"][0][1],0)
        self.assertGreater(plan["poses"][-1][1],.5)
        self.assertTrue(np.array_equal(floor,saved))
        floor[:,60]=0
        floor[57:64,60]=1
        self.assertIsNone(portal.crossing(*args,door="OPEN"))

    def test_hypothesis_keeps_unknown_drop_structure_jamb_and_weak_floor(self):
        from as2_agent.inspection import portal98 as portal
        cells=np.array([[0,0,0,0,1],[1,0,0,0,1],[2,0,0,1,1],[3,0,0,0,1],
                        [4,0,0,0,0],[8,0,0,0,1]],dtype=np.int32)
        evidence=dict(revision=portal.map86.digest(cells),xy=cells[:,:2],
                      structure=cells[:,3],floor=np.array([100,100,100,1,0,100]),
                      layer=np.array(["RECHECK","DROP","STRUCTURE","PROTECTED","UNKNOWN","RECHECK"]),
                      hits=cells[:,4])
        rays=np.repeat([[0,1,-.1],[0,1,.2],[0,1,.6]],6,axis=0)
        scans=[(seq,np.array([0,-1,0]),rays) for seq in (-1,10)]
        saved=cells.copy()
        result,audit=portal.hypothesis(cells,evidence,np.array([[-.4,0],[.4,0]]),scans)
        self.assertEqual(audit["disputed"],1)
        self.assertEqual(result[0,4],0)
        self.assertTrue(np.array_equal(cells,saved))
        self.assertTrue(np.array_equal(result[1:],cells[1:]))
        with self.assertRaises(ValueError):
            portal.hypothesis(cells,dict(evidence,revision="old"),np.array([[-.4,0],[.4,0]]),scans)

    def test_c_only_mapped_inspection_needs_indoor_seat_coverage(self):
        from as2_agent.inspection.lab85 import decide
        from tests_inspect85 import frame
        from unittest.mock import patch
        self.room([[0,-.4],[0,.4]])
        data=sem.load(self.folder)
        data["stations"]={"MEETING-C":[-.85,0,0]}
        def burst(site):
            return [frame(station="MEETING-"+site,captured_at=site+str(i),sensor_time=i+1,
                          lidar_door="OPEN" if site=="C" else "UNKNOWN") for i in range(3)]
        with patch('as2_agent.inspection.lab85.room_config',return_value={}):
            self.assertEqual(decide("MEETING",burst("C"),None,None,data)["people"],"UNKNOWN")
            data["stations"].update({"MEETING-L":[.8,.3,.3],"MEETING-R":[.8,.3,-.3]})
            self.assertEqual(decide("MEETING",burst("C")+burst("R"),None,None,data)["people"],"UNKNOWN")
            camera_only=[dict(f,door="OPEN",lidar_door="UNKNOWN") for f in burst("C")]
            self.assertEqual(decide("MEETING",camera_only+burst("R")+burst("L"),None,None,data)["people"],"UNKNOWN")
            self.assertEqual(decide("MEETING",burst("C")+burst("R")+burst("L"),None,None,data)["people"],"NOT_SEEN")

    def test_no_geometry_no_writes(self):
        self.base.unlink()
        self.assertFalse(sem.load(self.folder)["revision"])
        self.cli("init", ok=False)
        with self.assertRaises(ValueError):
            sem.teach(self.folder, "CART-C", [0, 0, 0])
        self.assertFalse(self.layer.exists())


if __name__ == "__main__":
    unittest.main()
