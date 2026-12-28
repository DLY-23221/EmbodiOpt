"""Offline map evaluation. No network, motor publishing, or modification of reference grids."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'core'),str(ROOT)]


class Near(unittest.TestCase):
    def test_recheck_requires_every_low_voxel_and_independent_ground(self):
        from as2_agent.mapping import passage99 as m
        xy=np.array([[0,0],[0,0],[1,0],[2,0],[3,0],[4,0],[5,0]])
        kind=np.array([[1],[1],[1],[1],[3],[1]])
        conflict=np.array([[1],[1],[1],[0],[1],[1]],bool)
        mask=m.recheck(kind,conflict,xy,seen=np.ones(7,bool),samples=np.array([2,2,3,1,2,2,2]),
                       grounded=np.array([2,1,3,0,2,2,0]))
        self.assertEqual(mask[:,0].tolist(),[False,True,False,False,False,False])

    def test_shift_does_not_turn_obstacle_into_floor_by_height_alone(self):
        from as2_agent.mapping import passage99 as m
        grid=np.full((20,2),-1,np.int8)
        grid[10,0]=0
        points=np.array([[.11,.01,.11],[.11,.03,.11],[.11,.01,.21]])
        origins=points-[.1,0,-.1]
        corrected=m.supported(points,origins,np.full(3,np.sqrt(.02)),0.,grid,np.array([0,0]))
        self.assertEqual(corrected.tolist(),[True,False,False])


class Sweeps(unittest.TestCase):
    def test_block_between_two_valid_poses_and_off_map(self):
        from as2_agent.mapping import passage99 as m
        g=np.zeros((200,200),np.int8)
        lo=np.array([-100,-100])
        straight=[[-.85,0.,0.],[.85,0.,0.]]
        self.assertTrue(m.clear(g,lo,straight,.42))
        self.assertFalse(m.clear(g,lo,[[1.85,0.,0.]],.42))
        g[100,100]=-1
        self.assertFalse(m.clear(g,lo,straight,.42))
        g[100,100]=100
        self.assertFalse(m.clear(g,lo,straight,.38))

    def test_rotation_sweeps_corners_and_wraps_yaw(self):
        from as2_agent.mapping import passage99 as m
        g=np.zeros((120,120),np.int8)
        lo=np.array([-60,-60])
        g[73,73]=100
        self.assertFalse(m.clear(g,lo,[[0,0,0],[0,0,np.pi/2]],.42))
        self.assertTrue(m.clear(g,lo,[[0,0,np.pi-.01],[0,0,-np.pi+.01]],.42))

    def test_full_entry_exit_and_door_state(self):
        from as2_agent.mapping import passage99 as m
        g=np.zeros((200,200),np.int8)
        lo=np.array([-100,-100])
        g[96:104,:]=100
        g[96:104,85:115]=0
        cut=dict(name='door',x_m=0.,y_m=0.,yaw_deg=0.,width_m=1.2,length_m=1.6,door=True)
        self.assertIsNone(m.cross(g,lo,cut,.42,door='UNKNOWN'))
        leg=m.cross(g,lo,cut,.42,door='OPEN')
        self.assertLessEqual(leg['poses'][0][0],-.799)
        self.assertGreaterEqual(leg['poses'][-1][0],.799)
        self.assertTrue(m.clear(g,lo,leg['poses'],.42))
        # Old static test of only the inner 88 cm would miss this wall beyond the exit.
        g[150,:]=100
        self.assertIsNone(m.cross(g,lo,cut,.38,door='OPEN'))

    def test_arc_changes_offset_between_displaced_gaps(self):
        from as2_agent.mapping import passage99 as m
        grid=np.zeros((240,240),np.int8)
        for x,y in [(75,110),(165,130)]:
            grid[x-1:x+1,:]=100
            grid[x-1:x+1,y-15:y+15]=0
        cut=dict(name='pass',x_m=0.,y_m=0.,yaw_deg=0.,width_m=1.4,length_m=2.8)
        leg=m.cross(grid,np.array([-120,-120]),cut,.42)
        self.assertIsNotNone(leg)
        self.assertTrue(m.clear(grid,np.array([-120,-120]),leg['poses'],.42))
        self.assertGreater(leg['poses'][-1][1]-leg['poses'][0][1],.23)



class FineLocalization(unittest.TestCase):
    def test_corridor_translation_is_ambiguous_even_with_exact_match(self):
        from as2_agent.localization import fine99
        from scipy.spatial import cKDTree
        x,z=np.mgrid[-3:3:.05,.5:2.4:.1].reshape(2,-1)
        wall=np.stack([x,np.zeros(len(x)),z],axis=1)
        fit=fine99.evaluate(cKDTree(wall),wall[(x>-2)&(x<2)],0.)
        self.assertFalse(fit['accepted'])
        self.assertLess(fit['margin'],.01)

    def test_independent_glim_fix_survives_rejected_visual_estimate(self):
        from as2_agent.localization import fine99
        fixes=[np.array([1.,2.,.1]),np.array([1.01,2.,.1]),np.array([.99,2.,.1])]
        rejected=dict(reason='AMBIGUOUS',visual=dict(reason='DEPTH_CONFLICT'),pose=None)
        rows=[rejected,rejected,dict(visual=dict(reason='SMALL_PATCH'))]
        got=fine99.agree(fixes,rows)
        self.assertIsNotNone(got)
        np.testing.assert_allclose(got,[1.,2.,.1])
        self.assertIsNone(fine99.agree(fixes[:2]+[None],rows))
        self.assertIsNone(fine99.agree(fixes,[*rows[:2],dict(reason='SENSOR_CONFLICT')]))
        self.assertIsNone(fine99.agree(fixes,[*rows[:2],dict(visual=dict(reason='MATCH',pose=[3.,2.,.1]))]))

    def test_repetitive_wall_reports_only_a_weak_axis(self):
        from as2_agent.localization import fine99 as m
        from scipy.spatial import cKDTree
        x,z=np.mgrid[-3:3:.05,.5:2.4:.1].reshape(2,-1)
        wall=np.stack([x,np.zeros(len(x)),z],axis=1)
        info=m.evaluate(cKDTree(wall),wall[(x>-2)&(x<2)],0.)
        row=dict(reason='AMBIGUOUS_SHIFT',checks=[dict(info,pose=[0.,0.,0.])])
        partial=m.axis_review([row]*3,[{}]*3,[])
        self.assertEqual(partial['reason'],'AXIS_UNCERTAIN')
        self.assertNotIn('pose',partial)
        self.assertAlmostEqual(partial['axis_deg']%180.,0.)
        self.assertGreater(min(partial['along']),.9)
        self.assertLess(max(partial['across']),.1)
        self.assertIsNone(m.axis_review([row]*3,[dict(reason='SENSOR_CONFLICT')],[]))
        self.assertIsNone(m.axis_review([row,row,dict(reason='NO_SUPPORT')],[],[]))
        other=dict(row,checks=[dict(row['checks'][0],pose=[3.,0.,0.])])
        self.assertIsNone(m.axis_review([row,row,other],[],[]))

    def test_distinct_corner_multiple_heights(self):
        from as2_agent.localization import fine99
        from scipy.spatial import cKDTree
        x,z=np.mgrid[0:2:.05,.5:2.4:.1].reshape(2,-1)
        wall=np.stack([x,np.zeros(len(x)),z],axis=1)
        blocks=np.vstack([wall,wall[:,[1,0,2]]])
        self.assertTrue(fine99.evaluate(cKDTree(blocks),blocks,0.)['accepted'])
        self.assertFalse(fine99.evaluate(cKDTree(blocks),blocks[z.repeat(2)<0],0.)['accepted'])
        self.assertFalse(fine99.evaluate(cKDTree(blocks),blocks[blocks[:,2]<.8],0.)['accepted'])

    def test_competing_hypotheses_and_sensor_conflicts_not_overridden(self):
        from as2_agent.localization import fine99
        a=np.array([2.,1.,.1])
        b=a+[0.,.9,0.]
        self.assertIsNone(fine99.agree([a,a,b],[]))
        self.assertIsNone(fine99.agree([a,a,None],[]))
        self.assertIsNone(fine99.agree([a,a,a],[dict(visual=dict(pose=b))]))
        self.assertIsNone(fine99.agree([a,a,a],[dict(reason='SENSOR_CONFLICT')]))
        np.testing.assert_allclose(fine99.agree([a,a,a],[dict(pose=a)]),a)

    def test_use_both_search_radii_and_reject_extended_conflict(self):
        from as2_agent.localization import fine99 as m
        from unittest.mock import patch
        from types import SimpleNamespace
        def mock(fixed,columns,coarse,diagnostic_poses,template_limit):
            diagnostic_poses.extend([(.92,np.array([10.,5.,.1])),
                                     (.90,np.array([10.,5.,.1]))])
            if len(columns)==1:
                diagnostic_poses.append((.91,np.array([75.,5.,.1])))
        cloud=np.array([[2.,0.,.4],[8.,0.,.4]])
        with patch.object(m,'match60',mock),patch.object(m.lidar,'columns',lambda p:p):
            seeds,stats=m.seeds_for(SimpleNamespace(fixed=None),cloud)
        self.assertEqual(len(seeds),2)
        self.assertEqual(len(stats),2)
        a=np.array([0.,0.,0.])
        self.assertIsNone(m.agree([a,a,a],[],[dict(pose=[0.,1.,0.])]))

    def test_early_cull_allows_every_admissible_refinement(self):
        from as2_agent.localization import fine99 as m
        from scipy.spatial import cKDTree
        a=np.array([-2.,1.,.4])
        q=np.array([[-1.86,1.,.48]])
        points=np.random.default_rng(17).uniform([1.,-3.,.4],[8.,3.,1.8],(500,3))
        world=m.visual.world_points(points,q[0])
        coarse=cKDTree(np.floor(world/.20)*.20+.10)
        self.assertTrue(m.possible(coarse,points,a))
        self.assertFalse(m.possible(coarse,points,a+[20.,20.,0.]))

    def test_non_unique_global_alternative_never_accepted(self):
        from as2_agent.localization import fine99
        a=np.array([1.,2.,.03])
        self.assertIsNone(fine99.select([(a,.87),(a+[3.,0.,0.],.86)]))
        np.testing.assert_allclose(fine99.select([(a,.87),(a+[.02,0.,0.],.86)]),a)


class Checks(unittest.TestCase):
    def test_closed_doors_and_unknown_never_receive_a_route(self):
        from as2_agent.mapping import passage99 as m
        section=dict(name="会议室门口",x_m=0.,y_m=0.,yaw_deg=0.,length_m=1.6,width_m=1.2)
        grid=np.zeros((150,150),np.int8)
        for state in ('UNKNOWN','CLOSED','OPEN'):
            result=m.check_section(grid,np.array([-75,-75]),section,state)
            self.assertEqual(result['normal'] is not None,state=='OPEN')
            self.assertEqual(result['narrow'] is not None,state=='OPEN')
        section.update(name='另一扇门',door=True)
        self.assertIsNone(m.check_section(grid,np.array([-75,-75]),section,'UNKNOWN')['normal'])

    def test_xy_pose_plots_world_x_up_and_y_left_in_offline_preview(self):
        from as2_agent.mapping import passage99 as m
        pos,front=m.arrow([1.,2.,0.],[0,0],[150,200])
        np.testing.assert_array_equal(pos,[99,99])
        self.assertLess(front[1],pos[1])
        self.assertEqual(front[0],pos[0])
        self.assertIsNone(m.arrow([-2.,1.,0.],[0,0],[150,200]))

    def test_unrelated_map_or_duplicate_scans_do_not_count(self):
        from as2_agent.localization import fine99
        import tempfile
        import json
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            q=d/'query_test'
            q.mkdir()
            meta=dict(revision='abc',calibration={'verified':False})
            (d/'survey.json').write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                fine99.load_query(q,meta,set())
            (q/'relocalize.json').write_text(json.dumps(meta))
            meta.update(revision='other')
            for k in range(3):
                np.savez(q/f'pair_{k}.npz',stamp_ns=k+1,gap_ms=20.,raw=np.zeros((3,3)),jpeg=np.zeros(3,np.uint8))
            with self.assertRaises(ValueError):
                fine99.load_query(q,meta,set())

    def test_identical_points_not_structural_support(self):
        from as2_agent.localization import fine99
        from scipy.spatial import cKDTree
        q=np.repeat([[0.,0.,.45],[1.,0.,1.28]],150,axis=0)
        self.assertFalse(fine99.evaluate(cKDTree(q),q,0.)['accepted'])


if __name__=='__main__':
    unittest.main()
