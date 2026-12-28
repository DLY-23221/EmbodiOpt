"""Offline lab annotations must never grant permission for live traversal."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'core'),str(ROOT)]
from as2_agent.mapping import semantic99 as m


class SemanticTest(unittest.TestCase):
    def test_marks_must_share_reference_and_trajectory(self):
        base=dict(poses_sha256='p',revision='base')
        marks=dict(poses_sha256='p',parent_revision='base')
        cleaned=dict(poses_sha256='p',manual99=dict(parent_revision='base'))
        m.lineage(cleaned,base,marks)
        for key in marks:
            with self.assertRaises(ValueError):
                m.lineage(cleaned,base,dict(marks,**{key:'different'}))
        with self.assertRaises(ValueError):
            m.lineage(cleaned,dict(base,revision='other'),marks)

    def test_two_views_of_same_cart_do_not_count_as_two_carts(self):
        region=[[0,0],[3,0],[3,3],[0,3]]
        a=dict(view='1',xy=[1.,2.],pose=[0,0,0])
        b=dict(view='2',xy=[1.1,2.],pose=[0,.25,0])
        self.assertTrue(np.allclose(m.fuse([a,b],region)['xy'],[1.05,2]))
        for pair in ([a],[a,a],[a,dict(b,pose=a['pose'])],[a,dict(b,xy=[2,2])],
                     [dict(a,xy=[-1,1]),dict(b,xy=[-1,1])]):
            with self.subTest(pair=pair),self.assertRaises(ValueError):
                m.fuse(pair,region)

    def test_station_search_checks_fine_map_without_overwriting_observation(self):
        grid=np.zeros((160,160),np.int8)
        grid[98,80]=100
        lo=np.array([-80,-80])
        pose=[0,0,0]
        actual=m.fit_pose(pose,grid,lo,lambda p: True)
        self.assertEqual(pose,[0,0,0])
        self.assertLess(actual[0],0)
        self.assertTrue(m.passage99.clear(grid,lo,[actual],.42))
        self.assertEqual(actual[2],0)
        self.assertIsNone(m.fit_pose(pose,grid,lo,lambda p: False))
        self.assertIsNone(m.fit_pose(pose,np.full_like(grid,-1),lo,lambda p: True))

    def test_field_review_wraps_yaw_and_never_replaces_station(self):
        ref=[1.,1.,np.deg2rad(179)]
        got=[1.3,1.4,np.deg2rad(-179)]
        delta=m.offset(ref,got)
        self.assertAlmostEqual(delta['yaw_deg'],2.)
        self.assertAlmostEqual(delta['distance_m'],.5)
        self.assertIsNone(m.offset(ref,None))
        self.assertEqual(ref[0],1.)

    def test_missing_station_is_not_synthesized_for_field_review(self):
        trial=dict(zones={'MEETING':dict(door_state='UNKNOWN')},stations={'MEETING-C':[0,0,0]})
        self.assertEqual(m.station_target(trial,'MEETING-C'),[0,0,0])
        with self.assertRaises(ValueError):
            m.station_target(trial,'MEETING-L')

    def test_door_edge_requires_open_and_entire_sweep(self):
        grid=np.zeros((240,240),np.int8)
        lo=np.array([-120,-120])
        path=dict(poses=[[-1.,0,0],[1.,0,0]])
        for state in ('UNKNOWN','CLOSED','OPEN'):
            result=m.indoor_edge(path,grid,lo,state)
            self.assertEqual(result is not None,state=='OPEN')
        for value in (-1,100):
            grid[120,129]=value
            self.assertIsNone(m.indoor_edge(path,grid,lo,'OPEN'))
        self.assertIsNone(m.indoor_edge(None,grid,lo,'OPEN'))


if __name__=='__main__':
    unittest.main()
